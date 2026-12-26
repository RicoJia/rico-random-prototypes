"""Rebuild a --crop splat so that it stays sharp up close and away from the filmed path.

A splat from photos alone is made of long, loosely placed Gaussians. They blend into a sharp
picture where the camera went, but look like brush strokes from anywhere else. This one starts
with small flat Gaussians on the surface of crop.ply and refines them with the photos, plus
close-ups pictured from crop.ply. Run after splat.py --crop and mesh.py --crop. Writes
crop_sharp.ply, which view.py --splat prefers.
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from gsplat.optimizers import SelectiveAdam

import splat
import surface

SPACING_M = 0.0007  # between Gaussians
MAX_LENGTH_M = 0.001  # of a Gaussian
MAX_STRETCH = 2.5  # longest axis over the middle one
CLOSE_UP_COUNT = 150
CLOSE_UP_WEIGHT = 0.4  # more copies the mesh's flaws, less leaves streaks
TIE_WEIGHT = 0.15  # how strongly Gaussians keep the color and place they started with
DEVICE = splat.DEVICE


class Mesh(surface.Surface):
    """crop.ply, pictured from any camera."""

    def __init__(self, path):
        self.mesh = o3d.io.read_triangle_mesh(str(path))
        super().__init__(self.mesh)
        self.colors = np.asarray(self.mesh.vertex_colors)
        self.triangles = np.asarray(self.mesh.triangles)

    def picture(self, pose, K, width, height):
        rays = self.scene.create_rays_pinhole(K, np.linalg.inv(pose), width, height)
        hits = self.scene.cast_rays(rays)
        hit = np.isfinite(hits["t_hit"].numpy())
        u, v = hits["primitive_uvs"].numpy()[hit].T
        corners = self.triangles[hits["primitive_ids"].numpy()[hit].astype(np.int64)]
        image = np.zeros((height, width, 3), np.float32)
        image[hit] = (self.colors[corners] * np.stack([1 - u - v, u, v], 1)[..., None]).sum(1)
        return image, hit

    def create_gaussians(self):
        """One small flat Gaussian on every SPACING_M of the surface."""
        cloud = o3d.geometry.PointCloud(self.mesh.vertices)
        cloud.colors, cloud.normals = self.mesh.vertex_colors, self.mesh.vertex_normals
        cloud = cloud.voxel_down_sample(SPACING_M)
        points, colors, normals = (torch.from_numpy(np.asarray(v)).float().to(DEVICE)
                                   for v in (cloud.points, cloud.colors, cloud.normals))
        out = splat.Splat(points, colors, SPACING_M)
        x, y, z = F.normalize(normals, dim=1).unbind(1)
        turn = torch.stack([1 + z, -y, x, torch.zeros_like(z)], 1)  # from the z axis
        turn[z < -0.999] = torch.tensor([0.0, 1, 0, 0], device=DEVICE)
        flat = torch.tensor([0.75, 0.75, 0.25], device=DEVICE) * SPACING_M
        out.params["quats"].data = F.normalize(turn, dim=1)
        out.params["scales"].data = torch.log(flat).repeat(len(points), 1)
        out.params["opacities"].data[:] = 2.2  # nearly solid
        return out


def picture_close_ups(mesh, poses, K, size, middle, reach):
    """Pictures of the mesh from closer than the photos, and a little to the side."""
    random = np.random.default_rng(1)
    points = np.asarray(mesh.mesh.vertices)
    # Aim at what stands out from the flat ground, found as the largest plane.
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[::20]))
    _, ground = cloud.segment_plane(0.01, 3, 500)
    targets = np.asarray(cloud.select_by_index(ground, invert=True).points)
    targets = targets[(abs(targets - middle) < 0.8 * reach).all(1)]
    out = []
    for _ in range(CLOSE_UP_COUNT):
        pose = poses[random.integers(len(poses))]
        target = targets[random.integers(len(targets))]
        away = pose[:3, 3] - target
        axis = random.normal(size=3)
        axis *= np.radians(random.uniform(5, 25)) / np.linalg.norm(axis)
        away = cv2.Rodrigues(axis)[0] @ away
        distance = np.linalg.norm(away)
        z = -away / distance
        x = np.cross(pose[:3, 1], z)
        x /= np.linalg.norm(x)
        near = np.eye(4)
        near[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        near[:3, 3] = target - z * max(0.16, distance * random.uniform(0.4, 0.8))
        image, hit = mesh.picture(near, K, *size)
        out.append((torch.from_numpy(near).float(),
                    torch.from_numpy((image.clip(0, 1) * 255).astype(np.uint8)),
                    torch.from_numpy(hit)))
    return out


def refine(model, views, mesh, data, steps):
    torch.manual_seed(0)
    random = np.random.default_rng(0)
    K = views.K.cpu().numpy().astype(float)
    poses = torch.from_numpy(data["poses"]).float().to(DEVICE)
    depths = [torch.from_numpy(mesh.depth(pose, K, *views.size).astype(np.float32))
              for pose in data["poses"]]
    crop = views.crop.cpu().numpy()
    extra = picture_close_ups(mesh, data["poses"], K, views.size, crop[:3], crop[3] / 2)

    params = model.params
    first_color, first_place = params["sh0"].detach().clone(), params["means"].detach().clone()
    rates = {"means": 5e-5 * views.distance, "scales": 3e-3, "quats": 1e-3, "opacities": 2e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = [SelectiveAdam([{"params": [params[k]], "lr": rate}], eps=1e-15,
                                betas=(0.9, 0.999)) for k, rate in rates.items()]
    change = torch.zeros(len(poses), 6, device=DEVICE, requires_grad=True)
    exposure = torch.from_numpy(data["exposure"]).float().to(DEVICE).requires_grad_()
    shutter = torch.from_numpy(np.log(data["shutter"])).float().to(DEVICE)[:, None]
    shutter.requires_grad_()
    per_image = torch.optim.SparseAdam([{"params": [change], "lr": 2e-4},
                                        {"params": [exposure], "lr": 2e-3},
                                        {"params": [shutter], "lr": 2e-2}])
    fades = [torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.05 ** (1 / steps))
             for optimizer in [*optimizers, per_image]]

    def render(pose):
        """A random background, so that gaps cannot pass for dark paint."""
        image, _, alpha, info = model.render(pose, views.K, views.size)
        gap = 1 - alpha[0]
        return image[0] + gap[..., None] * torch.rand(3, device=DEVICE), gap, info

    order = []
    for step in range(steps):
        photo = step % 3 < 2
        if photo:
            if not order:
                order = list(random.permutation(len(poses)))
            i = int(order.pop())
            row = torch.tensor([i], device=DEVICE)
            moved, light, opened = (F.embedding(row, v, sparse=True)
                                    for v in (change, exposure, shutter))
            real, _, use = views.get(int(views.train[i]))
            depth = depths[i].to(DEVICE)
            hit = (depth > 0).float()
            image, gap, info = render(splat.move_poses(poses[i:i + 1], moved))
            image = splat.smear(image, depth, views.K, views.speeds[views.train[i]],
                                torch.exp(opened[0]))
            mask = hit[..., None] * use
            image, real = splat.corrected(image, light[0]) * mask, real * mask
            alike = splat.ssim(image.permute(2, 0, 1)[None], real.permute(2, 0, 1)[None])[0]
            error = 0.8 * (image - real).abs() + 0.2 * (1 - alike.permute(1, 2, 0))
            closer = (0.4 / depth.clamp(min=0.15)).clamp(0.4, 2)  # closer shows more detail
            loss = (error * closer[..., None] * mask).mean()
        else:
            pose, real, hit = (v.to(DEVICE) for v in extra[random.integers(len(extra))])
            hit = hit.float()
            image, gap, info = render(pose[None])
            loss = CLOSE_UP_WEIGHT * ((image - real / 255).abs() * hit[..., None]).mean()
            loss = loss + 0.1 * (gap * hit).mean()
        # Nothing may stick out past the outline.
        outside = F.max_pool2d(hit[None, None], 15, 1, 7)[0, 0] == 0
        loss = loss + 0.05 * ((1 - gap) * outside).mean()
        size = torch.exp(params["scales"]).sort(1).values * 1000  # millimeters
        loss = loss + 0.02 * F.relu(size[:, 2] - MAX_LENGTH_M * 1000).mean()
        loss = loss + 0.006 * F.relu(size[:, 2] / size[:, 1].detach() - MAX_STRETCH).mean()
        # Hidden Gaussians would otherwise drift to any color.
        tie = 0.28 * (params["sh0"] - first_color).abs().mean() + 0.3 * params["shN"].abs().mean()
        tie = tie + 300 * (params["means"] - first_place).abs().mean()
        loss = loss + TIE_WEIGHT * (tie - 0.5 * torch.sigmoid(params["opacities"]).mean())
        loss.backward()
        in_view = (info["radii"][0] > 0).all(-1)
        for optimizer in optimizers:
            optimizer.step(in_view)
            optimizer.zero_grad(set_to_none=True)
        if photo:
            per_image.step()
            per_image.zero_grad(set_to_none=True)
        for fade in fades:
            fade.step()
        with torch.no_grad():  # always overlapping, so nothing shows through
            params["scales"][:, :2].clamp_(min=math.log(0.75 * SPACING_M))
        if (step + 1) % 500 == 0:
            print(f"step {step + 1} of {steps}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Sharpen a --crop splat for close viewing")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--filter-moving", action="store_true",
                        help="ignore moving objects found by objects.py")
    args = parser.parse_args()
    folder = args.sequence
    for name, maker in (("crop_views.npz", "splat.py"), ("crop.ply", "mesh.py")):
        if not (folder / name).exists():
            raise SystemExit(f"{folder / name} does not exist; run {maker} --crop first")

    start = time.time()
    data = np.load(folder / "crop_views.npz")
    views = splat.Views(folder, int(data["images"]), args.filter_moving, data["crop"].tolist(),
                        float(data.get("skip", 0)))
    if not np.array_equal(views.times[views.train], data["times"]):
        raise SystemExit("The trajectory changed; run splat.py and mesh.py --crop again")
    mesh = Mesh(folder / "crop.ply")
    model = mesh.create_gaussians()
    print(f"{len(model.params['means'])} Gaussians, {SPACING_M * 1000:.1f} mm apart")
    refine(model, views, mesh, data, args.steps)
    model.save(folder / "crop_sharp.ply")
    print(f"wrote {folder / 'crop_sharp.ply'} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
