"""Fill the holes of mesh.ply with rougher surface, into filled.ply. Run after mesh.py --detail.

1. Measure how much too far the camera reads at a distance, against the mesh, and correct it.
2. Fuse depth up to MAX_DEPTH into a coarse voxel grid. Since noise grows with the square of
   the distance, close readings count far more. Where the camera read nothing, use the
   splat's depth, up close only.
3. Keep only the surface that mesh.ply lacks and that the photos agree with: seen from them,
   it must fill a hole far more often than it hides something the camera saw behind it.
4. Color it from the photos and add it.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

import detail
import evaluate
import mesh as meshing
import mirrors
import objects
import vo

VOXEL = 0.03  # meters
MAX_DEPTH = 8.0  # meters, for the camera's depth
SPLAT_MAX_DEPTH = 3.5  # meters; past this the splat's depth is worse than the camera's
SPLAT_WEIGHT = 0.1  # of a camera reading at the same distance
MIN_VIEWS = 4  # a surface needs before it is kept
FRAME_STEP = 3  # use every third keyframe
MIN_TRIANGLES = 150  # smaller loose pieces are removed
MIN_FILLS_PER_HIDE = 3  # times a surface must fill a hole for each time it hides something
VOTE_STEP = 2  # every second photo and pixel votes
BLOCK = meshing.BLOCK


def noise_band(depth):
    """Distance around a reading in which its surface may lie: 9 cm, or 29 cm at 6 m."""
    return (0.008 * depth ** 2).clamp(min=3 * VOXEL)


class Recording:
    """Undistorted depth (m) and color of the keyframes, without moving objects."""

    def __init__(self, folder, filter_moving):
        self.folder = folder
        self.camera = vo.Camera(folder / "camera.json")
        self.maps = self.camera.undistortion_maps()
        self.files = {round(t, 6): (rgb, depth) for t, rgb, depth in vo.read_sequence(folder)}
        self.views = detail.SplatViews(folder / "splat_views.npz")
        self.times, poses = evaluate.pose_matrices(evaluate.best_trajectory(folder))
        self.speed = detail.speeds(self.times, poses)
        self.poses = self.views.correct(self.times, poses)
        self.gain, self.offset = self.views.even_out(self.times)
        self.moving = objects.MovingMask(folder) if filter_moving else None
        self.too_far = 0.0  # error in meters per square meter of distance
        self.size = cv2.imread(str(folder / self.files[round(self.times[0], 6)][0])).shape[1::-1]
        K, (width, height) = self.camera.K, self.size
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        self.rays = np.dstack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1],
                               np.ones_like(x)])
        self.mirrors = mirrors.in_world(mirrors.load(folder), self.times, self.poses)

    def moving_mask(self, k):
        """Pixels of keyframe k on a moving object."""
        width, height = self.size
        if not self.moving:
            return np.zeros((height, width), bool)
        mask = self.moving.at(self.times[k], (height, width)).astype(np.uint8)
        return cv2.remap(mask, *self.maps, cv2.INTER_NEAREST) > 0

    def depth(self, k):
        raw = cv2.imread(str(self.folder / self.files[round(self.times[k], 6)][1]),
                         cv2.IMREAD_UNCHANGED)
        depth = cv2.remap(raw, *self.maps, cv2.INTER_NEAREST) * self.camera.depth_scale
        depth = (depth - self.too_far * depth ** 2).astype(np.float32)
        if self.mirrors:
            depth = mirrors.flatten(depth, self.rays, self.poses[k],
                                    self.mirrors).astype(np.float32)
        # Depth smears across object edges; drop pixels next to a jump.
        kernel = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
        depth[(jump > 0.08 * depth) | (depth > MAX_DEPTH)] = 0
        return depth

    def color(self, k):
        image = cv2.imread(str(self.folder / self.files[round(self.times[k], 6)][0]))
        image = cv2.remap(image, *self.maps, cv2.INTER_LINEAR)[..., ::-1].astype(np.float32)
        return (image / 255 - self.offset[k]) / self.gain[k]


def measure_too_far(recording, surface, frames):
    """Median error of far readings against the mesh, per square meter of distance."""
    errors = []
    for k in frames:
        depth = recording.depth(k)
        true = surface.depth(recording.poses[k], recording.camera.K, *recording.size)
        known = (depth > 0) & (true > 3) & (true < 7) & ~recording.moving_mask(k)
        errors.append((depth[known] - true[known])[::5] / true[known][::5] ** 2)
    errors = np.concatenate(errors)
    return float(np.median(errors)) if len(errors) > 1000 else 0.0


def gather_depth(recording, splat_depth, frames, min_depth):
    """Depth of each frame and whether each pixel came from the splat."""
    def load(k):
        return recording.depth(k), recording.moving_mask(k)

    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(frames), 32):
            batch = frames[start:start + 32]
            for k, (depth, moving) in zip(batch, pool.map(load, batch)):
                guess = splat_depth.depth(recording.poses[k])
                guess[(guess > SPLAT_MAX_DEPTH) | (depth > 0)] = 0
                depth = np.where(depth > min_depth, depth, 0) + guess
                depth[moving] = 0
                yield k, torch.from_numpy(depth).cuda(), torch.from_numpy(guess > 0).cuda()


@torch.no_grad()
def fuse(recording, splat_depth, frames, min_depth=0.0):
    """Coarse voxel grid of all depth, as an Open3D grid that mesh.extract() can read."""
    K = torch.from_numpy(recording.camera.K).float().cuda()
    rays = torch.from_numpy(recording.rays).float().cuda()
    poses = torch.from_numpy(recording.poses).float().cuda()
    gathered = [(k, depth.cpu(), guessed.cpu()) for k, depth, guessed in
                gather_depth(recording, splat_depth, frames, min_depth)]

    # Blocks that hold a surface, or lie within its noise band.
    blocks = []
    for k, depth, _ in gathered:
        depth = depth[::4, ::4].cuda()
        ray, depth = rays[::4, ::4][depth > 0], depth[depth > 0][:, None]
        for shift in (-1, 0, 1):
            points = ray * (depth + shift * noise_band(depth))
            points = points @ poses[k, :3, :3].T + poses[k, :3, 3]
            blocks.append(torch.unique((points / (VOXEL * BLOCK)).floor().int(), dim=0))
    blocks, seen = torch.unique(torch.cat(blocks), dim=0, return_counts=True)
    blocks = blocks[seen >= MIN_VIEWS]
    print(f"{len(blocks)} blocks from {len(frames)} views", flush=True)

    steps = torch.arange(BLOCK, device="cuda")
    inside = torch.stack(torch.meshgrid(steps, steps, steps, indexing="ij"), -1)
    inside = inside.flip(-1).reshape(-1, 3)  # x changes fastest, as Open3D stores it
    count = len(blocks) * BLOCK ** 3
    total, weight = (torch.zeros(count, device="cuda") for _ in range(2))
    views = torch.zeros(count, dtype=torch.int16, device="cuda")
    corners = (blocks.float() + 0.5) * BLOCK * VOXEL
    reach = BLOCK * VOXEL * 0.87  # from a block's middle to its corner
    width, height = recording.size
    for k, depth, guessed in gathered:
        depth, guessed = depth.cuda(), guessed.cuda()
        R, center = poses[k, :3, :3], poses[k, :3, 3]
        middle = (corners - center) @ R
        z = middle[:, 2].clamp(min=reach)
        margin = reach * K[0, 0] / z * 1.5
        u, v = (middle[:, i] / z * K[i, i] + K[i, 2] for i in (0, 1))
        near = torch.nonzero((middle[:, 2] > -reach) & (middle[:, 2] < MAX_DEPTH + 1)
                             & (u > -margin) & (u < width + margin)
                             & (v > -margin) & (v < height + margin))[:, 0]
        for part in near.split(2000):
            voxels = (blocks[part][:, None] * BLOCK + inside).reshape(-1, 3) * VOXEL
            at = (part[:, None] * BLOCK ** 3 + torch.arange(BLOCK ** 3, device="cuda")).ravel()
            local = (voxels - center) @ R
            z = local[:, 2]
            u, v = ((local[:, i] / z.clamp(min=0.1) * K[i, i] + K[i, 2]).round().long()
                    for i in (0, 1))
            ok = (z > 0.2) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
            at, z, u, v = at[ok], z[ok], u[ok], v[ok]
            reading = depth[v, u]
            band = noise_band(reading)
            ahead = (reading - z) / band
            ok = (reading > 0) & (ahead > -1)
            trust = 1 / reading.clamp(min=1) ** 4
            trust = torch.where(guessed[v, u], SPLAT_WEIGHT * trust, trust)[ok]
            at = at[ok]
            total[at] += trust * ahead[ok].clamp(max=1)
            weight[at] += trust
            views[at] += 1

    core = o3d.core
    grid = o3d.t.geometry.VoxelBlockGrid(*meshing.ATTRIBUTES, voxel_size=VOXEL,
                                         block_resolution=BLOCK, block_count=len(blocks) + 1)
    shape = (len(blocks), BLOCK, BLOCK, BLOCK, 1)
    kept = torch.where(views >= MIN_VIEWS, meshing.MIN_WEIGHT + 1, 0.0)
    distance = total / weight.clamp(min=1e-12)
    grid.hashmap().insert(core.Tensor(blocks.cpu().numpy()), [
        core.Tensor(distance.cpu().numpy().reshape(shape)),
        core.Tensor(kept.cpu().numpy().reshape(shape)),
        core.Tensor(np.full((*shape[:4], 3), 0.5, np.float32))])
    return grid


def missing_part(new, surface, recording, frames):
    """The part of new that fills holes of the finished mesh, judged from the given frames."""
    labels, sizes, _ = new.cluster_connected_triangles()
    new.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < MIN_TRIANGLES)
    triangles = np.asarray(new.triangles)
    new_scene = detail.Surface(new).scene
    K, size = o3d.core.Tensor(recording.camera.K), recording.size
    fills, hides = np.zeros((2, len(triangles)))

    def load(k):
        step = (slice(None, None, VOTE_STEP),) * 2
        return recording.depth(k)[step], recording.moving_mask(k)[step]

    with ThreadPoolExecutor(8) as pool:
        for k, (read, moving) in zip(frames, pool.map(load, frames)):
            to_camera = o3d.core.Tensor(np.linalg.inv(recording.poses[k]))
            rays = new_scene.create_rays_pinhole(K, to_camera, *size).numpy()
            rays = o3d.core.Tensor(rays[::VOTE_STEP, ::VOTE_STEP].copy())
            old = surface.scene.cast_rays(rays)["t_hit"].numpy()
            hit = new_scene.cast_rays(rays)
            depth, which = hit["t_hit"].numpy(), hit["primitive_ids"].numpy()
            seen = np.isfinite(depth) & (depth < old) & ~moving
            behind = np.maximum(read, np.where(np.isfinite(old), old, 0))
            hiding = seen & (depth < behind - (0.06 + 0.01 * behind ** 2))
            filling = seen & ~hiding & ~np.isfinite(old)
            fills += np.bincount(which[filling], minlength=len(triangles))
            hides += np.bincount(which[hiding], minlength=len(triangles))

    def with_neighbors(votes):
        at_corners = np.bincount(triangles.ravel(), np.repeat(votes, 3), len(new.vertices))
        return at_corners[triangles].sum(1)

    useful = with_neighbors(fills) > MIN_FILLS_PER_HIDE * with_neighbors(hides)
    new.remove_triangles_by_mask(~useful)
    return new.remove_unreferenced_vertices()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--filter-moving", action="store_true",
                        help="leave out moving objects found by objects.py")
    args = parser.parse_args()
    folder = args.sequence
    for name, maker in (("mesh.ply", "mesh.py --detail"), ("splat.ply", "splat.py")):
        if not (folder / name).exists():
            raise SystemExit(f"{folder / name} does not exist; run {maker} first")

    recording = Recording(folder, args.filter_moving)
    finished = o3d.io.read_triangle_mesh(str(folder / "mesh.ply"))
    surface = detail.Surface(finished)
    frames = np.flatnonzero(recording.times - recording.times[0] >= recording.views.skip)
    recording.too_far = measure_too_far(recording, surface, frames[::len(frames) // 40 + 1])
    print(f"the camera reads {recording.too_far * 3600:.0f} cm too far at 6 m; corrected")

    K, size = recording.camera.K, recording.size
    splat_depth = detail.SplatDepth(folder / "splat.ply", K, *size)
    grid = fuse(recording, splat_depth, frames[::FRAME_STEP])
    del splat_depth
    torch.cuda.empty_cache()
    index = {round(t, 6): k for k, t in enumerate(recording.times)}
    keys = [index[round(t, 6)] for t in recording.views.times]
    new = missing_part(meshing.extract(grid, VOXEL), surface, recording, keys[::VOTE_STEP])
    if not len(new.triangles):
        raise SystemExit("Nothing to fill")
    print(f"adding {new.get_surface_area():.0f} m2 to {finished.get_surface_area():.0f} m2",
          flush=True)
    new_surface = detail.Surface(new)
    new = detail.subdivide(detail.subdivide(new))  # color is finer than the surface
    new.compute_vertex_normals()

    def photo(i):
        depth = np.stack([part.depth(recording.views.poses[i], K, *size)
                          for part in (surface, new_surface)]).astype(np.float32)
        depth = np.where(depth > 0, depth, np.inf).min(0)
        depth[np.isinf(depth) | recording.moving_mask(keys[i])] = 0
        return recording.color(keys[i]), depth

    colors, share = detail.color_points(new.vertices, new.vertex_normals, new.vertex_colors,
                                        recording.views, photo, K, recording.speed[keys])
    new.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    print(f"{share:.0%} of the new points colored from their best photos")
    finished += new
    out = folder / "filled.ply"
    if not o3d.io.write_triangle_mesh(str(out), finished):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(finished.vertices)} vertices, {len(new.vertices)} of them new")


if __name__ == "__main__":
    main()
