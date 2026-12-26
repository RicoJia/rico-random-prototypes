"""Work with a finished mesh: its depth from any camera, finer triangles, sharper color.

Used by mesh.py --detail, fill.py and polish.py. Each surface point takes its color from the
photos that saw it best, instead of from an average of all of them.
"""

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

TOLERANCE_M = 0.02  # between a point and the depth of a photo that sees it
BEST_PHOTO_POWER = 3  # higher favors the best photos more strongly over averaging
MIN_FACING = 0.2  # cosine of the steepest angle a photo may color a surface from
POINTS_PER_CHUNK = 2_000_000


class Surface:
    """Depth of the finished mesh from any camera, without the gaps of measured depth."""

    def __init__(self, mesh):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def depth(self, pose, K, width, height):
        rays = self.scene.create_rays_pinhole(K, np.linalg.inv(pose), width, height)
        depth = self.scene.cast_rays(rays)["t_hit"].numpy()
        depth[~np.isfinite(depth)] = 0
        return depth


def subdivide(mesh):
    """Split every triangle in four at its edge midpoints, halving the point spacing."""
    points, colors = np.asarray(mesh.vertices), np.asarray(mesh.vertex_colors)
    triangles = np.asarray(mesh.triangles).astype(np.int64)
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    keys, which = np.unique(edges[:, 0] * len(points) + edges[:, 1], return_inverse=True)
    a, b = keys // len(points), keys % len(points)
    ab, bc, ca = (which.reshape(-1, 3) + len(points)).T
    v0, v1, v2 = triangles.T
    split = np.stack([v0, ab, ca, v1, bc, ab, v2, ca, bc, ab, bc, ca], 1).reshape(-1, 3)
    out = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.vstack([points, (points[a] + points[b]) / 2])),
        o3d.utility.Vector3iVector(split.astype(np.int32)))
    out.vertex_colors = o3d.utility.Vector3dVector(
        np.vstack([colors, (colors[a] + colors[b]) / 2]))
    return out


@torch.no_grad()
def color_points(points, normals, fallback, views, load, K, speeds, tolerance_m=TOLERANCE_M):
    """Color each point from the photos that saw it closest, squarest and with least blur.

    load(i) returns the color, evened out in brightness, and depth (m) of photo i, both
    without lens distortion. speeds holds the camera's speed at each photo. Points that no
    photo saw keep their fallback color."""
    points, normals = (torch.from_numpy(np.asarray(v, np.float32)).cuda()
                       for v in (points, normals))
    total = torch.zeros(len(points), 3, device="cuda")
    weight = torch.zeros(len(points), device="cuda")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for i, pose in enumerate(views.poses):
        color, depth = (torch.from_numpy(v).cuda() for v in load(i))
        height, width = depth.shape
        gain = torch.from_numpy(np.exp(views.exposure[i, :3])).float().cuda()
        offset = torch.from_numpy(views.exposure[i, 3:]).float().cuda()
        full = ((1 - offset) / gain).min()  # the brightest this photo could record
        rotation, center = (torch.from_numpy(v).float().cuda() for v in (pose[:3, :3], pose[:3, 3]))
        turn, move = np.linalg.norm(speeds[i, :3]), np.linalg.norm(speeds[i, 3:])
        for start in range(0, len(points), POINTS_PER_CHUNK):
            part = slice(start, start + POINTS_PER_CHUNK)
            ray = points[part] - center
            local = ray @ rotation
            z = local[:, 2]
            x = local[:, 0] / z.clamp(min=0.1) * fx + cx
            y = local[:, 1] / z.clamp(min=0.1) * fy + cy
            seen = (z > 0.2) & (x > 3) & (y > 3) & (x < width - 4) & (y < height - 4)
            at = torch.nonzero(seen)[:, 0]
            if not len(at):
                continue
            x, y, z, ray = x[at], y[at], z[at], ray[at]
            facing = -(ray * normals[part][at]).sum(1) / ray.norm(dim=1)
            measured = depth[y.round().long(), x.round().long()]
            miss = (measured - z).abs() / (tolerance_m + 0.01 * z ** 2)
            ok = (measured > 0) & (miss < 3)
            ok &= facing > MIN_FACING
            at, x, y, z, facing, miss = (v[ok] for v in (at, x, y, z, facing, miss))
            if not len(at):
                continue
            grid = torch.stack([(x + 0.5) / width, (y + 0.5) / height], -1) * 2 - 1
            seen = F.grid_sample(color.permute(2, 0, 1)[None], grid[None, None],
                                 align_corners=False)[0, :, 0].T
            blur = (turn + move / z) * views.shutter[i] * fx  # pixels
            quality = (facing / z ** 2 / (1 + blur ** 2)) ** BEST_PHOTO_POWER
            # Fade out instead of cutting off, which would leave seams.
            edge = torch.minimum(torch.minimum(x, width - x), torch.minimum(y, height - y))
            quality = quality * (edge / 60).clamp(max=1) ** 2
            quality = quality * ((full - seen.amax(1)) / (0.1 * full)).clamp(1e-4, 1)
            quality = quality * torch.where(miss < 1, 1.0, 1e-4)  # a last resort
            at = at + start
            total.index_add_(0, at, seen * quality[:, None])
            weight.index_add_(0, at, quality)
    found = weight > 0
    out = torch.from_numpy(np.asarray(fallback, np.float32)).cuda()
    out[found] = (total[found] / weight[found][:, None]).clamp(0, 1)
    return out.clamp(0, 1).cpu().numpy(), found.float().mean().item()
