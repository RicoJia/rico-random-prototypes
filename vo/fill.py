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

import numpy as np
import open3d as o3d
import torch

import mesh as meshing
import recording
import splat
import surface

VOXEL_M = 0.03
MAX_DEPTH_M = 8.0  # for the camera's depth
SPLAT_MAX_DEPTH_M = 3.5  # past this the splat's depth is worse than the camera's
SPLAT_WEIGHT = 0.1  # of a camera reading at the same distance
MIN_VIEWS = 4  # a surface needs before it is kept
KEYFRAME_STEP = 3  # use every third keyframe
MIN_TRIANGLES = 150  # smaller loose pieces are removed
MIN_FILLS_PER_HIDE = 3  # times a surface must fill a hole for each time it hides something
VOTE_STEP = 2  # every second photo and pixel votes
VOXELS_PER_BLOCK_SIDE = meshing.VOXELS_PER_BLOCK_SIDE
VOXELS_PER_BLOCK = VOXELS_PER_BLOCK_SIDE ** 3
BLOCK_SIDE_M = VOXELS_PER_BLOCK_SIDE * VOXEL_M


def noise_band_m(depth):
    """Distance around a reading in which its surface may lie: 9 cm, or 29 cm at 6 m."""
    return (0.008 * depth ** 2).clamp(min=3 * VOXEL_M)


class FillRecording(meshing.MeshRecording):
    """The keyframes on the splat's path, with depth up to MAX_DEPTH_M."""

    def surface_depth(self, k):
        """Depth without object edges. Moving objects are still in it."""
        depth = self.depth(k)
        depth[recording.object_edges(depth, max_jump_share=0.08) | (depth > MAX_DEPTH_M)] = 0
        return depth


def measure_depth_bias(frames, mesh_surface, keyframes):
    """Median error of far readings against the mesh, per square meter of distance."""
    errors = []
    for k in keyframes:
        depth = frames.surface_depth(k)
        true = mesh_surface.depth(frames.poses[k], frames.camera.K, *frames.camera.size)
        known = (depth > 0) & (true > 3) & (true < 7) & ~frames.moving_pixels(k)
        errors.append((depth[known] - true[known])[::5] / true[known][::5] ** 2)
    errors = np.concatenate(errors)
    return float(np.median(errors)) if len(errors) > 1000 else 0.0


def read_depth(frames, splat_depth, keyframes):
    """Yields each keyframe, its depth, and which pixels came from the splat."""
    def load(k):
        return frames.surface_depth(k), frames.moving_pixels(k)

    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(keyframes), 32):
            batch = keyframes[start:start + 32]
            for k, (depth, moving) in zip(batch, pool.map(load, batch)):
                guess = splat_depth.depth(frames.poses[k])
                guess[(guess > SPLAT_MAX_DEPTH_M) | (depth > 0)] = 0
                depth = depth + guess
                depth[moving] = 0
                yield k, torch.from_numpy(depth).cuda(), torch.from_numpy(guess > 0).cuda()


@torch.no_grad()
def fuse(frames, splat_depth, keyframes):
    """Coarse voxel grid of all depth, as an Open3D grid that mesh.extract_surface() can read."""
    K = torch.from_numpy(frames.camera.K).float().cuda()
    rays = torch.from_numpy(frames.rays).float().cuda()
    poses = torch.from_numpy(frames.poses).float().cuda()
    readings = [(k, depth.cpu(), guessed.cpu())
                for k, depth, guessed in read_depth(frames, splat_depth, keyframes)]

    # Blocks that hold a surface, or lie within its noise band.
    blocks = []
    for k, depth, _ in readings:
        depth = depth[::4, ::4].cuda()
        ray, depth = rays[::4, ::4][depth > 0], depth[depth > 0][:, None]
        for shift in (-1, 0, 1):
            points = ray * (depth + shift * noise_band_m(depth))
            points = points @ poses[k, :3, :3].T + poses[k, :3, 3]
            blocks.append(torch.unique((points / BLOCK_SIDE_M).floor().int(), dim=0))
    blocks, seen = torch.unique(torch.cat(blocks), dim=0, return_counts=True)
    blocks = blocks[seen >= MIN_VIEWS]
    print(f"{len(blocks)} blocks from {len(keyframes)} views", flush=True)

    steps = torch.arange(VOXELS_PER_BLOCK_SIDE, device="cuda")
    inside = torch.stack(torch.meshgrid(steps, steps, steps, indexing="ij"), -1)
    inside = inside.flip(-1).reshape(-1, 3)  # x changes fastest, as Open3D stores it
    count = len(blocks) * VOXELS_PER_BLOCK
    total, weight = (torch.zeros(count, device="cuda") for _ in range(2))
    views = torch.zeros(count, dtype=torch.int16, device="cuda")
    middles = (blocks.float() + 0.5) * BLOCK_SIDE_M
    reach = BLOCK_SIDE_M * 0.87  # from a block's middle to its corner
    width, height = frames.camera.size
    for k, depth, guessed in readings:
        depth, guessed = depth.cuda(), guessed.cuda()
        rotation, center = poses[k, :3, :3], poses[k, :3, 3]
        middle = (middles - center) @ rotation
        z = middle[:, 2].clamp(min=reach)
        margin = reach * K[0, 0] / z * 1.5
        u, v = (middle[:, i] / z * K[i, i] + K[i, 2] for i in (0, 1))
        near = torch.nonzero((middle[:, 2] > -reach) & (middle[:, 2] < MAX_DEPTH_M + 1)
                             & (u > -margin) & (u < width + margin)
                             & (v > -margin) & (v < height + margin))[:, 0]
        for part in near.split(2000):
            voxels = blocks[part][:, None] * VOXELS_PER_BLOCK_SIDE + inside
            voxels = voxels.reshape(-1, 3) * VOXEL_M
            at = part[:, None] * VOXELS_PER_BLOCK
            at = (at + torch.arange(VOXELS_PER_BLOCK, device="cuda")).ravel()
            local = (voxels - center) @ rotation
            z = local[:, 2]
            u, v = ((local[:, i] / z.clamp(min=0.1) * K[i, i] + K[i, 2]).round().long()
                    for i in (0, 1))
            ok = (z > 0.2) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
            at, z, u, v = at[ok], z[ok], u[ok], v[ok]
            reading = depth[v, u]
            band = noise_band_m(reading)
            ahead = (reading - z) / band
            ok = (reading > 0) & (ahead > -1)
            trust = 1 / reading.clamp(min=1) ** 4
            trust = torch.where(guessed[v, u], SPLAT_WEIGHT * trust, trust)[ok]
            at = at[ok]
            total[at] += trust * ahead[ok].clamp(max=1)
            weight[at] += trust
            views[at] += 1

    core = o3d.core
    grid = o3d.t.geometry.VoxelBlockGrid(
        *meshing.ATTRIBUTES, voxel_size=VOXEL_M, block_resolution=VOXELS_PER_BLOCK_SIDE,
        block_count=len(blocks) + 1)
    shape = (len(blocks), *[VOXELS_PER_BLOCK_SIDE] * 3, 1)
    kept = torch.where(views >= MIN_VIEWS, meshing.MIN_WEIGHT + 1, 0.0)
    distance = total / weight.clamp(min=1e-12)
    grid.hashmap().insert(core.Tensor(blocks.cpu().numpy()), [
        core.Tensor(distance.cpu().numpy().reshape(shape)),
        core.Tensor(kept.cpu().numpy().reshape(shape)),
        core.Tensor(np.full((*shape[:4], 3), 0.5, np.float32))])
    return grid


def keep_hole_filling_part(new, mesh_surface, frames, keyframes):
    """Keeps the part of new that fills holes of the finished mesh, judged from the given
    keyframes."""
    meshing.remove_small_pieces(new, MIN_TRIANGLES)
    triangles = np.asarray(new.triangles)
    new_scene = surface.Surface(new).scene
    K, size = o3d.core.Tensor(frames.camera.K), frames.camera.size
    fills, hides = np.zeros((2, len(triangles)))

    def load(k):
        step = (slice(None, None, VOTE_STEP),) * 2
        return frames.surface_depth(k)[step], frames.moving_pixels(k)[step]

    with ThreadPoolExecutor(8) as pool:
        for k, (read, moving) in zip(keyframes, pool.map(load, keyframes)):
            to_camera = o3d.core.Tensor(np.linalg.inv(frames.poses[k]))
            rays = new_scene.create_rays_pinhole(K, to_camera, *size).numpy()
            rays = o3d.core.Tensor(rays[::VOTE_STEP, ::VOTE_STEP].copy())
            old = mesh_surface.scene.cast_rays(rays)["t_hit"].numpy()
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

    frames = FillRecording(folder, args.filter_moving, folder / "splat_views.npz")
    finished = o3d.io.read_triangle_mesh(str(folder / "mesh.ply"))
    mesh_surface = surface.Surface(finished)
    keyframes = np.flatnonzero(frames.times - frames.times[0] >= frames.views.skip)
    frames.depth_bias = measure_depth_bias(
        frames, mesh_surface, keyframes[::len(keyframes) // 40 + 1])
    print(f"the camera reads {frames.depth_bias * 3600:.0f} cm too far at 6 m; corrected")

    K, size = frames.camera.K, frames.camera.size
    splat_depth = splat.SplatDepth(folder / "splat.ply", K, *size)
    grid = fuse(frames, splat_depth, keyframes[::KEYFRAME_STEP])
    del splat_depth
    torch.cuda.empty_cache()
    new = keep_hole_filling_part(meshing.extract_surface(grid, VOXEL_M), mesh_surface, frames,
                                 frames.photo_keyframes[::VOTE_STEP])
    if not len(new.triangles):
        raise SystemExit("Nothing to fill")
    print(f"adding {new.get_surface_area():.0f} m2 to {finished.get_surface_area():.0f} m2",
          flush=True)
    new_surface = surface.Surface(new)
    new = surface.subdivide(surface.subdivide(new))  # color is finer than the surface
    new.compute_vertex_normals()

    frames.poses[frames.photo_keyframes] = frames.views.poses

    def load(k):
        depth = np.stack([part.depth(frames.poses[k], K, *size)
                          for part in (mesh_surface, new_surface)]).astype(np.float32)
        depth = np.where(depth > 0, depth, np.inf).min(0)
        depth[np.isinf(depth) | frames.moving_pixels(k)] = 0
        return frames.color(k), depth

    share = meshing.color_from_best_photos(new, frames, load, surface.TOLERANCE_M)
    print(f"{share:.0%} of the new points colored from their best photos")
    finished += new
    out = folder / "filled.ply"
    if not o3d.io.write_triangle_mesh(str(out), finished):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(finished.vertices)} vertices, {len(new.vertices)} of them new")


if __name__ == "__main__":
    main()
