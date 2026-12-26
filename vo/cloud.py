"""Build cloud_clean.ply: a point cloud of measured surface only, with its uncertainty.

Run after align.py. Nothing in it is guessed, so its gaps are places the camera never
measured.

1. Average all depth readings per 1 cm cell. Since the camera's noise grows with the square
   of the distance, close readings count far more.
2. Remove points that few photos saw, or that too many photos saw through. A photo sees
   through a point only if nothing around that pixel is as close, which protects thin things
   such as chair legs.
3. Where the points around a point form a flat patch, move it onto that patch. This joins
   the layers of a wall seen at different times, and leaves edges alone.
4. Merge the points per cell again, and remove loose specks.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

import align
import evaluate

SPACING = 0.01  # meters between points
MAX_DEPTH = 4.0  # meters
NOISE = 0.002  # meters of error per square meter of distance
NOISE_FLOOR = 0.003  # meters
MIN_VIEWS = 4  # photos that measured a point
VOTE_STEP = 3  # every third keyframe votes on whether points are there
MIN_SEEN_PER_THROUGH = 2  # times a point must be seen for each time it is seen through
PATCH_RADIUS = 0.06  # meters; must be well above the noise, or walls do not look flat
PATCH_SAMPLE = 4  # every fourth point, at random, stands for the points around it
PATCH_NEIGHBORS = 64
FLATTEN_ROUNDS = 3
MAX_THICKNESS_SHARE = 0.4  # of a patch's width; thicker ones are not flat
MIN_NORMAL_AGREEMENT = 0.95  # cosine
MAX_MOVE = 0.02  # meters
MIN_NEIGHBORS = 6  # sampled ones; fewer than this is a loose speck
CHUNK = 400_000
REGIONS = 8
# Columns summed per cell
POSITION, COLOR, TOWARD_CAMERA = slice(0, 3), slice(3, 6), slice(6, 9)
WEIGHT, VIEWS = 9, 10


def noise(depth):
    return (NOISE * depth ** 2).clamp(min=NOISE_FLOOR)


def cell_keys(points):
    cells = (points / SPACING).floor().long() + 2 ** 20
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def sum_per_cell(keys, values):
    keys, which = torch.unique(keys, return_inverse=True)
    return keys, torch.zeros(len(keys), values.shape[1], device=values.device).index_add_(
        0, which, values)


def read_frames(recording, frames, with_color=True):
    """Yields each frame's index, depth without object edges, and color."""
    def load(k):
        depth = recording.depth(k)
        kernel = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
        depth[(jump > 0.05 * depth) | (depth > MAX_DEPTH)] = 0
        if not with_color:
            return depth, None
        color = cv2.imread(str(recording.folder / recording.files[round(recording.times[k], 6)][0]))
        return depth, cv2.remap(color, *recording.maps, cv2.INTER_LINEAR)[..., ::-1].copy()

    with ThreadPoolExecutor(12) as pool:
        for start in range(0, len(frames), 48):  # small batches bound memory
            batch = frames[start:start + 48]
            yield from ((k, *loaded) for k, loaded in zip(batch, pool.map(load, batch)))


def gather(recording, poses, frames):
    """Sums of all readings per cell."""
    rays = torch.from_numpy(recording.rays).cuda()
    waiting, merged = [], []
    for k, depth, color in read_frames(recording, frames):
        depth, color = torch.from_numpy(depth).cuda(), torch.from_numpy(color).cuda()
        seen = depth > 0.3
        z = depth[seen][:, None]
        toward = rays[seen] @ poses[k, :3, :3].T
        if not len(z):
            continue
        points = toward * z + poses[k, :3, 3]
        weight = 1 / noise(z) ** 2
        # Summing far from zero would lose precision, so sum positions within the cell.
        corner = (points / SPACING).floor() * SPACING
        point_keys = cell_keys(points)
        frame_keys, frame_sums = sum_per_cell(point_keys, torch.cat([
            (points - corner) * weight, color[seen] / 255 * weight, -toward * weight, weight,
            torch.ones_like(z)], 1))
        # Readings of one photo share their errors, so together they count as one.
        frame_sums /= frame_sums[:, VIEWS:].clone()
        waiting.append((frame_keys, frame_sums))
        if len(waiting) == 48:
            merged.append([v.cpu() for v in sum_per_cell(*map(torch.cat, zip(*waiting)))])
            waiting = []
    if waiting:
        merged.append([v.cpu() for v in sum_per_cell(*map(torch.cat, zip(*waiting)))])

    # The GPU cannot hold the whole house at once, so join the batches one region at a time.
    sample = torch.cat([keys[::100] for keys, _ in merged]).sort().values
    limits = sample[torch.linspace(0, len(sample) - 1, REGIONS + 1).long()]
    limits[0], limits[-1] = 0, 2 ** 62
    result = []
    for low, high in zip(limits[:-1], limits[1:]):
        parts = []
        for keys, sums in merged:  # sorted by key
            start, end = torch.searchsorted(keys, torch.stack([low, high])).tolist()
            parts.append((keys[start:end], sums[start:end]))
        keys, sums = sum_per_cell(*(torch.cat(v).cuda() for v in zip(*parts)))
        kept = sums[:, VIEWS] >= MIN_VIEWS
        result.append((keys[kept], sums[kept]))
    keys, sums = map(torch.cat, zip(*result))
    cells = torch.stack([keys >> 42, keys >> 21 & 2 ** 21 - 1, keys & 2 ** 21 - 1], 1) - 2 ** 20
    sums[:, :WEIGHT] /= sums[:, WEIGHT:WEIGHT + 1]
    sums[:, POSITION] += cells * SPACING
    return sums


def really_there(points, recording, poses, frames):
    """Whether photos see each point far more often than they see through it."""
    K = recording.camera.K
    width, height = recording.camera.size
    seen, through = torch.zeros(2, len(points), device="cuda")
    for k, depth, _ in read_frames(recording, frames, with_color=False):
        depth[depth == 0] = np.inf
        # The closest reading around each pixel; no verdict next to a missing one.
        missing = cv2.dilate(np.isinf(depth).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        closest = cv2.erode(depth, np.ones((3, 3), np.uint8))
        closest[missing] = 0
        closest = torch.from_numpy(closest).cuda()
        x, y, z = ((points - poses[k, :3, 3]) @ poses[k, :3, :3]).unbind(1)
        u, v = ((axis / z.clamp(min=0.1) * K[n, n] + K[n, 2]).round().long()
                for n, axis in enumerate((x, y)))
        shown = torch.nonzero((z > 0.3) & (z < MAX_DEPTH) & (u >= 0) & (v >= 0)
                              & (u < width) & (v < height))[:, 0]
        reading, z = closest[v[shown], u[shown]], z[shown]
        band = (3 * noise(z)).clamp(min=0.03)
        seen[shown] += (reading > 0) & ((reading - z).abs() <= band)
        through[shown] += reading > z + band
    return seen > MIN_SEEN_PER_THROUGH * through


def patch_shape(covariance):
    """Thickness, smaller width and normal of patches, in closed form, since the GPU's
    eigenvalue solver needs far more memory than there is."""
    scale = covariance.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)
    A = covariance.double() / scale[:, None, None]
    unit = torch.eye(3, dtype=A.dtype, device=A.device)
    B = A - unit / 3
    radius = ((B ** 2).sum((1, 2)) / 6).sqrt().clamp(min=1e-9)
    angle = (torch.linalg.det(B) / (2 * radius ** 3)).clamp(-1, 1).acos() / 3
    largest = 1 / 3 + 2 * radius * angle.cos()
    smallest = 1 / 3 + 2 * radius * (angle + 2 * torch.pi / 3).cos()
    rows = A - smallest[:, None, None] * unit
    crosses = torch.stack([torch.linalg.cross(rows[:, a], rows[:, b])
                           for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    longest = crosses.norm(dim=2).argmax(1)
    normal = crosses[torch.arange(len(A), device=A.device), longest]
    lengths = (torch.stack([smallest, 1 - smallest - largest], 1).clamp(min=0)
               * scale[:, None]).sqrt()
    return (*lengths.float().unbind(1), torch.nn.functional.normalize(normal).float())


@torch.no_grad()
def flatten(points, weight, toward):
    """Moves points onto the flat patch around them. Returns them with their normals."""
    sample = torch.randperm(len(points), device="cuda",
                            generator=torch.Generator("cuda").manual_seed(0))
    sample = sample[:len(points) // PATCH_SAMPLE]
    nearest = cKDTree(points[sample].cpu().numpy()).query(
        points.cpu().numpy(), PATCH_NEIGHBORS, distance_upper_bound=PATCH_RADIUS,
        workers=14)[1].astype(np.int32)
    normals = torch.zeros_like(points)
    flat = torch.zeros(len(points), dtype=torch.bool, device="cuda")
    for n in range(FLATTEN_ROUNDS + 1):
        offset = torch.zeros(len(points), device="cuda")
        for start in range(0, len(points), CHUNK):
            part = slice(start, start + CHUNK)
            index = torch.from_numpy(nearest[part]).cuda().long()
            there = index < len(sample)
            index = sample[index.where(there, 0)]
            share = weight[index] * there
            share = share / share.sum(1, keepdim=True).clamp(min=1e-12)
            around = points[index] - points[part][:, None]
            middle = (share[..., None] * around).sum(1)
            spread = around - middle[:, None]
            thickness, width, normal = patch_shape(
                torch.einsum("nk,nka,nkb->nab", share, spread, spread))
            normal = normal * torch.where((normal * toward[part]).sum(1) < 0, -1, 1)[:, None]
            flat[part] = ((there.sum(1) >= MIN_NEIGHBORS)
                          & (thickness < MAX_THICKNESS_SHARE * width))
            offset[part] = (middle * normal).sum(1)
            normals[part] = normal
        if n == FLATTEN_ROUNDS:
            return points, normals, torch.from_numpy((nearest < len(sample)).sum(1)).cuda()
        # Next to an edge, the normals around a point disagree.
        for start in range(0, len(points), CHUNK):
            part = slice(start, start + CHUNK)
            index = torch.from_numpy(nearest[part]).cuda().long()
            there = index < len(sample)
            index = sample[index.where(there, 0)]
            agreement = (normals[index] * normals[part][:, None]).sum(-1)
            flat[part] &= (agreement * there).sum(1) > MIN_NORMAL_AGREEMENT * there.sum(1)
        move = offset.clamp(-MAX_MOVE / FLATTEN_ROUNDS, MAX_MOVE / FLATTEN_ROUNDS) * flat
        points = points + move[:, None] * normals


def build(recording, poses, frames):
    """Position, color, normal, random error (m) and number of photos of every point."""
    poses = torch.from_numpy(poses).float().cuda()
    cells = gather(recording, poses, frames)
    print(f"{len(cells) / 1e6:.1f} million cells measured", flush=True)
    cells = cells[really_there(cells[:, POSITION], recording, poses, frames[::VOTE_STEP])]
    print(f"{len(cells) / 1e6:.1f} million after removing what photos see through", flush=True)
    points, normals, around = flatten(cells[:, POSITION], cells[:, WEIGHT],
                                      cells[:, TOWARD_CAMERA])
    kept = around >= MIN_NEIGHBORS
    points, normals, cells = points[kept], normals[kept], cells[kept]
    weight = cells[:, WEIGHT:WEIGHT + 1]
    middle = points.mean(0)
    _, sums = sum_per_cell(cell_keys(points), torch.cat([
        (points - middle) * weight, cells[:, COLOR] * weight, normals * weight, weight,
        cells[:, VIEWS:] * weight], 1))
    weight = sums[:, 9:10]
    sums[:, :9] /= weight
    return (sums[:, :3] + middle, sums[:, 3:6], torch.nn.functional.normalize(sums[:, 6:9]),
            weight ** -0.5, sums[:, 10:] / weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--filter-moving", action="store_true",
                        help="leave out moving objects found by objects.py")
    parser.add_argument("--start", type=float, default=0, help="seconds to leave out at the start")
    args = parser.parse_args()
    folder = args.sequence
    path = evaluate.best_trajectory(folder)
    print(f"using {path.name}")
    times, poses = evaluate.pose_matrices(path)
    recording = align.Recording(folder, times, args.filter_moving)
    frames = np.flatnonzero(times - times[0] >= args.start)
    points, colors, normals, uncertainty, views = (
        o3d.core.Tensor(values.cpu().numpy()) for values in build(recording, poses, frames))
    cloud = o3d.t.geometry.PointCloud(points)
    cloud.point.colors = (colors * 255).to(o3d.core.uint8)
    cloud.point.normals = normals
    cloud.point.uncertainty, cloud.point.views = uncertainty, views
    out = folder / "cloud_clean.ply"
    if not o3d.t.io.write_point_cloud(str(out), cloud):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(points) / 1e6:.1f} million points, median random "
          f"error {np.median(uncertainty.numpy()) * 1000:.1f} mm, on top of the path's own error")


if __name__ == "__main__":
    main()
