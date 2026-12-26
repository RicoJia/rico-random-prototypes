"""Refine the camera path so that surfaces and photos seen more than once line up.

Run after loop.py. Writes trajectory_aligned.txt.

1. Match pairs of photos of the same place: redraw one from the other's position using its
   depth, and measure how far each patch of the picture is off (optical flow). This is
   sharp along the surface, but weak toward it.
2. Match pairs of submaps, each made of 3 s of depth, by their surfaces (point-to-plane
   ICP). This is sharp toward a surface, but blind along it, so directions that too little
   surface faces are left out.
3. Solve for the path that fits both, the motion of the input path, and gravity.
4. Repeat from the new path, since better overlap gives better matches.

Some photo pairs are left out of the solve, and only used to check the result.
"""

import argparse
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import gtsam
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import loop
import recording

ROUNDS = 3
THREADS = 12

# Photo pairs
PHOTO_SHRINK = 2  # photos are matched at half size
MIN_REVISIT_GAP_S = 10.0  # pairs further apart than this are revisits
NEIGHBOR_GAP_S = 1.5, 6.0
MAX_REVISIT_PAIRS, MAX_NEIGHBOR_PAIRS = 2400, 900
CHECK_SHARE = 0.15  # of the pairs, left out of the solve
MAX_CAMERA_DISTANCE_M = 1.2
MAX_VIEW_ANGLE_DEG = 35
PHOTO_MAX_DEPTH_M = 4.0
MIN_PIXELS = 600
PIXELS_PER_READING = 150  # neighboring pixels share their errors
PHOTO_SIGMA_FLOOR = np.array([0.0015] * 3 + [0.004] * 3)  # radians, meters
PHOTO_REPEATS = 4  # pairs of nearby photos that share their errors

# Submaps
SUBMAP_KEYFRAMES = 30  # 3 s
SUBMAP_MAX_DEPTH_M = 3.5
SUBMAP_VOXEL_M = 0.02
MIN_VOXEL_POINTS = 4
MIN_OVERLAP = 0.15
MIN_FACING = 0.04  # share of the surface that must face a direction to measure it
POINTS_PER_READING = 200
SURFACE_SIGMA_FLOOR_M = 0.005

MAX_SHIFT_M, MAX_TURN_DEG = 0.25, 3.0  # a larger correction is a false match
STEP_SIGMA_SHARE = 0.4  # of loop.py's drift per keyframe step


def cross_matrices(vectors):
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(-1, 3, 3)


def is_plausible_correction(before, after):
    change = np.linalg.inv(before) @ after
    return (np.linalg.norm(change[:3, 3]) < MAX_SHIFT_M
            and np.degrees(recording.rotation_angle(change[:3, :3])) < MAX_TURN_DEG)


class AlignRecording(recording.Recording):
    """The keyframes as align.py compares them: small gray photos, and sparse points."""

    def __init__(self, folder, times, filter_moving):
        super().__init__(folder, times, filter_moving, recording.DEPTH_BIAS)
        self.rays = self.rays.astype(np.float32)
        self.gray_and_depth = functools.lru_cache(None)(self.load_gray_and_depth)

    def load_gray_and_depth(self, k):
        """Small gray photo with evened-out local contrast, and its depth."""
        gray = self.photo(k, cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, None, fx=1 / PHOTO_SHRINK, fy=1 / PHOTO_SHRINK,
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = cv2.GaussianBlur(gray, (0, 0), 12)
        spread = np.sqrt(cv2.GaussianBlur((gray - mean) ** 2, (0, 0), 12)) + 4
        depth = self.still_depth(k)[::PHOTO_SHRINK, ::PHOTO_SHRINK].copy()
        depth[depth > PHOTO_MAX_DEPTH_M] = 0
        return np.clip((gray - mean) / spread * 45 + 128, 0, 255).astype(np.uint8), depth

    def points(self, k):
        """Every fifth measured point, away from object edges."""
        depth = self.still_depth(k)
        edges = recording.object_edges(depth, side_px=5)
        depth[edges | (depth > SUBMAP_MAX_DEPTH_M) | (depth < 0.3)] = 0
        depth, rays = depth[2::5, 2::5], self.rays[2::5, 2::5]
        return rays[depth > 0] * depth[depth > 0][:, None]


def pick_photo_pairs(times, poses):
    """Pairs of keyframes with a similar view: some for the solve, some to check it."""
    rng = np.random.default_rng(0)
    pairs = []
    for low, high, step, count in ((MIN_REVISIT_GAP_S, np.inf, 2, MAX_REVISIT_PAIRS),
                                   (*NEIGHBOR_GAP_S, 3, MAX_NEIGHBOR_PAIRS)):
        index = np.arange(0, len(times), step)
        position, view = poses[index, :3, 3], poses[index, :3, 2]
        found = []
        for n, k in enumerate(index):
            gap = times[index] - times[k]
            near = (gap > low) & (gap < high)
            near &= np.linalg.norm(position - position[n], axis=1) < MAX_CAMERA_DISTANCE_M
            near &= view @ view[n] > np.cos(np.radians(MAX_VIEW_ANGLE_DEG))
            found += [(int(k), int(other)) for other in index[near]]
        pairs += [found[n] for n in rng.permutation(len(found))[:count]]
    check = rng.random(len(pairs)) < CHECK_SHARE
    return ([pair for pair, held_out in zip(pairs, check) if not held_out],
            [pair for pair, held_out in zip(pairs, check) if held_out])


def local_agreement(first, second):
    """Correlation of the 15 px patch around every pixel."""
    first, second = first.astype(np.float32) - 128, second.astype(np.float32) - 128

    def mean(image):
        return cv2.blur(image, (15, 15))

    both = mean(first * second) - mean(first) * mean(second)
    spreads = [mean(image ** 2) - mean(image) ** 2 + 9 for image in (first, second)]
    return both / np.sqrt(spreads[0] * spreads[1])


def compare_photos(frames, poses, i, j):
    """Points of photo j, the pixels of photo i that show them, and how far (m) each is
    from where the path puts it. None if too little of the picture matches."""
    (gray_i, depth_i), (gray_j, depth_j) = map(frames.gray_and_depth, (i, j))
    K = frames.camera.K
    height, width = gray_j.shape
    points = frames.rays[::PHOTO_SHRINK, ::PHOTO_SHRINK] * depth_j[..., None]
    j_to_i = (np.linalg.inv(poses[i]) @ poses[j]).astype(np.float32)
    moved = points @ j_to_i[:3, :3].T + j_to_i[:3, 3]
    z = moved[..., 2]
    u, v = ((moved[..., n] / np.maximum(z, 0.1) * K[n, n] + K[n, 2]) / PHOTO_SHRINK
            for n in (0, 1))
    u, v = u.astype(np.float32), v.astype(np.float32)
    seen = (depth_j > 0.3) & (z > 0.2) & (u > 2) & (v > 2) & (u < width - 3) & (v < height - 3)
    behind = cv2.remap(depth_i, u, v, cv2.INTER_NEAREST)
    seen &= (behind > 0) & (abs(behind - z) < 0.12 * z)
    if seen.sum() < 5 * MIN_PIXELS:
        return None
    redrawn = cv2.remap(gray_i, u, v, cv2.INTER_LINEAR)
    redrawn[~seen] = gray_j[~seen]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    there, back = flow.calc(gray_j, redrawn, None), flow.calc(redrawn, gray_j, None)
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x, y = x + there[..., 0], y + there[..., 1]
    good = seen & (np.linalg.norm(there + cv2.remap(back, x, y, cv2.INTER_LINEAR), axis=2) < 0.7)
    good &= local_agreement(cv2.remap(redrawn, x, y, cv2.INTER_LINEAR), gray_j) > 0.8
    edges = sum(abs(cv2.Sobel(gray_j, cv2.CV_32F, *order)) for order in ((1, 0), (0, 1)))
    good &= (edges > 60) & (cv2.erode(seen.astype(np.uint8), np.ones((9, 9))) > 0)
    if good.sum() < MIN_PIXELS:
        return None
    pixels = np.dstack([cv2.remap(u, x, y, cv2.INTER_LINEAR),
                        cv2.remap(v, x, y, cv2.INTER_LINEAR)])[good] * PHOTO_SHRINK
    shift = np.linalg.norm(there[good], axis=1) * PHOTO_SHRINK * depth_j[good] / K[0, 0]
    return points[good].astype(float), pixels.astype(float), shift


def match_photos(frames, poses, pair):
    """Pose of photo j in photo i's frame, and how precisely each direction is known."""
    i, j = pair
    compared = compare_photos(frames, poses, i, j)
    if compared is None:
        return None
    points, pixels, _ = compared
    readings = len(points) / PIXELS_PER_READING
    chosen = np.random.default_rng(0).permutation(len(points))[:3000]
    points, pixels = points[chosen], pixels[chosen]
    K = frames.camera.K
    start = np.linalg.inv(poses[i]) @ poses[j]
    pose = start.copy()
    crosses = cross_matrices(points)
    for _ in range(10):
        x, y, z = (points @ pose[:3, :3].T + pose[:3, 3]).T
        error = np.column_stack([x / z * K[0, 0] + K[0, 2], y / z * K[1, 1] + K[1, 2]]) - pixels
        size = np.linalg.norm(error, axis=1)
        weight = 1 / (1 + (size / max(0.8, 1.5 * np.median(size))) ** 2) ** 2
        zero = np.zeros_like(z)
        slope = np.stack([K[0, 0] / z, zero, -K[0, 0] * x / z ** 2,
                          zero, K[1, 1] / z, -K[1, 1] * y / z ** 2], 1).reshape(-1, 2, 3)
        slope = slope @ pose[:3, :3]
        slope = np.concatenate([-slope @ crosses, slope], 2)
        normal = np.einsum("nai,n,naj->ij", slope, weight, slope)
        step = np.linalg.solve(normal + np.eye(6) * 1e-7 * np.trace(normal),
                               -np.einsum("nai,n,na->i", slope, weight, error))
        pose = pose @ recording.create_pose(step[:3], step[3:])
    if not is_plausible_correction(start, pose) or np.median(size) > 2:
        return None
    known = normal / len(points) * readings / max(1.0, np.median(size)) ** 2
    spread = np.linalg.inv(known + np.eye(6) * 1e-3) + np.diag(PHOTO_SIGMA_FLOOR ** 2)
    return i, j, pose, np.linalg.inv(spread) / PHOTO_REPEATS


class Submaps:
    """Points and normals of every 3 s of depth, in the frame of their middle keyframe."""

    def __init__(self, points, poses, pool):
        self.poses = poses
        groups = [np.arange(start, min(start + SUBMAP_KEYFRAMES, len(poses)))
                  for start in range(0, len(poses), SUBMAP_KEYFRAMES)]
        self.middle = [int(group[len(group) // 2]) for group in groups]
        self.surfaces = list(pool.map(lambda group: self.build(points, group), groups))

    def build(self, points, group):
        to_middle = np.linalg.inv(self.poses[group[len(group) // 2]]) @ self.poses[group]
        merged = np.concatenate([points[k] @ pose[:3, :3].T + pose[:3, 3]
                                 for k, pose in zip(group, to_middle)])
        if len(merged) < 2000:
            return None
        cells = np.floor(merged / SUBMAP_VOXEL_M).astype(np.int64) + 2 ** 20
        _, which, count = np.unique(cells @ [2 ** 42, 2 ** 21, 1], return_inverse=True,
                                    return_counts=True)
        merged = np.column_stack([np.bincount(which, axis) for axis in merged.T]) / count[:, None]
        merged = merged[count >= MIN_VOXEL_POINTS]
        if len(merged) < 500:
            return None
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(3.5 * SUBMAP_VOXEL_M, 30))
        normals = np.asarray(cloud.normals).copy()
        toward_camera = to_middle[:, :3, 3].mean(0) - merged
        normals[(toward_camera * normals).sum(1) < 0] *= -1
        return merged, normals

    def find_overlapping_pairs(self):
        """Submaps that share enough surface, facing the same way."""
        cells = []
        for middle, surface in zip(self.middle, self.surfaces):
            if surface is None:
                cells.append(set())
                continue
            pose = self.poses[middle]
            normals = surface[1] @ pose[:3, :3].T
            axis = abs(normals).argmax(1)
            side = normals[np.arange(len(normals)), axis] > 0
            cell = np.floor((surface[0] @ pose[:3, :3].T + pose[:3, 3]) / 0.2).astype(int)
            cells.append(set(map(tuple, np.column_stack([cell, 2 * axis + side]))))
        pairs = []
        for i, first in enumerate(cells):
            for j in range(i + 1, len(cells)):
                shared, smaller = len(first & cells[j]), min(len(first), len(cells[j]))
                if shared > max(60, MIN_OVERLAP * smaller):
                    pairs.append((i, j))
        return pairs

    def match(self, pair):
        """Pose of submap j in submap i's frame, and how precisely each direction is known."""
        i, j = (self.middle[n] for n in pair)
        (target, target_normals), (points, normals) = (self.surfaces[n] for n in pair)
        chosen = np.random.default_rng(0).permutation(len(points))[:15000]
        points, normals = points[chosen], normals[chosen]
        tree = cKDTree(target)
        start = np.linalg.inv(self.poses[i]) @ self.poses[j]
        pose = start.copy()
        for n in range(25):
            moved = points @ pose[:3, :3].T + pose[:3, 3]
            distance, nearest = tree.query(moved, distance_upper_bound=max(0.03, 0.15 * 0.85 ** n))
            found = np.isfinite(distance)
            facing = (normals[found] @ pose[:3, :3].T * target_normals[nearest[found]]).sum(1)
            found[found] = facing > 0.8
            if found.sum() < 400:
                return None
            normal = target_normals[nearest[found]]
            error = ((moved[found] - target[nearest[found]]) * normal).sum(1)
            weight = 1 / (1 + (error / max(0.008, 1.5 * np.median(abs(error)))) ** 2) ** 2
            weight /= weight.sum()
            # Turns are about the middle of the points and scaled by their spread, so that
            # turns and shifts can be compared.
            center = weight @ points[found]
            arm = points[found] - center
            reach = np.sqrt(weight @ (arm ** 2).sum(1))
            normal = normal @ pose[:3, :3]
            slope = np.concatenate([np.cross(arm, normal) / reach, normal], 1)
            share, direction = np.linalg.eigh((slope * weight[:, None]).T @ slope)
            measured = share > MIN_FACING
            step = -(direction[:, measured] / share[measured]) @ (
                direction[:, measured].T @ (slope.T @ (weight * error)))
            turn = cv2.Rodrigues(step[:3] / reach)[0]
            shift = center + step[3:] - turn @ center
            pose = pose @ recording.create_pose(step[:3] / reach, shift)
        if not is_plausible_correction(start, pose) or found.mean() < 0.12 or measured.sum() < 3:
            return None
        noise = max(0.006, 1.48 * np.median(abs(error)))
        readings = found.sum() / POINTS_PER_READING * share
        variance = noise ** 2 / readings + SURFACE_SIGMA_FLOOR_M ** 2
        known = direction @ np.diag(np.where(measured, 1 / variance, 0)) @ direction.T
        to_center = np.eye(6)
        to_center[:3, :3] *= reach
        to_center[3:, :3] = -cross_matrices(center[None])[0]
        return i, j, pose, to_center.T @ known @ to_center + np.eye(6) * 1e-2


def solve_path(motion, start, matches, up):
    """The path closest to all matches, the motion between keyframes, and gravity."""
    noise = gtsam.noiseModel
    constraints = [
        (i, j, pose, noise.Robust.Create(noise.mEstimator.Cauchy.Create(2.0),
                                         noise.Gaussian.Information((known + known.T) / 2)))
        for i, j, pose, known in matches]
    return loop.solve_pose_graph(motion, start, constraints, up,
                                 loop.STEP_SIGMAS * STEP_SIGMA_SHARE)


def measure_picture_shifts(frames, poses, pairs, pool):
    """Median shift in meters of each pair's picture, NaN where too little of it matches."""
    def shift(pair):
        compared = compare_photos(frames, poses, *pair)
        return np.nan if compared is None else np.median(compared[2])

    return np.array(list(pool.map(shift, pairs)))


def refine(frames, start, up, pairs, pool):
    """Yields the path after each round."""
    points = list(pool.map(frames.points, range(len(start))))
    poses = start
    for _ in range(ROUNDS):
        photos = pool.map(lambda pair: match_photos(frames, poses, pair), pairs)
        photos = [match for match in photos if match]
        submaps = Submaps(points, poses, pool)
        surfaces = pool.map(submaps.match, submaps.find_overlapping_pairs())
        surfaces = [match for match in surfaces if match]
        if not photos and not surfaces:
            raise SystemExit("No place was seen twice; trajectory_aligned.txt not written")
        refined = solve_path(start, poses, photos + surfaces, up)
        moved = np.linalg.norm(refined[:, :3, 3] - poses[:, :3, 3], axis=1).max()
        print(f"{len(photos)} photo pairs and {len(surfaces)} submap pairs matched, "
              f"path moved by up to {moved * 100:.1f} cm", flush=True)
        poses = refined
        yield poses


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--filter-moving", action="store_true",
                        help="leave out moving objects found by objects.py")
    args = parser.parse_args()
    folder = args.sequence
    closed = folder / "trajectory_loop.txt"
    path = closed if closed.exists() else folder / "trajectory.txt"
    print(f"starting from {path.name}")
    times, start = recording.read_trajectory(path)
    up = recording.up_direction(folder, times[0])
    frames = AlignRecording(folder, times, args.filter_moving)
    cv2.setNumThreads(1)  # the pairs already run in parallel
    pairs, check = pick_photo_pairs(times, start)
    with ThreadPoolExecutor(THREADS) as pool:
        for poses in refine(frames, start, up, pairs, pool):
            pass
        before, after = (measure_picture_shifts(frames, path, check, pool)
                         for path in (start, poses))
    both = np.isfinite(before) & np.isfinite(after)
    if both.any():
        before, after = before[both] * 1000, after[both] * 1000
        print(f"picture shift in {both.sum()} pairs left out of the solve: "
              f"median {np.median(before):.1f} mm before, {np.median(after):.1f} mm after; "
              f"worst tenth over {np.percentile(before, 90):.1f}, "
              f"{np.percentile(after, 90):.1f} mm")
        if np.median(after) > np.median(before):
            raise SystemExit("That is no better; trajectory_aligned.txt not written")
    recording.write_trajectory(folder / "trajectory_aligned.txt", times, poses)


if __name__ == "__main__":
    main()
