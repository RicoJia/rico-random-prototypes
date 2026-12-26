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
from gtsam.symbol_shorthand import X
from scipy.spatial import cKDTree

import evaluate
import loop
import objects
import vo

ROUNDS = 3
THREADS = 12

# Photo pairs
SCALE = 2  # photos are matched at half size
REVISIT_SECONDS = 10.0  # pairs further apart than this are revisits
NEIGHBOR_SECONDS = 1.5, 6.0
REVISIT_PAIRS, NEIGHBOR_PAIRS = 2400, 900
CHECK_SHARE = 0.15  # of the pairs, left out of the solve
MAX_DISTANCE = 1.2  # meters between the two cameras
MAX_VIEW_ANGLE = 35  # degrees between viewing directions
PHOTO_MAX_DEPTH = 4.0  # meters
MIN_PIXELS = 600
PIXELS_PER_READING = 150  # neighboring pixels share their errors
PHOTO_FLOOR = np.array([0.0015] * 3 + [0.004] * 3)  # radians, meters
PHOTO_REPEATS = 4  # pairs of nearby photos that share their errors

# Submaps
SUBMAP_KEYFRAMES = 30  # 3 s
SUBMAP_MAX_DEPTH = 3.5  # meters
SUBMAP_VOXEL = 0.02  # meters
MIN_VOXEL_POINTS = 4
MIN_OVERLAP = 0.15
MIN_FACING = 0.04  # share of the surface that must face a direction to measure it
POINTS_PER_READING = 200
SURFACE_FLOOR = 0.005  # meters
DEPTH_BIAS = 0.0011  # meters too far per square meter of distance

MAX_SHIFT, MAX_TURN = 0.25, 3.0  # meters, degrees; a larger correction is a false match
STEP_SHARE = 0.4  # of loop.py's drift per keyframe step


def small_pose(turn, shift):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(turn)[0]
    pose[:3, 3] = shift
    return pose


def cross_matrices(vectors):
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(-1, 3, 3)


def plausible(before, after):
    change = np.linalg.inv(before) @ after
    return (np.linalg.norm(change[:3, 3]) < MAX_SHIFT
            and np.degrees(vo.rotation_angle(change[:3, :3])) < MAX_TURN)


class Recording:
    """Undistorted photos and depth of the keyframes, without moving objects."""

    def __init__(self, folder, times, filter_moving):
        self.folder, self.times = folder, times
        self.camera = vo.Camera(folder / "camera.json")
        self.maps = self.camera.undistortion_maps()
        self.files = {round(t, 6): (rgb, depth) for t, rgb, depth in vo.read_sequence(folder)}
        self.moving = objects.MovingMask(folder) if filter_moving else None
        width, height = self.camera.size
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        K = self.camera.K
        self.rays = np.dstack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1],
                               np.ones_like(x)]).astype(np.float32)
        self.photo = functools.lru_cache(None)(self.load_photo)

    def depth(self, k):
        depth = cv2.imread(str(self.folder / self.files[round(self.times[k], 6)][1]),
                           cv2.IMREAD_UNCHANGED)
        if self.moving:
            depth[self.moving.at(self.times[k], depth.shape)] = 0
        depth = cv2.remap(depth, *self.maps, cv2.INTER_NEAREST).astype(np.float32)
        depth *= self.camera.depth_scale
        return depth - DEPTH_BIAS * depth ** 2

    def load_photo(self, k):
        """Small gray photo with evened-out local contrast, and its depth."""
        gray = cv2.imread(str(self.folder / self.files[round(self.times[k], 6)][0]),
                          cv2.IMREAD_GRAYSCALE)
        gray = cv2.remap(gray, *self.maps, cv2.INTER_LINEAR)
        gray = cv2.resize(gray, None, fx=1 / SCALE, fy=1 / SCALE,
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = cv2.GaussianBlur(gray, (0, 0), 12)
        spread = np.sqrt(cv2.GaussianBlur((gray - mean) ** 2, (0, 0), 12)) + 4
        depth = self.depth(k)[::SCALE, ::SCALE].copy()
        depth[depth > PHOTO_MAX_DEPTH] = 0
        return np.clip((gray - mean) / spread * 45 + 128, 0, 255).astype(np.uint8), depth

    def points(self, k):
        """Every fifth measured point, away from object edges."""
        depth = self.depth(k)
        kernel = np.ones((5, 5), np.uint8)
        jump = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
        depth[(jump > 0.05 * depth) | (depth > SUBMAP_MAX_DEPTH) | (depth < 0.3)] = 0
        depth, rays = depth[2::5, 2::5], self.rays[2::5, 2::5]
        return rays[depth > 0] * depth[depth > 0][:, None]


def photo_pairs(times, poses):
    """Pairs of keyframes with a similar view: some for the solve, some to check it."""
    rng = np.random.default_rng(0)
    pairs = []
    for low, high, step, count in ((REVISIT_SECONDS, np.inf, 2, REVISIT_PAIRS),
                                   (*NEIGHBOR_SECONDS, 3, NEIGHBOR_PAIRS)):
        index = np.arange(0, len(times), step)
        position, view = poses[index, :3, 3], poses[index, :3, 2]
        found = []
        for n, k in enumerate(index):
            gap = times[index] - times[k]
            near = (gap > low) & (gap < high)
            near &= np.linalg.norm(position - position[n], axis=1) < MAX_DISTANCE
            near &= view @ view[n] > np.cos(np.radians(MAX_VIEW_ANGLE))
            found += [(int(k), int(other)) for other in index[near]]
        pairs += [found[n] for n in rng.permutation(len(found))[:count]]
    check = rng.random(len(pairs)) < CHECK_SHARE
    return ([p for p, out in zip(pairs, check) if not out],
            [p for p, out in zip(pairs, check) if out])


def local_agreement(first, second):
    """Correlation of the 15 px patch around every pixel."""
    first, second = first.astype(np.float32) - 128, second.astype(np.float32) - 128

    def mean(image):
        return cv2.blur(image, (15, 15))

    both = mean(first * second) - mean(first) * mean(second)
    spreads = [mean(image ** 2) - mean(image) ** 2 + 9 for image in (first, second)]
    return both / np.sqrt(spreads[0] * spreads[1])


def compare_photos(recording, poses, i, j):
    """Points of photo j, the pixels of photo i that show them, and how far (m) each is
    from where the path puts it. None if too little of the picture matches."""
    (gray_i, depth_i), (gray_j, depth_j) = recording.photo(i), recording.photo(j)
    K = recording.camera.K
    height, width = gray_j.shape
    points = recording.rays[::SCALE, ::SCALE] * depth_j[..., None]
    j_to_i = (np.linalg.inv(poses[i]) @ poses[j]).astype(np.float32)
    moved = points @ j_to_i[:3, :3].T + j_to_i[:3, 3]
    z = moved[..., 2]
    u, v = ((moved[..., n] / np.maximum(z, 0.1) * K[n, n] + K[n, 2]) / SCALE for n in (0, 1))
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
                        cv2.remap(v, x, y, cv2.INTER_LINEAR)])[good] * SCALE
    shift = np.linalg.norm(there[good], axis=1) * SCALE * depth_j[good] / K[0, 0]
    return points[good].astype(float), pixels.astype(float), shift


def match_photos(recording, poses, pair):
    """Pose of photo j in photo i's frame, and how precisely each direction is known."""
    i, j = pair
    compared = compare_photos(recording, poses, i, j)
    if compared is None:
        return None
    points, pixels, _ = compared
    readings = len(points) / PIXELS_PER_READING
    chosen = np.random.default_rng(0).permutation(len(points))[:3000]
    points, pixels = points[chosen], pixels[chosen]
    K = recording.camera.K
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
        pose = pose @ small_pose(step[:3], step[3:])
    if not plausible(start, pose) or np.median(size) > 2:
        return None
    known = normal / len(points) * readings / max(1.0, np.median(size)) ** 2
    spread = np.linalg.inv(known + np.eye(6) * 1e-3) + np.diag(PHOTO_FLOOR ** 2)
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
        cells = np.floor(merged / SUBMAP_VOXEL).astype(np.int64) + 2 ** 20
        _, which, count = np.unique(cells @ [2 ** 42, 2 ** 21, 1], return_inverse=True,
                                    return_counts=True)
        merged = np.column_stack([np.bincount(which, axis) for axis in merged.T]) / count[:, None]
        merged = merged[count >= MIN_VOXEL_POINTS]
        if len(merged) < 500:
            return None
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(merged))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(3.5 * SUBMAP_VOXEL, 30))
        normals = np.asarray(cloud.normals).copy()
        toward_camera = to_middle[:, :3, 3].mean(0) - merged
        normals[(toward_camera * normals).sum(1) < 0] *= -1
        return merged, normals

    def pairs(self):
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
            pose = pose @ small_pose(step[:3] / reach, center + step[3:] - turn @ center)
        if not plausible(start, pose) or found.mean() < 0.12 or measured.sum() < 3:
            return None
        noise = max(0.006, 1.48 * np.median(abs(error)))
        variance = noise ** 2 / (found.sum() / POINTS_PER_READING * share) + SURFACE_FLOOR ** 2
        known = direction @ np.diag(np.where(measured, 1 / variance, 0)) @ direction.T
        to_center = np.eye(6)
        to_center[:3, :3] *= reach
        to_center[3:, :3] = -cross_matrices(center[None])[0]
        return i, j, pose, to_center.T @ known @ to_center + np.eye(6) * 1e-2


def solve(motion, start, matches, up):
    """The path closest to all matches, the motion between keyframes, and gravity."""
    noise = gtsam.noiseModel
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    motion = [gtsam.Pose3(pose) for pose in motion]
    for k, pose in enumerate(start):
        values.insert(X(k), gtsam.Pose3(pose))
    graph.add(gtsam.PriorFactorPose3(X(0), motion[0], noise.Isotropic.Sigma(6, 1e-6)))
    step = noise.Diagonal.Sigmas(loop.STEP_SIGMAS * STEP_SHARE)
    for k in range(len(motion) - 1):
        graph.add(gtsam.BetweenFactorPose3(
            X(k), X(k + 1), motion[k].between(motion[k + 1]), step))
    tilt = noise.Isotropic.Sigma(2, loop.TILT_SIGMA)
    for k, pose in enumerate(motion):
        local_up = pose.rotation().matrix().T @ up
        graph.add(gtsam.AttitudeFactorPose3(X(k), gtsam.Unit3(up), tilt, gtsam.Unit3(local_up)))
    for i, j, pose, known in matches:
        robust = noise.Robust.Create(noise.mEstimator.Cauchy.Create(2.0),
                                     noise.Gaussian.Information((known + known.T) / 2))
        graph.add(gtsam.BetweenFactorPose3(X(i), X(j), gtsam.Pose3(pose), robust))
    result = gtsam.LevenbergMarquardtOptimizer(graph, values).optimize()
    return np.array([result.atPose3(X(k)).matrix() for k in range(len(motion))])


def picture_shift(recording, poses, pairs, pool):
    """Median shift in meters of each pair's picture, NaN where too little of it matches."""
    def shift(pair):
        compared = compare_photos(recording, poses, *pair)
        return np.nan if compared is None else np.median(compared[2])

    return np.array(list(pool.map(shift, pairs)))


def refine(recording, start, up, pairs, pool):
    """Yields the path after each round."""
    points = list(pool.map(recording.points, range(len(start))))
    poses = start
    for _ in range(ROUNDS):
        photos = [m for m in pool.map(lambda p: match_photos(recording, poses, p), pairs) if m]
        submaps = Submaps(points, poses, pool)
        surfaces = [m for m in pool.map(submaps.match, submaps.pairs()) if m]
        if not photos and not surfaces:
            raise SystemExit("No place was seen twice; trajectory_aligned.txt not written")
        refined = solve(start, poses, photos + surfaces, up)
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
    times, start = evaluate.pose_matrices(path)
    up = vo.up_direction(folder, times[0])
    recording = Recording(folder, times, args.filter_moving)
    cv2.setNumThreads(1)  # the pairs already run in parallel
    pairs, check = photo_pairs(times, start)
    with ThreadPoolExecutor(THREADS) as pool:
        for poses in refine(recording, start, up, pairs, pool):
            pass
        before, after = (picture_shift(recording, p, check, pool) for p in (start, poses))
    both = np.isfinite(before) & np.isfinite(after)
    if both.any():
        before, after = before[both] * 1000, after[both] * 1000
        print(f"picture shift in {both.sum()} pairs left out of the solve: "
              f"median {np.median(before):.1f} mm before, {np.median(after):.1f} mm after; "
              f"worst tenth over {np.percentile(before, 90):.1f}, "
              f"{np.percentile(after, 90):.1f} mm")
        if np.median(after) > np.median(before):
            raise SystemExit("That is no better; trajectory_aligned.txt not written")
    evaluate.write_trajectory(folder / "trajectory_aligned.txt", times, poses)


if __name__ == "__main__":
    main()
