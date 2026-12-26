"""Correct drift by recognizing places seen more than once (loop closure).

1. Pick pairs of keyframes that VIO puts near each other, but were seen at different times.
2. Match each pair directly by its corners (ORB features).
3. Drop matches that contradict gravity, or that no other match supports.
4. Solve for the path that fits the remaining matches and the VIO motion (a pose graph).

Reads trajectory.txt, writes trajectory_loop.txt.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import gtsam
import numpy as np
from gtsam.symbol_shorthand import X

import recording

# Pairs of keyframes
KEYFRAME_STEP = 4  # search every 4th keyframe
MIN_GAP_S = 15.0  # between two visits
MAX_CAMERA_DISTANCE_M = 2.5  # including drift
MAX_VIEW_ANGLE_DEG = 60
MAX_PAIRS_PER_KEYFRAME = 25

# Corners
GRID_COLUMNS, GRID_ROWS = 8, 5
MAX_CORNERS_PER_CELL = 40
MIN_CORNER_MATCHES = 20
MAX_REPROJECTION_ERROR_PX = 2.0

# Matches to keep
MIN_INLIERS = 25
MAX_CORRECTION_M = 2.0  # larger disagreement with VIO is a false match
MAX_TILT_DEG = 4.0  # VIO observes gravity, so real drift is mostly yaw
SUPPORT_TIME_S, SUPPORT_SHIFT_M, SUPPORT_TURN_DEG = 3.0, 0.15, 3.0  # between two matches

# Drift expected per keyframe step, and noise of one match, in radians and meters
STEP_SIGMAS = np.array([5e-4, 5e-4, 5e-4, 5e-3, 5e-3, 5e-3])
MATCH_SIGMAS = np.array([0.02, 0.02, 0.02, 0.03, 0.03, 0.03])
TILT_SIGMA = np.radians(0.5)


class CornerFrame:
    """Corners of one image: their descriptors, undistorted pixels, and 3D points."""

    def __init__(self, camera, orb, gray, depth):
        keypoints = keep_strongest_per_cell(orb.detect(gray, None), gray.shape)
        keypoints, self.descriptors = orb.compute(gray, keypoints)
        raw = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64).reshape(-1, 2)
        self.pixels = camera.undistort(raw)
        column, row = np.round(raw).astype(int).T
        z = depth[row, column] * camera.depth_scale
        self.has_depth = (z > recording.MIN_DEPTH_M) & (z < recording.MAX_DEPTH_M)
        self.points = np.column_stack([
            (self.pixels[:, 0] - camera.K[0, 2]) / camera.K[0, 0] * z,
            (self.pixels[:, 1] - camera.K[1, 2]) / camera.K[1, 1] * z,
            z,
        ])


def keep_strongest_per_cell(keypoints, shape):
    """Keeps the strongest corners per grid cell, so one object cannot dominate."""
    keypoints_by_cell = {}
    for keypoint in sorted(keypoints, key=lambda keypoint: -keypoint.response):
        cell = (int(keypoint.pt[0] * GRID_COLUMNS / shape[1]),
                int(keypoint.pt[1] * GRID_ROWS / shape[0]))
        kept = keypoints_by_cell.setdefault(cell, [])
        if len(kept) < MAX_CORNERS_PER_CELL:
            kept.append(keypoint)
    return [keypoint for kept in keypoints_by_cell.values() for keypoint in kept]


class CornerMatcher:
    """Loads images and finds the camera's motion between two of them."""

    def __init__(self, folder):
        self.folder = folder
        self.camera = recording.Camera(folder / "camera.json")
        self.orb = cv2.ORB_create(4000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def load(self, image_paths):
        color_path, depth_path = image_paths
        gray = cv2.imread(str(self.folder / color_path), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(self.folder / depth_path), cv2.IMREAD_UNCHANGED)
        if gray is None or depth is None:
            raise OSError(f"Could not read {color_path} or {depth_path}")
        return CornerFrame(self.camera, self.orb, gray, depth)

    def match(self, first, second):
        """Transform from the first camera's frame to the second's, or None if too few corners
        match, and how many corners agree on it."""
        if first.descriptors is None or second.descriptors is None:
            return None, 0
        matches = [pair[0] for pair in
                   self.matcher.knnMatch(first.descriptors, second.descriptors, k=2)
                   if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance]
        matches = [match for match in matches if first.has_depth[match.queryIdx]]
        if len(matches) < MIN_CORNER_MATCHES:
            return None, len(matches)
        points = first.points[[match.queryIdx for match in matches]]
        pixels = second.pixels[[match.trainIdx for match in matches]]
        ok, turn, shift, inliers = cv2.solvePnPRansac(
            points, pixels, self.camera.K, None, iterationsCount=300,
            reprojectionError=MAX_REPROJECTION_ERROR_PX, confidence=0.999,
            flags=cv2.SOLVEPNP_AP3P)
        inlier_count = 0 if inliers is None else len(inliers)
        if not ok or inlier_count < MIN_CORNER_MATCHES:
            return None, inlier_count
        inliers = inliers.ravel()
        turn, shift = cv2.solvePnPRefineLM(
            points[inliers], pixels[inliers], self.camera.K, None, turn, shift)
        return recording.create_pose(turn, shift.ravel()), inlier_count


worker = {}


def start_worker(folder):
    cv2.setNumThreads(1)
    worker["matcher"] = CornerMatcher(folder)


def load_in_worker(image_paths):
    return worker["matcher"].load(image_paths)


def match_in_worker(job):
    i, j, first, second = job
    i_to_j, inlier_count = worker["matcher"].match(first, second)
    return (i, j, i_to_j) if i_to_j is not None and inlier_count >= MIN_INLIERS else None


def find_candidate_pairs(times, poses):
    """Pairs of keyframes that may show the same place at different times."""
    random = np.random.default_rng(0)
    keyframes = np.arange(0, len(times), KEYFRAME_STEP)
    positions, views = poses[keyframes, :3, 3], poses[keyframes, :3, 2]
    pairs = []
    for i, position, view in zip(keyframes, positions, views):
        near = times[keyframes] - times[i] > MIN_GAP_S
        near &= np.linalg.norm(positions - position, axis=1) < MAX_CAMERA_DISTANCE_M
        near &= views @ view > np.cos(np.radians(MAX_VIEW_ANGLE_DEG))
        chosen = keyframes[near]
        if len(chosen) > MAX_PAIRS_PER_KEYFRAME:
            chosen = random.choice(chosen, MAX_PAIRS_PER_KEYFRAME, replace=False)
        pairs += [(i, j) for j in chosen]
    return pairs


def match_to_path_distance_m(poses, match):
    """How far a match puts camera j from where the path puts it."""
    i, j, i_to_j = match
    return np.linalg.norm((i_to_j @ np.linalg.inv(poses[i]) @ poses[j])[:3, 3])


def keep_supported_matches(matches, times, poses, up):
    """Drops matches that contradict gravity or that no other match supports."""
    plausible = []
    for match in matches:
        i, j, i_to_j = match
        # Where the match says camera j is, against where VIO says it is.
        measured = poses[i] @ np.linalg.inv(i_to_j)
        turn = recording.rotation_vector(measured[:3, :3] @ poses[j][:3, :3].T)
        tilt_deg = np.degrees(np.linalg.norm(turn - up * (turn @ up)))
        shift = measured[:3, 3] - poses[j][:3, 3]
        if np.linalg.norm(shift) < MAX_CORRECTION_M and tilt_deg < MAX_TILT_DEG:
            plausible.append((match, shift, turn))
    if not plausible:
        return []
    matches, shifts, turns = zip(*plausible)
    shifts, turns = np.array(shifts), np.array(turns)
    first_times, second_times = (np.array([times[match[n]] for match in matches])
                                 for n in (0, 1))
    supported = []
    for n, match in enumerate(matches):
        agrees = abs(first_times - first_times[n]) < SUPPORT_TIME_S
        agrees &= abs(second_times - second_times[n]) < SUPPORT_TIME_S
        agrees &= np.linalg.norm(shifts - shifts[n], axis=1) < SUPPORT_SHIFT_M
        agrees &= np.degrees(np.linalg.norm(turns - turns[n], axis=1)) < SUPPORT_TURN_DEG
        if agrees.sum() >= 2:  # itself and at least one other
            supported.append(match)
    return supported


def solve_pose_graph(motion, start, constraints, up, step_sigmas=STEP_SIGMAS):
    """Solves for the path that fits the constraints, the motion between the keyframes of an
    earlier path, and gravity.

    start is the path to begin the search from. Each constraint is (i, j, pose of keyframe j
    in keyframe i's frame, GTSAM noise model)."""
    noise = gtsam.noiseModel
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    motion = [gtsam.Pose3(pose) for pose in motion]
    for k, pose in enumerate(start):
        values.insert(X(k), gtsam.Pose3(pose))
    graph.add(gtsam.PriorFactorPose3(X(0), motion[0], noise.Isotropic.Sigma(6, 1e-6)))
    step_noise = noise.Diagonal.Sigmas(step_sigmas)
    for k, (pose, next_pose) in enumerate(zip(motion[:-1], motion[1:])):
        graph.add(gtsam.BetweenFactorPose3(X(k), X(k + 1), pose.between(next_pose), step_noise))
    tilt_noise = noise.Isotropic.Sigma(2, TILT_SIGMA)
    for k, pose in enumerate(motion):
        local_up = pose.rotation().matrix().T @ up
        graph.add(gtsam.AttitudeFactorPose3(
            X(k), gtsam.Unit3(up), tilt_noise, gtsam.Unit3(local_up)))
    for i, j, j_to_i, constraint_noise in constraints:
        graph.add(gtsam.BetweenFactorPose3(X(i), X(j), gtsam.Pose3(j_to_i), constraint_noise))
    solved = gtsam.LevenbergMarquardtOptimizer(graph, values).optimize()
    return np.array([solved.atPose3(X(k)).matrix() for k in range(len(motion))])


def correct_drift(poses, matches, up):
    noise = gtsam.noiseModel
    match_noise = noise.Robust.Create(
        noise.mEstimator.Cauchy.Create(1.0), noise.Diagonal.Sigmas(MATCH_SIGMAS))
    return solve_pose_graph(poses, poses, [(i, j, np.linalg.inv(i_to_j), match_noise)
                                           for i, j, i_to_j in matches], up)


def group_by_revisit(matches, times):
    """Lists of matches that belong to the same pair of visits."""
    revisits = []
    for match in matches:
        near = [revisit for revisit in revisits if any(
            abs(times[match[0]] - times[other[0]]) < 4
            and abs(times[match[1]] - times[other[1]]) < 4 for other in revisit)]
        apart = [revisit for revisit in revisits if not any(revisit is other for other in near)]
        revisits = apart + [sum(near, []) + [match]]
    return revisits


def print_cross_check(poses, matches, times, up):
    """Leaves out each long-gap revisit in turn, and prints how well the others predict it."""
    gaps_s = [times[j] - times[i] for i, j, _ in matches]
    distant = [match for match, gap_s in zip(matches, gaps_s) if gap_s > max(gaps_s) / 2]
    revisits = sorted(group_by_revisit(distant, times), key=len, reverse=True)[:5]
    print("error at each distant revisit, when it is left out of the solve:")
    for revisit in revisits:
        others = [match for match in matches if not any(match is left_out for left_out in revisit)]
        if not others:
            print("  only one revisit, so it cannot be cross-checked")
            return
        before, after = (
            np.median([match_to_path_distance_m(path, match) for match in revisit])
            for path in (poses, correct_drift(poses, others, up)))
        first, second = (np.median([times[match[n]] for match in revisit]) - times[0]
                         for n in (0, 1))
        print(f"  {first:.0f} s and {second:.0f} s ({len(revisit)} matches): "
              f"{before:.2f} m before, {after:.2f} m after")


def main():
    parser = argparse.ArgumentParser(description="Correct drift with loop closures")
    parser.add_argument("sequence", type=Path)
    folder = parser.parse_args().sequence

    times, poses = recording.read_trajectory(folder / "trajectory.txt")
    image_paths = recording.Recording(folder, times).image_paths
    up = recording.up_direction(folder, times[0])

    pairs = find_candidate_pairs(times, poses)
    needed = sorted({k for pair in pairs for k in pair})
    with Pool(8, start_worker, (folder,)) as pool:
        frames = pool.map(load_in_worker, [image_paths[k] for k in needed], chunksize=8)
        frame_by_keyframe = dict(zip(needed, frames))
        jobs = ((i, j, frame_by_keyframe[i], frame_by_keyframe[j]) for i, j in pairs)
        found = [match for match in pool.imap(match_in_worker, jobs, chunksize=32) if match]
    matches = keep_supported_matches(found, times, poses, up)
    print(f"{len(pairs)} pairs compared, {len(found)} matched, {len(matches)} verified")
    if not matches:
        raise SystemExit("No revisited places found; trajectory_loop.txt not written")

    print_cross_check(poses, matches, times, up)
    corrected = correct_drift(poses, matches, up)
    recording.write_trajectory(folder / "trajectory_loop.txt", times, corrected)
    # Any alignment was computed from the old trajectory.
    (folder / "trajectory_aligned.txt").unlink(missing_ok=True)
    moved_m = np.linalg.norm(corrected[:, :3, 3] - poses[:, :3, 3], axis=1)
    print(f"largest correction {moved_m.max():.2f} m, "
          f"at {times[moved_m.argmax()] - times[0]:.0f} s")


if __name__ == "__main__":
    main()
