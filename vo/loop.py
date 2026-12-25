"""Correct drift by recognizing places seen more than once (loop closure).

Keyframes that VIO puts near each other, but were seen at different times, are
matched directly. Matches that pass the checks become constraints in a pose
graph with the VIO motion. Reads trajectory.txt, writes trajectory_loop.txt.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import gtsam
import numpy as np
from gtsam.symbol_shorthand import X

import evaluate
import vo

STRIDE = 4  # search every 4th keyframe
MIN_GAP = 15.0  # seconds between two visits
MAX_DISTANCE = 2.5  # meters between cameras, including drift
MAX_VIEW_ANGLE = 60  # degrees between viewing directions
PAIRS_PER_FRAME = 25
MIN_INLIERS = 25
MAX_CORRECTION = 2.0  # meters; larger disagreement with VIO is a false match
MAX_TILT = 4.0  # degrees; VIO observes gravity, so real drift is mostly yaw
AGREE_SECONDS = 3.0
AGREE_METERS = 0.15
AGREE_DEGREES = 3.0

# Drift expected per keyframe step, and noise of one direct match.
STEP_SIGMAS = np.array([5e-4, 5e-4, 5e-4, 5e-3, 5e-3, 5e-3])
LOOP_SIGMAS = np.array([0.02, 0.02, 0.02, 0.03, 0.03, 0.03])
TILT_SIGMA = np.radians(0.5)

worker = {}


def start_worker(folder):
    cv2.setNumThreads(1)
    worker["folder"] = folder
    worker["camera"] = vo.Camera(folder / "camera.json")
    worker["orb"], worker["matcher"] = vo.make_tracker()


def load(files):
    return vo.load_frame(worker["folder"], worker["camera"], worker["orb"], *files)


def match(job):
    i, j, first, second = job
    T, inliers = vo.relative_pose(worker["camera"], worker["matcher"], first, second)
    return (i, j, inliers, T) if T is not None and inliers >= MIN_INLIERS else None


def candidates(t, T):
    """Pairs of keyframes that may show the same place at different times."""
    rng = np.random.default_rng(0)
    index = np.arange(0, len(t), STRIDE)
    position, view = T[index, :3, 3], T[index, :3, 2]
    pairs = []
    for a, i in enumerate(index):
        near = t[index] - t[i] > MIN_GAP
        near &= np.linalg.norm(position - position[a], axis=1) < MAX_DISTANCE
        near &= view @ view[a] > np.cos(np.radians(MAX_VIEW_ANGLE))
        chosen = index[near]
        if len(chosen) > PAIRS_PER_FRAME:
            chosen = rng.choice(chosen, PAIRS_PER_FRAME, replace=False)
        pairs += [(i, j) for j in chosen]
    return pairs


def rotation_vector(R):
    return cv2.Rodrigues(R)[0].ravel()


def disagreement(T, loop):
    """Meters and degrees between a match and the trajectory."""
    i, j, _, T_ji = loop
    error = T_ji @ np.linalg.inv(T[i]) @ T[j]
    return np.linalg.norm(error[:3, 3]), np.degrees(vo.rotation_angle(error[:3, :3]))


def verified(loops, t, T, up):
    """Drop matches that contradict gravity or that no other match supports."""
    kept = []
    for loop in loops:
        i, j, _, T_ji = loop
        # Where the match says camera j is, against where VIO says it is.
        measured = T[i] @ np.linalg.inv(T_ji)
        turn = rotation_vector(measured[:3, :3] @ T[j][:3, :3].T)
        tilt = np.degrees(np.linalg.norm(turn - up * (turn @ up)))
        shift = measured[:3, 3] - T[j][:3, 3]
        if np.linalg.norm(shift) < MAX_CORRECTION and tilt < MAX_TILT:
            kept.append((loop, shift, turn))
    if not kept:
        return []
    ti = np.array([t[k[0][0]] for k in kept])
    tj = np.array([t[k[0][1]] for k in kept])
    shifts = np.array([k[1] for k in kept])
    turns = np.array([k[2] for k in kept])
    result = []
    for n, (loop, shift, turn) in enumerate(kept):
        friends = (abs(ti - ti[n]) < AGREE_SECONDS) & (abs(tj - tj[n]) < AGREE_SECONDS)
        friends &= np.linalg.norm(shifts - shift, axis=1) < AGREE_METERS
        friends &= np.degrees(np.linalg.norm(turns - turn, axis=1)) < AGREE_DEGREES
        if friends.sum() >= 2:  # itself and at least one other
            result.append(loop)
    return result


def optimize(T, loops, up):
    noise = gtsam.noiseModel
    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    poses = [gtsam.Pose3(p) for p in T]
    for k, pose in enumerate(poses):
        values.insert(X(k), pose)
    graph.add(gtsam.PriorFactorPose3(X(0), poses[0], noise.Isotropic.Sigma(6, 1e-6)))
    step = noise.Diagonal.Sigmas(STEP_SIGMAS)
    for k in range(len(poses) - 1):
        graph.add(gtsam.BetweenFactorPose3(X(k), X(k + 1), poses[k].between(poses[k + 1]), step))
    tilt = noise.Isotropic.Sigma(2, TILT_SIGMA)
    for k, pose in enumerate(poses):
        local_up = pose.rotation().matrix().T @ up
        graph.add(gtsam.AttitudeFactorPose3(
            X(k), gtsam.Unit3(up), tilt, gtsam.Unit3(local_up)))
    robust = noise.Robust.Create(
        noise.mEstimator.Cauchy.Create(1.0), noise.Diagonal.Sigmas(LOOP_SIGMAS))
    for i, j, _, T_ji in loops:
        graph.add(gtsam.BetweenFactorPose3(
            X(i), X(j), gtsam.Pose3(np.linalg.inv(T_ji)), robust))
    result = gtsam.LevenbergMarquardtOptimizer(graph, values).optimize()
    return np.array([result.atPose3(X(k)).matrix() for k in range(len(poses))])


def revisits(loops, t):
    """Group matches that belong to the same pair of visits."""
    groups = []
    for loop in loops:
        ti, tj = t[loop[0]], t[loop[1]]
        near = [g for g in groups if any(
            abs(ti - t[m[0]]) < 4 and abs(tj - t[m[1]]) < 4 for m in g)]
        groups = [g for g in groups if not any(g is n for n in near)] + [sum(near, []) + [loop]]
    return groups


def cross_check(T, loops, t, up):
    """Leave out each long-gap revisit in turn and see if the others predict it."""
    gap = [t[loop[1]] - t[loop[0]] for loop in loops]
    distant = [loop for loop, g in zip(loops, gap) if g > max(gap) / 2]
    groups = sorted(revisits(distant, t), key=len, reverse=True)[:5]
    print("error at each distant revisit, when it is left out of the solve:")
    for group in groups:
        used = [loop for loop in loops if not any(loop is m for m in group)]
        if not used:
            print("  only one revisit, so it cannot be cross-checked")
            return
        trial = optimize(T, used, up)
        before, after = (np.median([disagreement(p, m)[0] for m in group]) for p in (T, trial))
        start, end = (np.median([t[m[k]] for m in group]) - t[0] for k in (0, 1))
        print(f"  {start:.0f} s and {end:.0f} s ({len(group)} matches): "
              f"{before:.2f} m before, {after:.2f} m after")


def main():
    parser = argparse.ArgumentParser(description="Correct drift with loop closures")
    parser.add_argument("sequence", type=Path)
    folder = parser.parse_args().sequence

    t, T = evaluate.pose_matrices(folder / "trajectory.txt")
    files = {round(s, 6): (rgb, depth) for s, rgb, depth in vo.read_sequence(folder)}
    accel = np.loadtxt(folder / "accel.csv", delimiter=",", skiprows=1)
    still = (accel[:, 0] >= t[0]) & (accel[:, 0] < t[0] + 2)
    R_ic = np.array(json.loads((folder / "camera.json").read_text())["color_to_imu"]["rotation"])
    up = R_ic.T @ accel[still, 1:].mean(0)
    up /= np.linalg.norm(up)

    pairs = candidates(t, T)
    needed = sorted({k for pair in pairs for k in pair})
    with Pool(8, start_worker, (folder,)) as pool:
        loaded = pool.map(load, [files[round(t[k], 6)] for k in needed], chunksize=8)
        frames = dict(zip(needed, loaded))
        jobs = ((i, j, frames[i], frames[j]) for i, j in pairs)
        found = [m for m in pool.imap(match, jobs, chunksize=32) if m]
    loops = verified(found, t, T, up)
    print(f"{len(pairs)} pairs compared, {len(found)} matched, {len(loops)} verified")
    if not loops:
        raise SystemExit("No revisited places found; trajectory_loop.txt not written")

    cross_check(T, loops, t, up)
    corrected = optimize(T, loops, up)
    evaluate.write_trajectory(folder / "trajectory_loop.txt", t, corrected)
    moved = np.linalg.norm(corrected[:, :3, 3] - T[:, :3, 3], axis=1)
    print(f"largest correction {moved.max():.2f} m, at {t[moved.argmax()] - t[0]:.0f} s")


if __name__ == "__main__":
    main()
