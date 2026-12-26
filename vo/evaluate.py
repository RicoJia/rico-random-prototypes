"""Check a trajectory against the gyro and against places revisited at the end."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import vo

EDGE_FRACTION = 0.15  # how much of each end of the walk to search for revisits
EDGE_FRAMES = 25  # frames sampled from each end
LOOP_INLIERS = 40  # chance matches rarely reach this


def pose_matrices(path):
    data = np.loadtxt(path, ndmin=2)
    T = np.tile(np.eye(4), (len(data), 1, 1))
    for i, row in enumerate(data):
        q = row[4:8]
        s = np.linalg.norm(q[:3])
        rvec = q[:3] / s * 2 * np.arctan2(s, q[3]) if s > 0 else np.zeros(3)
        T[i, :3, :3] = cv2.Rodrigues(rvec)[0]
        T[i, :3, 3] = row[1:4]
    return data[:, 0], T


def write_trajectory(path, times, poses):
    with open(path, "w") as f:
        for t, T in zip(times, poses):
            pose = [*T[:3, 3], *vo.quaternion(T[:3, :3])]
            f.write(f"{t:.6f} " + " ".join(f"{v:.6f}" for v in pose) + "\n")


def best_trajectory(folder):
    """The most refined trajectory there is: from align.py, else loop.py, else vio.py."""
    paths = [folder / f"trajectory{name}.txt" for name in ("_aligned", "_loop", "")]
    return next((path for path in paths if path.exists()), paths[-1])


def gyro_check(folder, t, T):
    """Compare VO and gyro rotation over the same intervals, and find the clock lag."""
    gyro = np.loadtxt(folder / "gyro.csv", delimiter=",", skiprows=1)
    R = np.array(json.loads((folder / "camera.json").read_text())["color_to_imu"]["rotation"])
    still = (gyro[:, 0] > t[0]) & (gyro[:, 0] < t[0] + 2)  # needs a still start
    rate = (gyro[:, 1:] - gyro[still, 1:].mean(0)) @ R  # into the color frame
    steps = np.diff(gyro[:, 0], prepend=gyro[0, 0])
    total = np.cumsum(rate * steps[:, None], axis=0)

    def gyro_rotation(lag):
        at = np.column_stack([np.interp(t + lag, gyro[:, 0], total[:, i]) for i in range(3)])
        return np.diff(at, axis=0)

    # Small rotations between neighboring frames, so rotation vectors add up.
    visual = np.array([cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])[0].ravel()
                       for a, b in zip(T[:-1], T[1:])])
    lags = np.arange(-0.1, 0.1005, 0.001)
    errors = [np.median(np.linalg.norm(visual - gyro_rotation(lag), axis=1)) for lag in lags]
    best = lags[int(np.argmin(errors))]
    difference = np.degrees(np.linalg.norm(visual - gyro_rotation(best), axis=1))
    print(f"gyro clock lag: {best * 1000:.0f} ms")
    print(f"frame-to-frame rotation vs gyro: median {np.median(difference):.3f} deg, "
          f"p95 {np.percentile(difference, 95):.3f}, max {difference.max():.2f}")
    for i in np.argsort(-difference)[:5]:
        if difference[i] > 1:
            print(f"  disagrees by {difference[i]:.1f} deg at {t[i] - t[0]:.1f} s")


def loop_check(folder, t, T):
    """Match frames from the start and end of the walk that show the same place."""
    length = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()
    print(f"path length {length:.2f} m")
    files = {round(s, 6): (rgb, depth) for s, rgb, depth in vo.read_sequence(folder)}
    camera = vo.Camera(folder / "camera.json")
    orb, matcher = vo.make_tracker()

    def load(indices):
        return [(i, vo.load_frame(folder, camera, orb, *files[round(t[i], 6)])) for i in indices]

    edge = max(1, int(EDGE_FRACTION * len(t)))
    early = load(np.unique(np.linspace(0, edge, EDGE_FRAMES).astype(int)))
    late = load(np.unique(np.linspace(len(t) - 1 - edge, len(t) - 1, EDGE_FRAMES).astype(int)))
    loops = []
    for i, first in early:
        for j, last in late:
            direct, inliers = vo.relative_pose(camera, matcher, first, last)
            if direct is not None and inliers >= LOOP_INLIERS:
                # direct maps first to last; the trajectory gives last to first.
                error = direct @ np.linalg.inv(T[i]) @ T[j]
                loops.append((np.linalg.norm(error[:3, 3]),
                              np.degrees(vo.rotation_angle(error[:3, :3])), inliers, i, j))
    if not loops:
        print("no start and end frames show the same place, so drift is unknown")
        return
    drift, turn = np.median([loop[:2] for loop in loops], axis=0)
    low, high = np.percentile([loop[0] for loop in loops], [10, 90])
    print(f"drift: {drift:.3f} m ({100 * drift / length:.1f}% of path), {turn:.2f} deg; "
          f"median of {len(loops)} matches, 10-90%: {low:.3f}-{high:.3f} m")
    best = max(loops, key=lambda loop: loop[2])
    print(f"best match: {t[best[3]] - t[0]:.1f} s and {t[best[4]] - t[0]:.1f} s, "
          f"{best[2]} inliers, {best[0]:.3f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    folder = parser.parse_args().sequence
    path = best_trajectory(folder)
    print(f"evaluating {path.name}")
    times, poses = pose_matrices(path)
    if (folder / "gyro.csv").exists():
        gyro_check(folder, times, poses)
    loop_check(folder, times, poses)
