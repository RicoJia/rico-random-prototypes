"""Check a trajectory against the gyro and against places revisited at the end."""

import argparse
from pathlib import Path

import numpy as np

import loop
import recording

WALK_END_SHARE = 0.15  # how much of each end of the walk to search for revisits
FRAMES_PER_END = 25  # sampled from each end
MIN_INLIERS = 40  # chance matches rarely reach this


def print_gyro_check(folder, times, poses):
    """Compares the path's rotation with the gyro's over the same intervals, and finds the
    clock lag."""
    gyro = np.loadtxt(folder / "gyro.csv", delimiter=",", skiprows=1)
    color_to_imu = np.array(recording.Camera(folder / "camera.json").color_to_imu["rotation"])
    still = (gyro[:, 0] > times[0]) & (gyro[:, 0] < times[0] + 2)  # needs a still start
    rate = (gyro[:, 1:] - gyro[still, 1:].mean(0)) @ color_to_imu  # into the color frame
    steps_s = np.diff(gyro[:, 0], prepend=gyro[0, 0])
    total_turn = np.cumsum(rate * steps_s[:, None], axis=0)

    def gyro_turns(lag_s):
        turn_at_keyframes = np.column_stack([
            np.interp(times + lag_s, gyro[:, 0], total_turn[:, axis]) for axis in range(3)])
        return np.diff(turn_at_keyframes, axis=0)

    # Small rotations between neighboring frames, so rotation vectors add up.
    path_turns = np.array([recording.rotation_vector(before[:3, :3].T @ after[:3, :3])
                           for before, after in zip(poses[:-1], poses[1:])])
    lags_s = np.arange(-0.1, 0.1005, 0.001)
    errors = [np.median(np.linalg.norm(path_turns - gyro_turns(lag_s), axis=1))
              for lag_s in lags_s]
    best_lag_s = lags_s[int(np.argmin(errors))]
    error_deg = np.degrees(np.linalg.norm(path_turns - gyro_turns(best_lag_s), axis=1))
    print(f"gyro clock lag: {best_lag_s * 1000:.0f} ms")
    print(f"frame-to-frame rotation vs gyro: median {np.median(error_deg):.3f} deg, "
          f"p95 {np.percentile(error_deg, 95):.3f}, max {error_deg.max():.2f}")
    for k in np.argsort(-error_deg)[:5]:
        if error_deg[k] > 1:
            print(f"  disagrees by {error_deg[k]:.1f} deg at {times[k] - times[0]:.1f} s")


def print_loop_check(folder, times, poses):
    """Matches frames from the start and end of the walk that show the same place."""
    length_m = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
    print(f"path length {length_m:.2f} m")
    image_paths = recording.Recording(folder, times).image_paths
    matcher = loop.CornerMatcher(folder)

    def load_frames(first, last):
        keyframes = np.unique(np.linspace(first, last, FRAMES_PER_END).astype(int))
        return [(k, matcher.load(image_paths[k])) for k in keyframes]

    end_length = max(1, int(WALK_END_SHARE * len(times)))
    early_frames = load_frames(0, end_length)
    late_frames = load_frames(len(times) - 1 - end_length, len(times) - 1)
    matches = []
    for i, early in early_frames:
        for j, late in late_frames:
            early_to_late, inliers = matcher.match(early, late)
            if early_to_late is not None and inliers >= MIN_INLIERS:
                # The trajectory gives late to early.
                error = early_to_late @ np.linalg.inv(poses[i]) @ poses[j]
                matches.append((np.linalg.norm(error[:3, 3]),
                                np.degrees(recording.rotation_angle(error[:3, :3])),
                                inliers, i, j))
    if not matches:
        print("no start and end frames show the same place, so drift is unknown")
        return
    drift_m, turn_deg = np.median([match[:2] for match in matches], axis=0)
    low_m, high_m = np.percentile([match[0] for match in matches], [10, 90])
    print(f"drift: {drift_m:.3f} m ({100 * drift_m / length_m:.1f}% of path), "
          f"{turn_deg:.2f} deg; median of {len(matches)} matches, "
          f"10-90%: {low_m:.3f}-{high_m:.3f} m")
    error_m, _, inliers, i, j = max(matches, key=lambda match: match[2])
    print(f"best match: {times[i] - times[0]:.1f} s and {times[j] - times[0]:.1f} s, "
          f"{inliers} inliers, {error_m:.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    folder = parser.parse_args().sequence
    path = recording.best_trajectory(folder)
    print(f"evaluating {path.name}")
    times, poses = recording.read_trajectory(path)
    if (folder / "gyro.csv").exists():
        print_gyro_check(folder, times, poses)
    print_loop_check(folder, times, poses)


if __name__ == "__main__":
    main()
