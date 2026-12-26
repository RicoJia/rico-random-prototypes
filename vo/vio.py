"""Tightly coupled RGB-D-inertial odometry.

Corners are tracked with optical flow. Every few frames a keyframe is added to a
factor graph (GTSAM iSAM2) holding camera observations of landmarks and the IMU
samples between keyframes. The IMU carries the pose when vision drops out.

The recording must start with the camera still, to find gravity and gyro bias.
Writes trajectory.txt (TUM format, keyframes only), the camera pose in the first
camera's frame, after smoothing over the whole sequence.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, L, V, X

import recording

GRAVITY_M_PER_S2 = 9.81
STILL_START_S = 2.0
KEYFRAME_EVERY = 3  # frames
MAX_TRACKS = 300
MIN_SPACING_PX = 20  # between tracks
STEREO_BASELINE_M = 0.095  # of the D455; models depth noise as disparity noise
PIXEL_SIGMA_PX = 1.0
DISPARITY_SIGMA_PX = 0.2
MAX_PREDICTION_ERROR_PX = 12.0  # tracks further than this from the IMU prediction are dropped
MIN_DEPTH_COVERAGE = 0.05  # emptier depth images are mostly wrong values; ignore them
MIN_OBSERVATIONS = 10  # fewer observations than this counts as a vision dropout


class Imu:
    def __init__(self, folder, lag):
        """lag: IMU timestamp minus image timestamp for the same instant."""
        gyro = np.loadtxt(folder / "gyro.csv", delimiter=",", skiprows=1)
        accel = np.loadtxt(folder / "accel.csv", delimiter=",", skiprows=1)
        self.t = gyro[:, 0] - lag
        self.gyro = gyro[:, 1:]
        self.accel = np.column_stack(
            [np.interp(gyro[:, 0], accel[:, 0], accel[:, i]) for i in range(1, 4)])

    def between(self, start, end):
        """Yield (dt, accel, gyro) covering exactly start to end."""
        first, last = np.searchsorted(self.t, [start, end])
        edges = np.concatenate([[start], self.t[first:last], [end]])
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a > 1e-6:
                i = min(np.searchsorted(self.t, (a + b) / 2), len(self.t) - 1)
                yield b - a, self.accel[i], self.gyro[i]

    def mean(self, start, end):
        m = (self.t >= start) & (self.t <= end)
        if np.degrees(self.gyro[m].std(0).max()) > 1:
            raise SystemExit("The camera moved at the start; hold it still for 2 s")
        return self.accel[m].mean(0), self.gyro[m].mean(0)


class Tracker:
    """Optical-flow tracks with stable ids, seeded by the gyro's predicted rotation."""

    def __init__(self, camera):
        self.camera = camera
        self.gray = None
        self.ids = np.empty(0, int)
        self.pixels = np.empty((0, 2), np.float32)
        self.next_id = 0

    def keep(self, mask):
        self.ids, self.pixels = self.ids[mask], self.pixels[mask]

    def track(self, gray, R_new_old):
        if self.gray is not None and len(self.ids):
            H = self.camera.K @ R_new_old @ np.linalg.inv(self.camera.K)
            old = self.pixels.reshape(-1, 1, 2)
            guess = cv2.perspectiveTransform(old.astype(np.float64), H).astype(np.float32)
            new, ok, _ = cv2.calcOpticalFlowPyrLK(
                self.gray, gray, old, guess, winSize=(21, 21), maxLevel=3,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            back, ok_back, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.gray, new, old.copy(), winSize=(21, 21), maxLevel=3,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            new = new.reshape(-1, 2)
            height, width = gray.shape
            good = (ok.ravel() == 1) & (ok_back.ravel() == 1)
            good &= np.linalg.norm(back.reshape(-1, 2) - self.pixels, axis=1) < 1
            good &= (new > 4).all(1) & (new[:, 0] < width - 5) & (new[:, 1] < height - 5)
            self.pixels = new
            self.keep(good)
        self.gray = gray

    def add_corners(self, ignore=None):
        room = MAX_TRACKS - len(self.ids)
        if room <= 0:
            return
        mask = np.full(self.gray.shape, 255, np.uint8)
        if ignore is not None:
            mask[ignore] = 0
        for x, y in self.pixels:
            cv2.circle(mask, (int(x), int(y)), MIN_SPACING_PX, 0, -1)
        corners = cv2.goodFeaturesToTrack(self.gray, room, 0.01, MIN_SPACING_PX, mask=mask)
        if corners is None:
            return
        corners = corners.reshape(-1, 2)
        self.ids = np.append(self.ids, np.arange(self.next_id, self.next_id + len(corners)))
        self.next_id += len(corners)
        self.pixels = np.vstack([self.pixels, corners]).astype(np.float32)


def sample_depth(depth, pixels, scale):
    """Median depth of each 3x3 patch in meters, 0 where missing or on an edge."""
    col, row = np.round(pixels).astype(int).T
    patch = np.stack([depth[row + dy, col + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    patch = patch * scale
    z = np.median(patch, axis=0)
    ok = (patch.min(0) > recording.MIN_DEPTH_M) & (z < recording.MAX_DEPTH_M)
    ok &= (patch.max(0) - patch.min(0)) < 0.05 * z
    return np.where(ok, z, 0)


class Vio:
    def __init__(self, camera, body_T_camera, accel, gyro, t):
        self.camera = camera
        self.body_T_camera = gtsam.Pose3(body_T_camera)
        K = camera.K
        self.mono_K = gtsam.Cal3_S2(K[0, 0], K[1, 1], 0, K[0, 2], K[1, 2])
        self.stereo_K = gtsam.Cal3_S2Stereo(K[0, 0], K[1, 1], 0, K[0, 2], K[1, 2],
                                            STEREO_BASELINE_M)
        huber = gtsam.noiseModel.mEstimator.Huber.Create(1.345)
        # uR = uL - disparity, so uL and uR share the pixel error.
        left = PIXEL_SIGMA_PX ** 2
        right = left + DISPARITY_SIGMA_PX ** 2
        self.stereo_noise = gtsam.noiseModel.Robust.Create(
            huber, gtsam.noiseModel.Gaussian.Covariance(
                np.array([[left, left, 0], [left, right, 0], [0, 0, left]])))
        self.mono_noise = gtsam.noiseModel.Robust.Create(
            huber, gtsam.noiseModel.Isotropic.Sigma(2, PIXEL_SIGMA_PX))

        # Looser than the sensor's white noise, to absorb scale and timing errors.
        params = gtsam.PreintegrationCombinedParams.MakeSharedU(GRAVITY_M_PER_S2)
        params.setAccelerometerCovariance(np.eye(3) * 1e-2 ** 2)
        params.setGyroscopeCovariance(np.eye(3) * 1e-3 ** 2)
        params.setIntegrationCovariance(np.eye(3) * 1e-4 ** 2)
        params.setBiasAccCovariance(np.eye(3) * 5e-3 ** 2)
        params.setBiasOmegaCovariance(np.eye(3) * 1e-4 ** 2)
        self.imu_params = params

        # At rest the accelerometer points up. Yaw is free, so any choice works.
        up = accel / np.linalg.norm(accel)
        side = np.cross(up, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        world_R_body = np.stack([side, np.cross(up, side), up])
        self.pose = gtsam.Pose3(gtsam.Rot3(world_R_body), np.zeros(3))
        self.velocity = np.zeros(3)
        self.bias = gtsam.imuBias.ConstantBias(accel - up * GRAVITY_M_PER_S2, gyro)

        self.isam = gtsam.ISAM2(gtsam.ISAM2Params())
        self.graph, self.values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        sigmas = gtsam.noiseModel.Diagonal.Sigmas
        self.graph.add(gtsam.PriorFactorPose3(
            X(0), self.pose, sigmas(np.array([0.02, 0.02, 1e-3, 1e-3, 1e-3, 1e-3]))))
        self.graph.add(gtsam.PriorFactorVector(V(0), self.velocity, sigmas(np.full(3, 1e-2))))
        self.graph.add(gtsam.PriorFactorConstantBias(
            B(0), self.bias, sigmas(np.array([0.2] * 3 + [2e-3] * 3))))
        self.times = [t]
        self.candidates = {}  # id -> (keyframe, observation, point in world)
        self.landmarks = set()
        self.insert_pose_velocity_bias()

    def insert_pose_velocity_bias(self):
        k = len(self.times) - 1
        self.values.insert(X(k), self.pose)
        self.values.insert(V(k), self.velocity)
        self.values.insert(B(k), self.bias)

    def predict(self, imu, t):
        """Move the state to time t with the IMU alone."""
        k = len(self.times)
        preintegrated = gtsam.PreintegratedCombinedMeasurements(self.imu_params, self.bias)
        for dt, accel, gyro in imu.between(self.times[-1], t):
            preintegrated.integrateMeasurement(accel, gyro, dt)
        state = preintegrated.predict(gtsam.NavState(self.pose, self.velocity), self.bias)
        self.pose, self.velocity = state.pose(), state.velocity()
        self.graph.add(gtsam.CombinedImuFactor(
            X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), preintegrated))
        self.times.append(t)
        self.insert_pose_velocity_bias()

    def camera_matrix(self):
        return self.pose.compose(self.body_T_camera).matrix()

    def observe(self, ids, pixels, depths_m):
        """Add this keyframe's observations; return which tracks are still trusted."""
        k = len(self.times) - 1
        camera_to_world = self.camera_matrix()
        trusted = np.ones(len(ids), bool)
        known, points = [], []
        for n, i in enumerate(ids):
            if i in self.landmarks:
                points.append(self.isam.calculateEstimatePoint3(L(i)))
                known.append(n)
            elif i in self.candidates:
                points.append(self.candidates[i][2])
                known.append(n)

        if known:
            known = np.array(known)
            inliers = self.find_consistent_points(
                np.array(points), pixels[known], camera_to_world)
            trusted[known[~inliers]] = False
            for n, point in zip(known[inliers], np.array(points)[inliers]):
                i = ids[n]
                if i in self.candidates:
                    # Seen twice and consistent: worth a landmark.
                    first, observation, _ = self.candidates.pop(i)
                    self.values.insert(L(i), point)
                    self.landmarks.add(i)
                    self.add_factor(first, i, *observation)
                self.add_factor(k, i, pixels[n], depths_m[n])
            count = int(inliers.sum())
        else:
            count = 0

        K = self.camera.K
        for n, i in enumerate(ids):
            is_new = i not in self.landmarks and i not in self.candidates
            if trusted[n] and depths_m[n] > 0 and is_new:
                ray = np.array([(pixels[n, 0] - K[0, 2]) / K[0, 0],
                                (pixels[n, 1] - K[1, 2]) / K[1, 1], 1])
                point = camera_to_world[:3, :3] @ (ray * depths_m[n]) + camera_to_world[:3, 3]
                self.candidates[i] = (k, (pixels[n], depths_m[n]), point)
        return trusted, count

    def find_consistent_points(self, points, pixels, camera_to_world):
        """Which landmarks agree with the IMU prediction. Rejects moving objects."""
        local = (points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
        front = local[:, 2] > 0.1
        projected = local @ self.camera.K.T
        projected = projected[:, :2] / np.where(front, local[:, 2], 1)[:, None]
        error = np.linalg.norm(projected - pixels, axis=1)
        inliers = front & (error < MAX_PREDICTION_ERROR_PX)
        if inliers.sum() >= 6:
            ok, _, _, chosen = cv2.solvePnPRansac(
                points[inliers], pixels[inliers].astype(np.float64), self.camera.K, None,
                iterationsCount=100, reprojectionError=2.5, flags=cv2.SOLVEPNP_AP3P)
            if ok and chosen is not None:
                picked = np.flatnonzero(inliers)[chosen.ravel()]
                inliers = np.zeros(len(points), bool)
                inliers[picked] = True
        return inliers

    def add_factor(self, k, i, pixel, depth_m):
        u, v = float(pixel[0]), float(pixel[1])
        if depth_m > 0:
            right = u - self.camera.K[0, 0] * STEREO_BASELINE_M / depth_m
            self.graph.add(gtsam.GenericStereoFactor3D(
                gtsam.StereoPoint2(u, right, v), self.stereo_noise, X(k), L(i),
                self.stereo_K, False, False, self.body_T_camera))
        else:
            self.graph.add(gtsam.GenericProjectionFactorCal3_S2(
                np.array([u, v]), self.mono_noise, X(k), L(i),
                self.mono_K, False, False, self.body_T_camera))

    def optimize(self):
        self.isam.update(self.graph, self.values)
        self.isam.update()
        self.graph, self.values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        k = len(self.times) - 1
        self.pose = self.isam.calculateEstimatePose3(X(k))
        self.velocity = self.isam.calculateEstimateVector(V(k))
        self.bias = self.isam.calculateEstimateConstantBias(B(k))

    def trajectory(self):
        """Smoothed camera poses, relative to the first."""
        estimate = self.isam.calculateBestEstimate()
        poses = np.array([estimate.atPose3(X(k)).compose(self.body_T_camera).matrix()
                          for k in range(len(self.times))])
        return np.linalg.inv(poses[0]) @ poses


def load_images(folder, sequence, ahead=16):
    """Yield (time, gray, depth) in order, decoding ahead in threads. Depth is read
    only for keyframes and is None otherwise."""

    def load(n):
        time, rgb, depth_file = sequence[n]
        gray = cv2.imread(str(folder / rgb), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(f"Could not read {rgb}")
        if n % KEYFRAME_EVERY:
            return time, gray, None
        depth = cv2.imread(str(folder / depth_file), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise OSError(f"Could not read {depth_file}")
        return time, gray, depth

    with ThreadPoolExecutor(4) as pool:
        pending = deque()
        for n in range(len(sequence)):
            pending.append(pool.submit(load, n))
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def find_vision_dropouts(times, counts):
    """Spans of keyframes with too little vision, as (start, end) seconds."""
    spans, start = [], None
    for time, count in zip(times, counts):
        if count < MIN_OBSERVATIONS and start is None:
            start = time
        elif count >= MIN_OBSERVATIONS and start is not None:
            spans.append((start, time))
            start = None
    if start is not None:
        spans.append((start, times[-1]))
    return spans


def main():
    parser = argparse.ArgumentParser(description="RGB-D-inertial odometry")
    parser.add_argument("sequence", type=Path, help="e.g. recordings/room1")
    parser.add_argument("--imu-lag-ms", type=float, default=-9,
                        help="IMU timestamp minus image timestamp (measured on room1)")
    parser.add_argument("--filter-moving", action="store_true",
                        help="ignore moving objects found by objects.py")
    args = parser.parse_args()
    folder = args.sequence
    if args.filter_moving:
        moving = recording.MovingMask(folder)

    camera = recording.Camera(folder / "camera.json")
    body_T_camera = np.eye(4)
    body_T_camera[:3, :3] = camera.color_to_imu["rotation"]
    body_T_camera[:3, 3] = camera.color_to_imu["translation"]
    R_bc = body_T_camera[:3, :3]

    imu = Imu(folder, args.imu_lag_ms / 1000)
    sequence = list(recording.read_image_paths(folder))
    # Images can precede the first usable IMU sample.
    sequence = [s for s in sequence if imu.t[0] <= s[0] <= imu.t[-1]]
    start = sequence[0][0]
    accel, gyro = imu.mean(start, start + STILL_START_S)
    vio = Vio(camera, body_T_camera, accel, gyro, start)
    tracker = Tracker(camera)
    counts, blank_depth = [], 0
    previous = start

    for n, (t, gray, depth) in enumerate(load_images(folder, sequence)):
        turn = np.eye(3)
        for dt, _, rate in imu.between(previous, t):
            turn = turn @ cv2.Rodrigues((rate - vio.bias.gyroscope()) * dt)[0]
        tracker.track(gray, (R_bc.T @ turn @ R_bc).T)
        previous = t
        if depth is None:
            continue

        sample = depth[::4, ::4] * camera.depth_scale
        if np.mean((sample > 0) & (sample < 10)) < MIN_DEPTH_COVERAGE:
            depth = np.zeros_like(depth)
            blank_depth += 1
        if n:
            vio.predict(imu, t)
        ignore = None
        if args.filter_moving:
            ignore = moving.at(t, gray.shape)
            col, row = np.round(tracker.pixels).astype(int).T
            tracker.keep(~ignore[row, col])
        tracker.add_corners(ignore)
        if len(tracker.ids):
            trusted, count = vio.observe(
                tracker.ids, camera.undistort(tracker.pixels.astype(np.float64)),
                sample_depth(depth, tracker.pixels, camera.depth_scale))
            tracker.keep(trusted)
        else:
            count = 0
        if n:
            counts.append(count)
        vio.optimize()

    recording.write_trajectory(folder / "trajectory.txt", vio.times, vio.trajectory())
    # Any refinement was computed from the old trajectory.
    for name in ("trajectory_loop.txt", "trajectory_aligned.txt"):
        (folder / name).unlink(missing_ok=True)

    print(f"{len(vio.times)} keyframes, {len(vio.landmarks)} landmarks, "
          f"median {np.median(counts):.0f} observations per keyframe, "
          f"{blank_depth} keyframes without usable depth")
    for a, b in find_vision_dropouts(vio.times[1:], counts):
        print(f"IMU only from {a - start:.1f} to {b - start:.1f} s")
    print(f"accel bias {vio.bias.accelerometer().round(3)} m/s^2, "
          f"gyro bias {vio.bias.gyroscope().round(4)} rad/s, "
          f"final speed {np.linalg.norm(vio.velocity):.3f} m/s")


if __name__ == "__main__":
    main()
