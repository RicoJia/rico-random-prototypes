"""Shared helpers: camera model, sequence reading, and ORB + PnP pose between two frames."""

import json
from pathlib import Path

import cv2
import numpy as np

MIN_DEPTH, MAX_DEPTH = 0.4, 6.0  # meters; D455 depth error grows quickly past this
GRID = (8, 5)  # columns, rows
PER_CELL = 40
MIN_INLIERS = 20
REPROJECTION_PX = 2.0


class Camera:
    def __init__(self, path):
        c = json.loads(Path(path).read_text())
        self.K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        self.distortion = c["distortion"]
        self.depth_scale = c["depth_scale"]
        self.size = (c["width"], c["height"])

    def undistort(self, pixels):
        """Ideal pinhole pixels. The D455's inverse Brown-Conrady model maps
        distorted to undistorted directly, so no iteration is needed."""
        k1, k2, p1, p2, k3 = self.distortion
        x = (pixels[:, 0] - self.K[0, 2]) / self.K[0, 0]
        y = (pixels[:, 1] - self.K[1, 2]) / self.K[1, 1]
        r2 = x * x + y * y
        f = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xu = x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yu = y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
        return np.column_stack([xu * self.K[0, 0] + self.K[0, 2],
                                yu * self.K[1, 1] + self.K[1, 2]])

    def undistortion_maps(self):
        """Raw pixel to sample for each ideal pixel, by fixed-point inversion."""
        width, height = self.size
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        ideal = np.column_stack([x.ravel(), y.ravel()]).astype(float)
        raw = ideal.copy()
        for _ in range(10):
            raw += ideal - self.undistort(raw)
        raw = raw.reshape(height, width, 2).astype(np.float32)
        return raw[..., 0], raw[..., 1]


class Frame:
    def __init__(self, camera, orb, gray, depth):
        keypoints = spread(orb.detect(gray, None), gray.shape)
        keypoints, self.descriptors = orb.compute(gray, keypoints)
        raw = np.array([k.pt for k in keypoints], dtype=np.float64).reshape(-1, 2)
        self.pixels = camera.undistort(raw)
        col, row = np.round(raw).astype(int).T
        z = depth[row, col] * camera.depth_scale
        self.has_depth = (z > MIN_DEPTH) & (z < MAX_DEPTH)
        self.points = np.column_stack([
            (self.pixels[:, 0] - camera.K[0, 2]) / camera.K[0, 0] * z,
            (self.pixels[:, 1] - camera.K[1, 2]) / camera.K[1, 1] * z,
            z,
        ])


def spread(keypoints, shape):
    """Keep the strongest corners per grid cell so one object cannot dominate."""
    cells = {}
    for k in sorted(keypoints, key=lambda k: -k.response):
        cell = (int(k.pt[0] * GRID[0] / shape[1]), int(k.pt[1] * GRID[1] / shape[0]))
        kept = cells.setdefault(cell, [])
        if len(kept) < PER_CELL:
            kept.append(k)
    return [k for kept in cells.values() for k in kept]


def relative_pose(camera, matcher, reference, frame):
    """Return (T_frame_reference, inlier count), or (None, count) on failure."""
    if reference.descriptors is None or frame.descriptors is None:
        return None, 0
    good = [m[0] for m in matcher.knnMatch(reference.descriptors, frame.descriptors, k=2)
            if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    good = [m for m in good if reference.has_depth[m.queryIdx]]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    points = reference.points[[m.queryIdx for m in good]]
    pixels = frame.pixels[[m.trainIdx for m in good]]
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        points, pixels, camera.K, None, iterationsCount=300,
        reprojectionError=REPROJECTION_PX, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    count = 0 if inliers is None else len(inliers)
    if not ok or count < MIN_INLIERS:
        return None, count
    inliers = inliers.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(points[inliers], pixels[inliers], camera.K, None, rvec, tvec)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, count


def rotation_angle(R):
    return np.linalg.norm(cv2.Rodrigues(R)[0])


def quaternion(R):
    """Rotation matrix to (x, y, z, w)."""
    rvec = cv2.Rodrigues(R)[0].ravel()
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        return np.array([0, 0, 0, 1.0])
    return np.append(rvec / angle * np.sin(angle / 2), np.cos(angle / 2))


def read_sequence(folder):
    for line in (folder / "associations.txt").read_text().splitlines():
        t, rgb, _, depth = line.split()
        yield float(t), rgb, depth


def up_direction(folder, start):
    """Unit vector opposing gravity in the first camera's frame, from a still start."""
    accel = np.loadtxt(folder / "accel.csv", delimiter=",", skiprows=1)
    still = (accel[:, 0] >= start) & (accel[:, 0] < start + 2)
    R = json.loads((folder / "camera.json").read_text())["color_to_imu"]["rotation"]
    up = np.array(R).T @ accel[still, 1:].mean(0)
    return up / np.linalg.norm(up)


def load_frame(folder, camera, orb, rgb, depth):
    gray = cv2.imread(str(folder / rgb), cv2.IMREAD_GRAYSCALE)
    z = cv2.imread(str(folder / depth), cv2.IMREAD_UNCHANGED)
    if gray is None or z is None:
        raise OSError(f"Could not read {rgb} or {depth}")
    return Frame(camera, orb, gray, z)


def make_tracker():
    return cv2.ORB_create(4000, fastThreshold=10), cv2.BFMatcher(cv2.NORM_HAMMING)
