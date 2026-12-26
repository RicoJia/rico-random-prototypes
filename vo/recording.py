"""Read a recording: its camera, photos, depth, camera path, and what later steps saved.

Every other script reads the recording folder through this file:

1. Camera: focal lengths, and the maps that remove the lens distortion.
2. Recording: undistorted photos and depth of the keyframes.
3. Trajectories: one camera pose per keyframe, in the first camera's frame.
4. SplatViews: the poses and brightness that splat.py fitted to its photos.
"""

import json
from pathlib import Path

import cv2
import numpy as np

# Trusted depth. Past this the D455's error grows quickly.
MIN_DEPTH_M, MAX_DEPTH_M = 0.4, 6.0
DEPTH_BIAS = 0.0011  # meters it reads too far, per square meter of distance


class Camera:
    def __init__(self, path):
        settings = json.loads(Path(path).read_text())
        self.K = np.array([[settings["fx"], 0, settings["cx"]],
                           [0, settings["fy"], settings["cy"]], [0, 0, 1]])
        self.distortion = settings["distortion"]
        self.depth_scale = settings["depth_scale"]
        self.size = (settings["width"], settings["height"])
        self.color_to_imu = settings["color_to_imu"]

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

    def pixel_rays(self):
        """Direction of every ideal pixel in the camera's frame, 1 m deep."""
        width, height = self.size
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        return np.dstack([(x - self.K[0, 2]) / self.K[0, 0],
                          (y - self.K[1, 2]) / self.K[1, 1], np.ones_like(x)])


class MovingMask:
    """Pixels of the raw images that lie on a moving object, as found by objects.py."""

    def __init__(self, folder, grow=7):
        self.folder = folder / "objects" / "moving"
        if not self.folder.exists():
            raise SystemExit("--filter-moving needs objects.py to be run first")
        self.kernel = np.ones((2 * grow + 1,) * 2, np.uint8)  # outlines run a little small

    def at(self, time, shape):
        path = self.folder / f"{time:.6f}.png"
        if not path.exists():
            return np.zeros(shape, bool)
        return cv2.dilate(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), self.kernel) > 0


class Recording:
    """Undistorted photos and depth of the keyframes at the given times.

    depth_bias is how much too far the camera reads, in meters per square meter of
    distance. depth() corrects for it."""

    def __init__(self, folder, times, filter_moving=False, depth_bias=0.0):
        self.folder, self.times, self.depth_bias = folder, times, depth_bias
        self.camera = Camera(folder / "camera.json")
        self.maps = self.camera.undistortion_maps()
        self.rays = self.camera.pixel_rays()
        self.moving = MovingMask(folder) if filter_moving else None
        image_paths_by_time = {round(time, 6): (color, depth)
                               for time, color, depth in read_image_paths(folder)}
        self.image_paths = [image_paths_by_time[round(time, 6)] for time in times]
        self.keyframe_by_time = {round(time, 6): k for k, time in enumerate(times)}

    def keyframes_at(self, times):
        return [self.keyframe_by_time[round(time, 6)] for time in times]

    def photo(self, k, flags=cv2.IMREAD_COLOR):
        """RGB photo from 0 to 255, or a gray one with IMREAD_GRAYSCALE."""
        image = cv2.imread(str(self.folder / self.image_paths[k][0]), flags)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR)

    def depth(self, k):
        """Depth in meters, 0 where the camera measured none."""
        depth = cv2.imread(str(self.folder / self.image_paths[k][1]), cv2.IMREAD_UNCHANGED)
        depth = cv2.remap(depth, *self.maps, cv2.INTER_NEAREST).astype(np.float32)
        depth *= self.camera.depth_scale
        return depth - self.depth_bias * depth ** 2

    def moving_pixels(self, k):
        shape = self.camera.size[::-1]
        if not self.moving:
            return np.zeros(shape, bool)
        moving = self.moving.at(self.times[k], shape).astype(np.uint8)
        return cv2.remap(moving, *self.maps, cv2.INTER_NEAREST) > 0

    def still_depth(self, k):
        """Depth in meters, 0 where there is none or something moves."""
        depth = self.depth(k)
        depth[self.moving_pixels(k)] = 0
        return depth


def object_edges(depth, side_px=3, max_jump_share=0.05):
    """Pixels next to a jump in depth, where the camera blends the front and the back."""
    kernel = np.ones((side_px, side_px), np.uint8)
    return cv2.dilate(depth, kernel) - cv2.erode(depth, kernel) > max_jump_share * depth


def read_image_paths(folder):
    """Yields the time, color file and depth file of every image."""
    for line in (folder / "associations.txt").read_text().splitlines():
        time, color, _, depth = line.split()
        yield float(time), color, depth


def up_direction(folder, start):
    """Unit vector opposing gravity in the first camera's frame, from a still start."""
    accel = np.loadtxt(folder / "accel.csv", delimiter=",", skiprows=1)
    still = (accel[:, 0] >= start) & (accel[:, 0] < start + 2)
    color_to_imu = np.array(Camera(folder / "camera.json").color_to_imu["rotation"])
    up = color_to_imu.T @ accel[still, 1:].mean(0)
    return up / np.linalg.norm(up)


def rotation_vector(rotation):
    return cv2.Rodrigues(rotation)[0].ravel()


def rotation_angle(rotation):
    return np.linalg.norm(rotation_vector(rotation))


def create_pose(turn, shift):
    """4x4 pose from a rotation vector and a translation."""
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.asarray(turn, float))[0]
    pose[:3, 3] = shift
    return pose


def quaternion(rotation):
    """Rotation matrix to (x, y, z, w)."""
    turn = rotation_vector(rotation)
    angle = np.linalg.norm(turn)
    if angle < 1e-12:
        return np.array([0, 0, 0, 1.0])
    return np.append(turn / angle * np.sin(angle / 2), np.cos(angle / 2))


def read_trajectory(path):
    """Times, and camera-to-world poses as 4x4 matrices."""
    rows = np.loadtxt(path, ndmin=2)
    poses = []
    for row in rows:
        x_y_z, w = row[4:7], row[7]
        length = np.linalg.norm(x_y_z)
        turn = x_y_z / length * 2 * np.arctan2(length, w) if length > 0 else np.zeros(3)
        poses.append(create_pose(turn, row[1:4]))
    return rows[:, 0], np.array(poses)


def write_trajectory(path, times, poses):
    with open(path, "w") as file:
        for time, pose in zip(times, poses):
            values = [*pose[:3, 3], *quaternion(pose[:3, :3])]
            file.write(f"{time:.6f} " + " ".join(f"{value:.6f}" for value in values) + "\n")


def best_trajectory(folder):
    """The most refined trajectory there is: from align.py, else loop.py, else vio.py."""
    paths = [folder / f"trajectory{name}.txt" for name in ("_aligned", "_loop", "")]
    return next((path for path in paths if path.exists()), paths[-1])


def camera_speeds(times, poses):
    """Camera rotation and translation per second, in its own frame."""
    speeds = []
    for k in range(len(times)):
        before, after = max(k - 1, 0), min(k + 1, len(times) - 1)
        move = np.linalg.inv(poses[before]) @ poses[after]
        speeds.append(np.concatenate([rotation_vector(move[:3, :3]), move[:3, 3]])
                      / (times[after] - times[before]))
    return np.array(speeds)


class SplatViews:
    """The photos splat.py trained on: corrected poses, brightness and shutter time."""

    def __init__(self, path):
        if not path.exists():
            raise SystemExit(f"{path} does not exist; run splat.py first")
        saved = np.load(path)
        self.times, self.poses = saved["times"], saved["poses"]
        self.exposure, self.shutter = saved["exposure"], saved["shutter"]
        self.skip = float(saved.get("skip", 0))  # seconds left out at the start

    def correct(self, times, poses):
        """Move every pose onto the splat's path, blending between its photos.

        The path may have been refined after the splat was trained. Everything built from the
        splat still follows the splat's own path, so that they line up."""
        nearest = abs(times[:, None] - self.times).argmin(0)
        changes = np.linalg.inv(poses[nearest]) @ self.poses
        changes = np.array([[*rotation_vector(change[:3, :3]), *change[:3, 3]]
                            for change in changes])
        changes = np.column_stack([np.interp(times, self.times, column)
                                   for column in changes.T])
        return poses @ np.array([create_pose(change[:3], change[3:]) for change in changes])

    def even_out(self, times):
        """Gain and offset per color channel that undo each image's own exposure."""
        light = np.column_stack([np.interp(times, self.times, column)
                                 for column in self.exposure.T])
        return np.exp(light[:, :3]).astype(np.float32), light[:, 3:].astype(np.float32)
