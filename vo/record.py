"""Record a D455 sequence to disk in the TUM RGB-D layout.

recordings/<name>/
    rgb/<t>.png      8-bit color
    depth/<t>.png    16-bit depth aligned to color; meters = value * depth_scale
    rgb.txt, depth.txt, associations.txt
    depth_health.csv t, fraction of pixels with depth, depth exposure (us), gain
    camera.json      color intrinsics, depth_scale, and color-to-IMU transform (meters)
    accel.csv, gyro.csv   t, x, y, z in m/s^2 and rad/s (skipped with --no-imu)

All timestamps are in seconds. Note that depth_scale is 0.001, while TUM's own
datasets use 1/5000.
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

WRITERS = 4
MAX_PENDING = 120  # frame pairs held in memory while waiting for the disk
LOW_COVERAGE = 0.4  # warn below this fraction of valid depth pixels
MAX_PAIR_OFFSET_MS = 5  # color and depth normally match to within 0.1 ms
WARMUP_FRAMES = 30  # consecutive matched pairs, also lets auto exposure settle


def is_matched(frames):
    """librealsense can pair new color with a stale depth frame, mostly at startup."""
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        return False
    return abs(color.get_timestamp() - depth.get_timestamp()) < MAX_PAIR_OFFSET_MS


def wait_until_matched(pipeline, timeout=15):
    deadline = time.monotonic() + timeout
    streak = 0
    while streak < WARMUP_FRAMES:
        if time.monotonic() > deadline:
            raise RuntimeError("Color and depth never synchronized; replug the camera")
        streak = streak + 1 if is_matched(pipeline.wait_for_frames()) else 0


def metadata(frame, key):
    return frame.get_frame_metadata(key) if frame.supports_frame_metadata(key) else -1


def start_imu(samples):
    """Stream the IMU on its own pipeline so it cannot stall the images."""

    def on_frame(frame):
        motion = frame.as_motion_frame()
        d = motion.get_motion_data()
        samples[motion.get_profile().stream_type()].append(
            (motion.get_timestamp() / 1000, d.x, d.y, d.z)
        )

    config = rs.config()
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 200)
    config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
    pipeline = rs.pipeline()
    try:
        pipeline.start(config, on_frame)
    except RuntimeError as error:
        if "Permission denied" not in str(error):
            raise
        raise SystemExit(
            "No permission to read the IMU. Install the udev rules (see README.md), "
            "or record without it using --no-imu."
        )
    return pipeline


def color_to_imu(profile):
    """Transform taking points in the color frame to the IMU frame: p_imu = R p + t."""
    color = profile.get_stream(rs.stream.color)
    for sensor in profile.get_device().query_sensors():
        for stream in sensor.get_stream_profiles():
            if stream.stream_type() == rs.stream.accel:
                e = color.get_extrinsics_to(stream)
                # librealsense stores rotations column-major.
                rotation = np.array(e.rotation).reshape(3, 3).T
                return {"rotation": rotation.tolist(), "translation": list(e.translation)}
    raise RuntimeError("Camera has no accelerometer")


def save_pair(out, name, color, depth):
    fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    for folder, image in (("rgb", color), ("depth", depth)):
        path = out / folder / f"{name}.png"
        if not cv2.imwrite(str(path), image, fast):
            raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description="Record a D455 RGB-D sequence")
    parser.add_argument("--name", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seconds", type=float, help="stop after this long")
    parser.add_argument("--no-imu", dest="imu", action="store_false", help="skip accel and gyro")
    parser.add_argument("--preview", action="store_true", help="show live color; q stops")
    args = parser.parse_args()

    config = rs.config()
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)

    imu = {rs.stream.accel: [], rs.stream.gyro: []}
    imu_pipeline = start_imu(imu) if args.imu else None
    pipeline = rs.pipeline()
    pairs = []
    futures = []
    missed = 0
    health = []
    last_warning = 0
    try:
        profile = pipeline.start(config)
        try:
            for sensor in profile.get_device().query_sensors():
                # Keep 30 fps in dim rooms instead of lengthening the exposure.
                if sensor.supports(rs.option.auto_exposure_priority):
                    sensor.set_option(rs.option.auto_exposure_priority, 0)
            wait_until_matched(pipeline)

            out = Path(__file__).resolve().parent / "recordings" / args.name
            (out / "rgb").mkdir(parents=True)
            (out / "depth").mkdir()

            k = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
            camera = {
                "width": k.width, "height": k.height,
                "fx": k.fx, "fy": k.fy, "cx": k.ppx, "cy": k.ppy,
                "distortion_model": str(k.model), "distortion": list(k.coeffs),
                "depth_scale": profile.get_device().first_depth_sensor().get_depth_scale(),
            }
            if args.imu:
                camera["color_to_imu"] = color_to_imu(profile)
            (out / "camera.json").write_text(json.dumps(camera, indent=2) + "\n")

            align = rs.align(rs.stream.color)
            slots = threading.Semaphore(MAX_PENDING)
            last_number = None
            print(f"Recording to {out} (Ctrl+C to stop)")
            start = time.monotonic()
            with ThreadPoolExecutor(WRITERS) as pool:
                try:
                    while args.seconds is None or time.monotonic() - start < args.seconds:
                        frames = pipeline.wait_for_frames()
                        if not is_matched(frames):
                            continue
                        frames = align.process(frames)
                        color, depth = frames.get_color_frame(), frames.get_depth_frame()
                        number = color.get_frame_number()
                        if number == last_number:
                            continue
                        if last_number is not None:
                            missed += max(0, number - last_number - 1)
                        last_number = number

                        t_color = color.get_timestamp() / 1000
                        t_depth = depth.get_timestamp() / 1000
                        name = f"{t_color:.6f}"
                        # Copy: librealsense reuses its frame buffers.
                        color_image = np.array(color.get_data())
                        depth_image = np.array(depth.get_data())
                        sample = depth_image[::4, ::4] * camera["depth_scale"]
                        coverage = np.mean((sample > 0) & (sample < 10))
                        health.append((t_depth, coverage,
                                       metadata(depth, rs.frame_metadata_value.actual_exposure),
                                       metadata(depth, rs.frame_metadata_value.gain_level)))
                        if coverage < LOW_COVERAGE and time.monotonic() - last_warning > 1:
                            last_warning = time.monotonic()
                            print(f"Low depth: only {coverage:.0%} of pixels are valid")
                        slots.acquire()
                        future = pool.submit(save_pair, out, name, color_image, depth_image)
                        future.add_done_callback(lambda _: slots.release())
                        futures.append(future)
                        pairs.append((name, t_color, t_depth))

                        if args.preview:
                            cv2.imshow("record", color_image)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                except KeyboardInterrupt:
                    print("\nStopping, finishing writes")
        finally:
            pipeline.stop()
    finally:
        if imu_pipeline:
            imu_pipeline.stop()

    for future in futures:
        future.result()  # surface any write error

    with open(out / "rgb.txt", "w") as rgb, open(out / "depth.txt", "w") as dep, \
            open(out / "associations.txt", "w") as both:
        for name, t_color, t_depth in pairs:
            rgb.write(f"{t_color:.6f} rgb/{name}.png\n")
            dep.write(f"{t_depth:.6f} depth/{name}.png\n")
            both.write(f"{t_color:.6f} rgb/{name}.png {t_depth:.6f} depth/{name}.png\n")
    with open(out / "depth_health.csv", "w") as f:
        f.write("t,coverage,exposure_us,gain\n")
        f.writelines(f"{t:.6f},{c:.3f},{e},{g}\n" for t, c, e, g in health)
    low = sum(c < LOW_COVERAGE for _, c, _, _ in health)
    print(f"{low} of {len(health)} frames had low depth coverage")
    if args.imu:
        for stream, filename in ((rs.stream.accel, "accel.csv"), (rs.stream.gyro, "gyro.csv")):
            with open(out / filename, "w") as f:
                f.write("t,x,y,z\n")
                f.writelines(f"{t:.6f},{x},{y},{z}\n" for t, x, y, z in imu[stream])
            print(f"{filename}: {len(imu[stream])} samples")

    span = pairs[-1][1] - pairs[0][1] if len(pairs) > 1 else 0
    fps = (len(pairs) - 1) / span if span else 0
    print(f"{len(pairs)} frame pairs over {span:.1f} s ({fps:.1f} fps), {missed} missed")


if __name__ == "__main__":
    main()
