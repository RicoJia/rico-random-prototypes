# Indoor visual odometry and 3D reconstruction (RealSense D455)

## Setup

```bash
source setup.bash
```

The IMU also needs the RealSense udev rules, once per machine
(`99-realsense-libusb.rules` is an unmodified copy from librealsense v2.56.5):

```bash
sudo install -m 644 99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
```

Then unplug the camera and plug it back in.

## Record

```bash
python record.py --name kitchen --preview   # q or Ctrl+C stops
```

The file layout is described at the top of `record.py`.

Start with the camera still for 2-3 seconds (needed for gravity and gyro bias), keep
yourself out of view, and finish where you started so drift can be measured. The
recorder warns when depth is poor; stop and restart if it keeps warning.

## Visual-inertial odometry

```bash
python vio.py recordings/kitchen        # writes trajectory.txt (TUM format)
python loop.py recordings/kitchen       # corrects drift at revisited places, writes trajectory_loop.txt
python evaluate.py recordings/kitchen   # drift from first to last frame, gyro agreement
```

## Mesh

```bash
python mesh.py recordings/kitchen       # writes mesh.ply, on the GPU if available
python view.py recordings/kitchen       # 3D viewer: WASD and arrow keys, ruler, mirror marking
```

`mesh.py` and `evaluate.py` use the loop-closed trajectory when there is one.
Glass reconstructs poorly. A mirror adds a phantom room behind the wall: in `view.py`,
press M, Shift+click the four corners of each mirror, then rerun `mesh.py`.
