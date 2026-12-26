# Indoor visual odometry and 3D reconstruction (RealSense D455)

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains each step, what we found, and the problems we solved.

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

The file layout is described at the top of `record.py`. Every other script reads a recording through
`recording.py`.

Start with the camera still for 2-3 seconds (needed for gravity and gyro bias), keep
yourself out of view, and finish where you started so drift can be measured. The
recorder warns when depth is poor; stop and restart if it keeps warning.

## Visual-inertial odometry

```bash
python vio.py recordings/kitchen        # writes trajectory.txt (TUM format)
python loop.py recordings/kitchen       # corrects drift at revisited places, writes trajectory_loop.txt
python align.py recordings/kitchen      # lines up photos and surfaces seen again, writes trajectory_aligned.txt
python evaluate.py recordings/kitchen   # drift from first to last frame, gyro agreement
```

## Leave out moving objects (optional)

```bash
pip install -r requirements-objects.txt               # once; includes PyTorch, several GB
python objects.py recordings/kitchen                  # after vio.py; finds what moves
python vio.py recordings/kitchen --filter-moving
python loop.py recordings/kitchen
python align.py recordings/kitchen --filter-moving
python mesh.py recordings/kitchen --filter-moving
```

People and animals are always left out. Anything else is left out while it moves, whether
or not RF-DETR knows what it is. Something moved while out of view is not detected.

## Mesh

```bash
python mesh.py recordings/kitchen       # writes mesh.ply, on the GPU if available
python view.py recordings/kitchen       # 3D viewer: WASD and arrow keys, ruler, mirror marking
```

For a sharper mesh, train a splat first (below), then run `mesh.py --detail`. It uses the
splat's corrected poses and colors each point from the photos that saw it best.
Meshing a whole house needs about 6.5 GB of GPU memory, so close the viewer first.

If a detailed mesh still has large holes, fill them with rougher surface:

```bash
python fill.py recordings/kitchen --filter-moving    # after mesh.py --detail; writes filled.ply
python view.py recordings/kitchen/filled.ply
```

It uses depth up to 8 m and, close by, the splat's depth. `mesh.ply` stays as it is; measure
on that one, since filled surface can be 10 cm off or more.

Every step uses the most refined trajectory there is: aligned, else loop-closed, else VIO. Once
there is a splat, `mesh.py --detail` and `fill.py` follow the path the splat was trained on, so
after `align.py` retrain the splat first.
Glass reconstructs poorly. A mirror adds a phantom room behind the wall: in `view.py`,
press M, Shift+click the four corners of each mirror, then rerun `mesh.py`.

## Point cloud (optional)

```bash
python cloud.py recordings/kitchen --filter-moving      # after align.py; writes cloud_clean.ply
python view.py recordings/kitchen/cloud_clean.ply       # V colors points by how well they were measured
```

This holds only surface the camera measured, so a gap in it is a place to film again. Add
`--start SECONDS` to leave out the beginning. It needs an NVIDIA GPU.

## Gaussian splat (optional)

```bash
pip install -r requirements-splat.txt        # once; needs an NVIDIA GPU and the CUDA compiler (nvcc)
python splat.py recordings/kitchen           # after align.py; writes splat.ply
python view.py recordings/kitchen --splat    # needs mesh.ply too; G switches mesh and splat
```

A splat looks like a photo where the camera went and gets worse away from its path, or when
looking in a direction that was not filmed. In the viewer, press F to fly the filmed path from
the nearest filmed spot, and F again to stop. When recording, move slowly, turn gently, and see
each surface from several places: blur hurts it most. For a large space, raise `--images` and
`--max-gaussians` (a whole house: 800 and 5000000, which takes about 40 minutes). The first run
compiles gsplat, which takes several minutes. `splat.ply` also opens in other 3DGS viewers. To
show a splat next to another mesh, such as `filled.ply`, add `--splat-file FILE`.

## One object in high resolution (optional)

```bash
python splat.py recordings/kitchen                       # corrects the camera poses
python mesh.py recordings/kitchen
python view.py recordings/kitchen                        # Shift+click the object to get X Y Z
python splat.py recordings/kitchen --images 400 --crop X Y Z SIZE    # a box of SIZE meters
python mesh.py recordings/kitchen --crop X Y Z SIZE      # writes crop.ply, 1 mm voxels
python polish.py recordings/kitchen                      # makes the splat sharp up close
python view.py recordings/kitchen/crop.ply --splat
```

Film the object from all sides and heights. Stay 0.4 to 0.6 m away: closer than 0.4 m the D455
measures little depth. If people or other things move, run `objects.py` and add
`--filter-moving` to `vio.py`, `splat.py`, `mesh.py` and `polish.py`. If colors from one object
land on another, the camera poses of some photos are off. When those are the first ones, add
`--start SECONDS` to `splat.py` to skip them, then rerun `mesh.py` and `polish.py`. This also helps
if the recording starts before the walk does.
