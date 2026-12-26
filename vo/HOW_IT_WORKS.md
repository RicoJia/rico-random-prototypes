# How it works, what we found, and what went wrong

We walk around indoors with one RealSense D455 camera, and get back a 3D model that we can
walk through and measure. This doc starts with
[the five main challenges, in pictures](#the-five-main-challenges-in-pictures), and then has three
parts:

1. [How it works](#part-1-how-it-works): the steps, in the order we run them.
2. [What we found](#part-2-what-we-found): what limits the quality, with numbers.
3. [Problems and how we solved them](#part-3-problems-and-how-we-solved-them).

The commands are in [README.md](README.md). The numbers come from four recordings:

| Recording | What it shows | Length | Camera path |
|---|---|---|---|
| `room2` | one room | 53 s | 3.2 m |
| `room1` | a whole-house walk | 247 s | 52 m |
| `gingerbread_house` | two gingerbread houses on a counter, with people walking by | 66 s | 6.5 m |
| `house` | another whole-house walk, at night, with people around | 262 s | 66 m |

## The five main challenges, in pictures

These are in the order in which the steps meet them. Each one links to the details further down.

### 1. Small errors add up, so the same wall appears twice

We work out each camera position from the one before, so every tiny error is passed on (drift).
After the 52 m walk in `room1`, the camera was about 0.7 m from where it should have been, and
walls we passed twice showed up twice.

![Before: the path does not close and one wall appears twice. After: the path closes and there is one wall.](docs/drift.png)

Therefore, when the camera comes back to a place, we recognize it and pull the whole path together
([step 4](#4-recognize-places-seen-twice-looppy)). At a place we kept out of the correction, the
error fell from 54 to 24 cm. So this removes the double walls, but not the last centimeters.

### 2. Photos and surfaces each miss one direction

To remove those last centimeters, we compare whole surfaces and whole photos. Each has a blind
direction. Two corridor walls fit just as well 9 cm further along, so surfaces alone let the path
slide. A photo of a wall is sharp along the wall, but says little about the distance to it.

![Surfaces alone slide along a corridor, photos alone are weak toward the wall, and both together fix both directions.](docs/photos_and_surfaces.png)

So we solve for both together ([step 5](#5-line-up-photos-and-surfaces-alignpy)). Here is the
result on `house`, measured where the camera saw the same place again at least 10 seconds later:

![Shift between photos and gap between surfaces for five camera paths. Both together is best for photos and close to best for surfaces.](docs/path_accuracy.png)

Surfaces alone win by 0.8 mm on their own score, but leave the photos 17 mm apart instead of 9.

### 3. Far depth is noisy, but without it there are holes

The D455 compares two infrared images, so its error grows with the square of the distance: twice as
far means four times the error.

![Depth error against distance: 0.5 cm at 1 m, 2 cm at 2 m, 8 cm at 4 m and 18 cm at 6 m.](docs/depth_error.png)

We therefore stop the normal mesh at 3.5 m. In a large house, that leaves high walls and far rooms
black. So we add rougher surface only there, and let the photos vote on every new piece, because
fused noise also makes surface that isn't there
([step 11](#11-fill-the-holes-fillpy-optional)). In `house`, the black share fell from 18.1% to
3.7%.

### 4. People move, but the math assumes that nothing does

A person who walks by leaves a smear in the model, and can pull the camera path along. A neural
network finds people, but it missed the sliding chair we tested with. So we also ask a simpler
question: was this space empty a moment ago?

![A moment earlier the camera saw through to the wall. Now something stands in that space, so it moved.](docs/moving_objects.png)

This caught the chair in 135 of 143 keyframes, without knowing what a chair is
([step 3](#3-leave-out-what-moves-objectspy-optional)). We leave out whatever either check finds.

### 5. A splat can look sharp on the filmed path, and fuzzy everywhere else

Training only compares the splat with our photos. Long, loose blobs can blend into a perfect picture
from where we filmed, and look like brush strokes from anywhere else.

![Long loose blobs look sharp from the filmed position but not from the side. Small flat blobs look clean from both.](docs/blobs.png)

Here are the gingerbread houses up close, away from the filmed path. In the middle, the white icing
breaks up into strokes:

![Two gingerbread houses, each drawn from the surface, from the splat trained on photos, and from the polished splat.](docs/gingerbread_models.jpg)

For a small object, we rebuild the splat from small flat blobs that lie on the surface
([step 10](#10-rebuild-one-object-finely---crop-and-polishpy-optional)). It then scores 25.8 dB
instead of 27.3 dB on the filmed path, but stays clean up close. We haven't done this for a whole
house, so there the splat is best seen from near the filmed path (**F** in the viewer).

### What we learned from all five

- **Two weak checks beat one strong one**, if they fail in different ways: photos with surfaces, and
  the network with the empty-space check.
- **Judge on data the solve never saw.** Surfaces alone looked best on their own score, and only the
  photos we held back showed the slide.
- **Filming decides the most.** Slow steps, good light, and coming back to each place help more than
  any later step. What the camera never saw stays empty.

## Part 1: How it works

```mermaid
flowchart TD
    record["1. Record color, depth, motion<br/>record.py"] --> path["2. Work out the camera path<br/>vio.py"]
    path --> moving["3. Leave out what moves<br/>objects.py (optional)"]
    moving -- "run vio.py again" --> path
    path --> loop["4. Recognize places seen twice<br/>loop.py"]
    loop --> align["5. Line up photos and surfaces<br/>align.py"]
    align --> cloud["7. Collect measured points<br/>cloud.py (optional)"]
    align --> mesh["6. Merge depth into a surface<br/>mesh.py"]
    align --> splat["8. Train a photo-like model<br/>splat.py"]
    splat --> detail["9. Sharpen the surface<br/>mesh.py --detail"]
    splat --> crop["10. Rebuild one object finely<br/>--crop, polish.py"]
    mesh --> view["12. Walk, measure, mark mirrors<br/>view.py"]
    detail --> fill["11. Fill the holes<br/>fill.py (optional)"]
    detail --> view
    fill --> view
    cloud --> view
    crop --> view
```

### 1. Record color, depth and motion (`record.py`)

First we save three things. The color and depth images come 30 times a second at 848 × 480.
At the same time, the motion sensor (IMU) reports turning and acceleration 200 times a second.
We save everything to disk, so that we can rerun every later step on exactly the same data.

We hold the camera still for the first 2–3 seconds. While it is still, the accelerometer feels
only gravity, so we learn which way is up, and the gyro should read zero, so whatever it does
read is its error (bias).

### 2. Work out the camera path (`vio.py`)

Now we need to know where the camera was for each image, because without that we can't put the
images together. We use the images and the motion sensor together (visual-inertial odometry),
since each covers for the other: images don't drift while we look at the same thing, and the
motion sensor keeps going when the images are blurry or show a blank wall. Nothing is trained
here. It is all geometry.

1. **Follow corners from image to image.** We pick up to 300 corners at least 20 pixels apart,
   so that one busy object can't dominate, and find each one again in the next image (optical
   flow). The gyro tells us how the camera turned, so we know where to start looking. Then we
   follow each corner backward too, and if it doesn't return to within 1 pixel, we drop it.
2. **Guess the new position from motion alone.** Every 3rd image (10 times a second) becomes a
   keyframe. We add up the motion samples since the last keyframe to predict where the camera
   is now.
3. **Throw out corners that disagree.** If a corner is more than 12 pixels from where the
   prediction puts it, we drop it. Then we keep only the largest group of corners that agree on
   one camera position, to within 2.5 pixels (RANSAC). This also removes some moving things.
4. **Trust close depth more than far depth.** The D455 measures depth by comparing two
   infrared images, so its error grows with the square of the distance. With the 0.2 pixels of
   error we assume, that is about 2 cm at 2 m, but 8 cm at 4 m. We therefore feed depth in as a
   pixel shift between two cameras, which gives it the right error at every distance.
5. **Solve for everything together.** Finally we find the camera positions, speeds, sensor
   biases and corner positions that best fit all the measurements so far (a factor graph,
   solved with GTSAM iSAM2). Later images can still correct earlier positions.

The result is `trajectory.txt`, one camera position and direction per keyframe.

### 3. Leave out what moves (`objects.py`, optional)

Everything after this assumes that the world stands still. If a person walks by, they leave a
smear in the model, and they can pull the camera path along with them. So we look for movers in
two ways:

1. **Look for things in space that was empty.** If a point sits where the camera saw empty space
   a moment earlier or later, something must have moved there. We compare each keyframe with
   8 others up to 3 seconds away, and at least 2 of them must agree. We only look 3 seconds away
   because the camera path hardly drifts in that time. The gap has to be 6 cm plus more for
   distance (12 cm at 2 m), since depth gets noisier farther away.
2. **Outline known objects.** At the same time, a neural network (RF-DETR) outlines the objects
   it knows. We always remove people and animals, even while they stand still. We remove any
   other object whole if at least 30% of it was moving in 3 or more keyframes.

The first check needs no training and works for things the network has never seen. The second
one gives a clean outline. We then run `vio.py` again with `--filter-moving`, so that the camera
path no longer uses those pixels.

### 4. Recognize places seen twice (`loop.py`)

Small errors in the path add up (drift). After the 52 m walk in `room1`, the camera was about
0.7 m off by the time it returned, so some walls appeared twice. Therefore, when the camera comes
back to a place, we match the new image with the old one directly and correct the whole path
(loop closure).

1. **Find pairs that may show the same place.** We take every 4th keyframe, and look for others
   at least 15 seconds apart, within 2.5 m, and facing within 60° of the same direction.
2. **Match them.** We compare the fine texture around the corners (ORB features) and compute how
   the camera moved between the two images. At least 25 corners must agree.
3. **Throw out fake matches**, because one bad match would bend the whole path. The motion
   sensor knows which way is up, so a match that tilts the camera by 4° or more must be wrong. A
   match also needs a second one nearby that says the same, to within 15 cm and 3°.
4. **Spread the correction along the path.** Finally we adjust all the positions, so that the
   error is shared over the whole walk instead of appearing as one jump (a pose graph).

The result is `trajectory_loop.txt`. `evaluate.py` then measures the drift that is left.

### 5. Line up photos and surfaces (`align.py`)

Loop closure uses a few hundred corners per match, so places seen twice still sit 1 to 5 cm apart.
Therefore we now compare whole pictures and whole surfaces:

1. **Compare photos of the same place.** We redraw one photo from the other's position using its
   depth, and measure how far each patch is off (optical flow). This is sharp along a wall, but
   weak toward it.
2. **Compare surfaces.** At the same time we join every 3 seconds of depth into a small map
   (a submap), and slide overlapping maps onto each other (point-to-plane ICP). This is sharp
   toward a wall, but blind along it: a corridor fits just as well 9 cm further on. So a direction
   counts only if at least 4% of the surface faces it.
3. **Solve for the path that fits both**, together with the motion from the earlier steps and
   gravity. Then we repeat from the new path, three rounds in total.
4. **Check on photos we held back.** 15% of the photo pairs never enter the solve. If they don't
   line up better than before, nothing is written.

The result is `trajectory_aligned.txt`, which every later step uses.

### 6. Merge the depth into one surface (`mesh.py`)

Next we divide space into 1.5 cm cells. For each depth image, each cell near a surface records
how far it is from that surface, and we average this over all images (TSDF fusion). Averaging
cancels out much of the depth noise. The surface is where the average distance is zero.

Some depth is bad, so we first drop anything beyond 3.5 m and any pixel next to a sudden jump in
depth, where the camera blends the front and the back. Afterwards we keep only surfaces with
enough views behind them (a weight of 5), and remove loose pieces under 500 triangles.

The result is `mesh.ply`, which has the right shape but soft color.

### 7. Collect the measured points (`cloud.py`, optional)

The mesh hides how well each spot was measured, so `cloud.py` also makes a plain point cloud from
the depth alone:

1. First we average all readings in each 1 cm cell. Since the noise grows with the square of the
   distance, a reading from 1 m counts 16 times more than one from 2 m.
2. Then we drop points that fewer than 4 photos saw, or that photos often saw through. A photo
   sees through a point only if everything around that pixel is further away, which protects
   thin things such as chair legs.
3. Next, where the points within 6 cm form a flat patch, we move them onto it. This joins the
   layers of a wall seen at different times, and leaves edges alone.
4. Finally we merge the points per cell again and remove loose specks.

The result is `cloud_clean.ply`. Its gaps are real: the camera never measured those places well.

### 8. Train a photo-like model (`splat.py`, optional)

Here we describe the scene as up to a million small, soft, colored blobs (a Gaussian splat).
We draw the blobs from a camera position, compare the drawing with the real photo, nudge the
blobs to match better, and repeat. This is the training. Only this step and `polish.py` in step 10
train on our recording.

1. **Pick the sharpest photos.** We split the keyframes into 300 groups and take the sharpest
   photo from each. Every 8th one is kept out of training, so that we can test on photos the
   model has never seen.
2. **Start from the measured depth.** We place blobs on the depth points, 1.5 cm apart, or
   coarser in a large space. The depth also keeps guiding the shape during training.
3. **Fit the camera's flaws too.** While the blobs train, we also fit a small position
   correction, a brightness, and an exposure time for each photo. We then blur each drawing the
   way the moving camera blurred the photo. Otherwise, all of these flaws would end up in the
   model as blur.

We get `splat.ply`, which looks like the photos, and `splat_views.npz`, which holds the corrected
positions. The next two steps depend on those corrections.

### 9. Sharpen the surface (`mesh.py --detail`, optional)

The normal mesh averages the color from every photo, including blurry and distant ones. So now we
rebuild it with the corrected positions, add points in between (about 6 mm apart), and color each
point mostly from the photos that saw it best. Each photo counts with a weight of

$$w = \left(\frac{\cos\theta}{z^2\,(1 + b^2)}\right)^3$$

where $\theta$ is how far from head-on the photo saw the surface, $z$ is the distance, and $b$ is
the motion blur in pixels. For example, a photo from twice as far away counts 64 times less.

### 10. Rebuild one object finely (`--crop` and `polish.py`, optional)

For a small object, we spend all the detail on one box, such as 60 cm around the gingerbread
houses:

1. **Train a new splat on the box** (`splat.py --crop`). We use only photos that show the box,
   start with blobs 1.5 mm apart inside it, and give everything outside a tenth of the weight.
2. **Build the surface from the splat** (`mesh.py --crop`), in 1 mm cells. We use the splat's
   depth instead of the camera's, because the D455 measures little closer than 0.4 m.
3. **Rebuild the splat on that surface** (`polish.py`). We cover the surface with small flat
   blobs 0.7 mm apart, and refine them with the photos plus 150 close-up pictures of the
   surface. This keeps the splat sharp when we move in close.

We get `crop.ply` for measuring and `crop_sharp.ply` for looking.

### 11. Fill the holes (`fill.py`, optional)

The mesh only uses depth up to 3.5 m, because the noise grows with the square of the distance.
In a large house that leaves high walls and far rooms black, so `fill.py` adds rougher surface
there and writes `filled.ply`:

1. First we compare far readings with the mesh, and subtract how much too far they read.
2. Then we fuse depth up to 8 m into 3 cm voxels, where a reading at 6 m counts 1,296 times less
   than one at 1 m. Where the camera read nothing, we use the splat's depth up to 3.5 m.
3. Next the photos vote on every new triangle. It stays only if it fills a hole more than 3 times
   as often as it hides something the camera saw behind it, because fused noise also makes
   surface that isn't there.
4. Finally we color what is left from the photos, and add it to the mesh.

In `house`, seen from 37 photos along the walk that took no part in this, the black
share fell from 18.1% to 3.7%. New surface hides good surface by more than 10 cm in 0.4% of
the view.

### 12. Walk through it and measure (`view.py`)

Finally we walk through the model with the keyboard, and Shift+click two points to measure
between them. **G** switches between the mesh and the splat, but the ruler always uses the mesh.
Because the splat only looks right near the places and directions we filmed, **F** flies along
the filmed path, starting from the filmed spot nearest to us.
For `cloud_clean.ply`, **V** colors each point from blue (many close readings) to red (few or far
ones). That leaves out the error of the path itself, so blue does not mean exact.
A mirror looks like a window into a second room, so we can mark its four corners, and `mesh.py`
then replaces the fake room with a flat panel.

### What this does not do

- It doesn't run live. We record first and process afterwards.
- It doesn't fill in what the camera never saw. Those places stay empty.
- It can't merge two recordings, or notice that something was moved while out of view.
- Its scale has never been checked with a tape measure, so treat lengths as unverified.

## Part 2: What we found

### The camera path is good once we revisit places

"Before" is the path from `vio.py`, and "after" includes `loop.py`.

| Recording | Error when revisiting a place, before | After |
|---|---|---|
| `room2` | 6.4 cm | 1.0 cm |
| `gingerbread_house` | 1.8 cm | 0.5 cm |
| `room1`, hallway pictures | 54 cm | 24 cm |
| `room1`, bedroom painting | 35 cm | 14 cm |

The two `room1` rows are a harder test: we left that place out of the correction, and used it only
to check. The other two rows use matches between the start and the end of the recording, which
`loop.py` may also have used, so they show how well the path fits rather than an independent
accuracy.

### Photos and surfaces have to be lined up together

Tested on `house`, a walk through a whole house, at places seen again at least 10 seconds
later. "Picture" is how far photos kept out of the solve are shifted, "surface" is the gap between
two measurements of the same surface:

| Path | Picture | Surface |
|---|---|---|
| `vio.py` | 33 mm | 19.9 mm |
| `loop.py` | 19 mm | 10.6 mm |
| Corrected while training the splat | 12 mm | 9.2 mm |
| Surfaces alone, from the `loop.py` path | 17 mm | 6.5 mm |
| `align.py`, both together | 9 mm | 7.3 mm |

Surfaces alone win on their own score, while the pictures slide. In `room1`, the picture shift
of the held-back pairs fell from 10.0 to 4.4 mm.

We also hid every match between two visits, to see if the rest of the walk brings them together.
Once it did (18.3 to 10.5 mm) and once it did not (14.2 to 25.6 mm). So a place is only lined up
well if the camera recognizably came back to it.

Flat walls seen on several visits went from 26 to 23 mm thick in the raw depth. Walls seen once are
already about 19 mm thick from the camera's own noise, which only averaging removes: in
`cloud_clean.ply` they are about 10 mm.

Rebuilding everything on the new path helped the mesh, but not the splat. The mesh now sits 14.6 mm
(median) from the camera's depth within 3 m, instead of 17.6 mm. The splat scores the same on 50 photos
kept out of training (25.48 dB both times), because its training already corrected the poses it needs.

### Depth helps the shape, not the picture

We retrained `room2` with one thing switched off at a time (300,000 blobs, 2,000 steps). Picture
match is PSNR on photos kept out of training, and higher is better.

| Change | Picture match | Depth error |
|---|---|---|
| Everything on | 28.1 dB | 13 mm |
| Without depth | 28.1 dB | **44 mm** |
| Without position correction | 27.1 dB | |
| Without brightness correction | 27.3 dB | |
| 100,000 blobs | 27.4 dB | |
| 1,000,000 blobs | 29.9 dB | |

So without depth the pictures look just as good, but the shape is 3 times worse. With the normal
settings, `room2` reaches 32.0 dB and a depth error of 7 mm.

### For small objects, position error is the limit

The splat typically moved the `gingerbread_house` cameras by 5 mm, and the `room1` cameras by
12 mm (medians). In a room that hardly shows. But a candy is about 1 cm wide, so our first
gingerbread model had doubled and smeared candies, even with 1 mm cells. Once we used the
corrected positions, the candies and the roof shingles became readable.

### Sharp color comes from choosing photos, not from more depth

At 1.8 m, one camera pixel covers about 4 mm, so the photos hold much finer detail than 1.5 cm
cells can keep. We compared the normal and `--detail` meshes of `room1` against 87 photos that we
left out:

| | Normal | `--detail` |
|---|---|---|
| Points | 2.5 million | 15.6 million |
| Picture match | 17.4 dB | 20.7 dB |
| Fine detail, compared with the photo | 38% | 88% |
| Depth difference from the camera | 15.9 mm | 15.5 mm |

The color became much sharper, but the shape stayed about the same. Part of the 88% is noise, so
the real gain is somewhat smaller.

### The mesh and the splats are good at different things

We compared the gingerbread models with 31 sharp photos kept out of training:

| Model | Picture match on the filmed path | Up close, off the path |
|---|---|---|
| `crop.ply` (surface) | 22.7 dB | sharp, with small cracks and color streaks |
| `crop_splat.ply` (from photos) | **27.3 dB** | brush strokes and fuzzy edges |
| `crop_sharp.ply` (after `polish.py`) | 25.8 dB | sharp and clean |

We judged the last column by eye, in five close-up views. So use the surface to measure,
`crop_splat.ply` to replay the filmed view, and `crop_sharp.ply` to move in close.

### How we film matters more than how long we train

- **Move slowly, with the lights on.** About half of the `room1` photos have visible motion blur.
  In an early `room2` test, the blurriest third of the photos scored about 2 dB below the sharpest.
- **Stay 0.4–0.6 m from a small object.** Closer than 0.4 m, the D455 measured depth on only about
  40% of the gingerbread houses, against at least 83% at 0.4–0.5 m. About half of that recording
  was too close.
- **Film from low down as well as from all around.** Two gingerbread walls are missing because
  the roofs hid them from above. We had 9 and 6 photos from those sides, but none from low enough.

## Part 3: Problems and how we solved them

These follow the same order as the steps in Part 1.

### Recording

1. **Depth images were up to 1.46 s old.** At startup, the camera software paired new color images
   with old depth. We now wait for 30 good pairs in a row, and skip any pair more than 5 ms apart.
2. **We couldn't read the motion sensor.** Linux allows only root to read it by default. We
   installed Intel's device rules (`99-realsense-libusb.rules`), which is a one-time step.
3. **Depth cut out while the camera sat still.** In our first recording, 78 of 504 keyframes had
   no usable depth. We suspect the camera's auto exposure, but couldn't reproduce it. So
   `record.py` now warns when under 40% of the pixels have depth, and `vio.py` ignores the depth
   in images that are nearly empty (under 5%). That limit used to be 40% as well, but
   `gingerbread_house2` was filmed so close that most images fell below it for 20 s, and
   `vio.py` crashed. With 5% it gets through, and the `room1` path stays exactly the same.

### Camera path

4. **Images alone got lost.** Our first version used only images, and lost 1,185 of 1,510 frames.
   We added the motion sensor, and it then followed the whole recording. (We later recorded over
   this one, so we can't repeat the test.)
5. **The motion sensor's clock was off by 9 ms.** We found this by comparing its turning with the
   turning seen in the images, and `vio.py` now corrects for it.
6. **Gravity read 9.55 instead of 9.81 m/s².** The accelerometer isn't calibrated. Since the
   camera starts still, we take the difference as its starting error, and keep refining that.
7. **Walls appeared twice in `room1`.** This was drift of about 0.7 m, and `loop.py` fixed it by
   recognizing the places we passed twice.

### Moving objects

8. **The network missed a sliding chair.** We pasted a moving chair into `room2` as a test. The
   network missed it in most frames, and following points on the object missed it completely. We
   switched to checking for things in space that was empty. That caught the chair in 135 of 143
   keyframes, and cut the stray points it left in the mesh from 4,000 to 289.
9. **Then still things looked like they moved.** The new check raised an alarm in 778 of the 2,471
   `room1` keyframes, because small position and lens errors made walls seem to shift. We now
   correct for the lens, and line up the two views before deciding. That left 14 keyframes, with
   things such as a mirror reflection and a ceiling fan blade.

### Mesh

10. **The mesh came out empty.** The older fusion class in Open3D 0.20 returns nothing, even for
    one image. We use the newer `VoxelBlockGrid`, which also runs on the GPU.
11. **A whole house didn't fit in GPU memory.** Extracting the surface takes several times more
    memory than building it, so we do that last part in main memory. `room1` still needs about
    6.5 GB of the 8 GB, so close the viewer first.
12. **Smaller cells crashed.** On the CPU, 6 mm cells ran for almost 8 minutes and then crashed. So
    `--detail` builds 12 mm cells on the GPU and then splits every triangle, since only the color
    needs the extra points. This took 74 s.
13. **Picking the best photos left patches and seams.** Neighboring points took their color from
    photos with different brightness. We now even out the brightness first, and let each photo fade
    out near its edges instead of stopping suddenly.
14. **Mirrors added a second room.** In a test copy, marking one mirror cut the fake points behind
    it from 5,633 to 130. We haven't marked the mirrors in the real `room1` yet.

### Splat

15. **Long training slowly erased the house.** The error rose from 0.12 to over 0.19. Training
    always pulls blobs to be fewer and smaller, and that pull also reached the rooms that the
    current photo didn't show. We now update only the blobs in view, and only the settings of the
    photo in use. Together with blur fitting and longer training, this improved `room1`:

    | `room1`, 87 photos kept out | Before | After |
    |---|---|---|
    | Picture match | 23.2 dB | 24.5 dB |
    | Fine detail, compared with the photo | 17% | 47% |
    | Depth error | 7.2 cm | 2.6 cm |

    It isn't better everywhere: 22 of the 87 photos score lower than before.
16. **Training was slow and the viewer used too much memory.** Two choices made the training math
    slow: selecting pixels by index, and gsplat's memory-saving mode. Changing both in training
    cut a step from 126 to 37 ms. The viewer keeps the memory-saving mode, which cut it from 6.1
    to 1.3 GB.

17. **The splat looked too dark in the viewer.** Open3D changes the brightness of background images,
    and we draw the splat as one. `view.py` now cancels that change first.

### Gingerbread houses

18. **The houses came out coarse.** The first splat covered the whole kitchen, so its blobs started
    2.6 cm apart, which is wider than a candy. We therefore added `--crop`, to spend the detail on
    one box.
19. **Two walls are empty.** The camera never saw them, so no processing can bring them back. We
    first thought we had filmed the houses from all around, because we had checked the directions
    but not the height. This is **not solved** and needs a new recording (see below).
20. **Up close, the splat was softer than the surface.** We first blamed blurry photos, but that
    was wrong: along the filmed path the splat actually beat the surface (27.3 against 22.7 dB).
    The real cause was long, loose blobs, about 2.3 mm each. They blend into a sharp picture from
    where we filmed, but look like brush strokes from elsewhere. It took several tries to fix:

    | What we tried | Picture match | What was still wrong |
    |---|---|---|
    | Start from the surface points | 25.7 dB | dark cracks |
    | Split long blobs, add close-up pictures | 27.9 dB | feathery edges |
    | Count the close-ups much more | 27.0 dB | matched the photos worse, so we went back |
    | Start on the surface, random background | 26.2 dB | dark specks |
    | Also hold blobs to their starting color | 25.2 dB | gaps, like a screen door |
    | Also set a minimum size, and hold more loosely | **25.8 dB** | clean, so this became `polish.py` |

    The second try scored best of these but still looked feathery. That is why we chose by looking at
    close-ups as well as by the score, which only measures the filmed path.

### Whole house

21. **Surfaces alone slid along a corridor.** The path moved by up to 9 cm, although the surfaces fit
    better than before. We added the photo comparison, and count a surface direction only if at least
    4% of the surface faces it.
22. **Our first way to score the path was too rough.** Corner matches are off by about 17 mm
    themselves, so they couldn't show an improvement of a few millimeters. We now hold back 15% of
    the photo pairs, and score the path on those.
23. **Filling holes also added walls that don't exist.** Far depth is noisy, and noise from many
    images can add up to a surface. The photos now vote, and a piece stays only if it fills a hole
    more than 3 times as often as it hides something real.
24. **A better path no longer matched the splat.** The splat keeps the path it was trained on, so a
    mesh on the new path would sit beside it. `mesh.py --detail` and `fill.py` therefore follow the
    splat's path, and after `align.py` we train the splat again.
25. **The splat looked rough in the viewer, but fine in a video.** The video followed the filmed path,
    and in the viewer we had walked away from it. **F** now flies along the filmed path.

## What is still open

- **Scale:** measure a door or cabinet with a tape, and compare it with the ruler in `view.py`.
- **Moving objects:** the filter caught real people, but for other things we have only tested the
  pasted chair. We need a recording where someone slides a real chair or carries a box.
- **The missing walls:** record the houses again in one take, without moving them. Do one slow loop
  at roof-edge height and a second one looking down at about 45°, both from 0.4–0.6 m away.
- **Blur:** a short, fixed exposure in `record.py` should help, but dim rooms would look noisier.
- **Tests:** the project has no automated tests. `evaluate.py` and `splat.py` print their own
  scores, but the other comparisons came from one-off scripts that we didn't keep.
