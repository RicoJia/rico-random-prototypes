"""Train a Gaussian splat from a recording: a 3D model that renders like a photo.

Starts from the measured depth and the camera path, so run vio.py, loop.py and align.py
first. Training also corrects each camera pose slightly, fits each image's brightness,
because the camera sets its own exposure, and blurs each rendering the way the moving
camera blurred the photo, so the blur stays out of the model. Writes splat.ply, the common
3DGS format, splat_views.npz with the corrected poses, and splat_check.jpg: views kept
out of training, real on the left and rendered on the right.
"""

import argparse
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import MCMCStrategy, export_splats, rasterization
from gsplat.optimizers import SelectiveAdam

import recording

HOLD_OUT_STEP = 8  # every 8th image is kept for scoring
START_SPACING_M = 0.015  # between starting Gaussians, at least
CROP_START_SPACING_M = 0.0015  # the same, inside --crop
OUTSIDE_WEIGHT = 0.1  # weight of the pixels that do not show the --crop box
MAX_DEPTH_M = 5.0
SH_DEGREE = 2  # how much color may change with viewing angle
DEPTH_WEIGHT = 0.2
SSIM_WEIGHT = 0.2
POSE_RATE = 1e-3
EXPOSURE_RATE = 1e-2
SHUTTER_RATE = 0.05
PASSES = 30  # times each training image is used, at least
START_SHUTTER_S = 0.008  # first guess; fitted for each image
BLUR_SAMPLES = 5
DEVICE = "cuda"


class Views:
    """The sharpest image of every few keyframes, without lens distortion. They stay in
    main memory, which leaves the GPU's for Gaussians.

    With crop (center and size of a box), only images that show the box are used, and they
    start from the poses of an earlier run without it. Images from the first `skip` seconds
    are left out."""

    def __init__(self, folder, count, filter_moving=False, crop=None, skip=0):
        times, poses = recording.read_trajectory(recording.best_trajectory(folder))
        frames = recording.Recording(folder, times, filter_moving)
        self.size, K = frames.camera.size, frames.camera.K
        self.start = poses
        usable = np.flatnonzero(times - times[0] >= skip)
        if crop:
            poses = recording.SplatViews(folder / "splat_views.npz").correct(times, poses)
            x, y, z = np.einsum("kji,kj->ki", poses[:, :3, :3], crop[:3] - poses[:, :3, 3]).T
            u, v = x / z * K[0, 0], y / z * K[1, 1]
            shown = (z > 0.1) & (abs(u) < self.size[0] / 2) & (abs(v) < self.size[1] / 2)
            usable = usable[shown[usable]]
        inside_photo = cv2.remap(np.ones(self.size[::-1], np.uint8), *frames.maps,
                                 cv2.INTER_NEAREST) > 0

        def measure_sharpness(k):
            gray = cv2.imread(str(folder / frames.image_paths[k][0]),
                              cv2.IMREAD_REDUCED_GRAYSCALE_2)
            return cv2.Laplacian(gray, cv2.CV_64F).var()

        def load(k):
            depth = frames.still_depth(k)
            missing_nearby = cv2.erode(depth, np.ones((5, 5), np.uint8)) <= 0
            edges = recording.object_edges(depth, side_px=5)
            depth[missing_nearby | edges | (depth > MAX_DEPTH_M)] = 0
            return frames.photo(k), depth, inside_photo & ~frames.moving_pixels(k)

        with ThreadPoolExecutor(8) as pool:
            sharpness = np.array(list(pool.map(measure_sharpness, range(len(times)))))
            groups = np.array_split(usable, min(count, len(usable)))
            self.chosen = [int(group[np.argmax(sharpness[group])]) for group in groups]
            color, depth, use = zip(*pool.map(load, self.chosen))
        self.sharpness = sharpness[self.chosen]
        self.times = times[self.chosen]
        self.start = self.start[self.chosen]
        self.color, self.depth, self.use = (
            torch.from_numpy(np.stack(v)).pin_memory() for v in (color, depth, use))
        self.distance = float(np.median(self.depth[self.depth > 0][::1000]))
        speeds = recording.camera_speeds(times, poses)[self.chosen]
        self.speeds = torch.from_numpy(speeds).float().to(DEVICE)
        self.poses = torch.from_numpy(poses[self.chosen]).float().to(DEVICE)
        self.K = torch.from_numpy(K).float().to(DEVICE)
        index = np.arange(len(self.chosen))
        held = index % HOLD_OUT_STEP == HOLD_OUT_STEP // 2
        self.train, self.test = index[~held], index[held]
        width, height = self.size
        y, x = torch.meshgrid(torch.arange(height, device=DEVICE),
                              torch.arange(width, device=DEVICE), indexing="ij")
        self.rays = torch.stack([(x - self.K[0, 2]) / self.K[0, 0],
                                 (y - self.K[1, 2]) / self.K[1, 1],
                                 torch.ones_like(x)], -1).float()
        self.crop = crop and torch.tensor(crop, device=DEVICE).float()
        if crop:
            near = [self.depth[i][self.in_box(self.world(i)).cpu()] for i in range(len(index))]
            self.distance = float(torch.cat(near).median())

    def world(self, i):
        """World position of every pixel's measured depth."""
        pose = self.poses[i]
        return (self.rays * self.depth[i].to(DEVICE)[..., None]) @ pose[:3, :3].T + pose[:3, 3]

    def in_box(self, points):
        return ((points - self.crop[:3]).abs() < self.crop[3] / 2).all(-1)

    def shows_box(self, i):
        """Pixels whose line of sight passes through the box, as 0 or 1."""
        rays = self.rays @ self.poses[i, :3, :3].T
        middle, half = self.crop[:3] - self.poses[i, :3, 3], self.crop[3] / 2
        a, b = (middle - half) / rays, (middle + half) / rays
        enter, leave = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
        return ((leave > enter) & (leave > 0)).float()[..., None]

    def get(self, i):
        """Color from 0 to 1, depth, and usable pixels of one image, on the GPU."""
        color, depth, use = (v[i].to(DEVICE, non_blocking=True)
                             for v in (self.color, self.depth, self.use))
        return color / 255 * use[..., None], depth, use[..., None]

    def points(self, spacing_m, inside=None):
        """Colored world points from the training depth, one per voxel. With --crop, those
        inside or outside the box."""
        points, colors = torch.empty(0, 3, device=DEVICE), torch.empty(0, 3, device=DEVICE)
        for i in self.train:
            color, z, _ = self.get(i)
            color, z = color[::2, ::2], z[::2, ::2]
            ok = z > 0
            world = self.world(i)[::2, ::2]
            if inside is not None:
                ok &= self.in_box(world) == inside
            points = torch.cat([points, world[ok]])
            colors = torch.cat([colors, color[ok]])
            if not len(points):
                continue
            cell = torch.floor(points / spacing_m).long()
            cell -= cell.min(0).values
            size = cell.max(0).values + 1
            key = (cell[:, 0] * size[1] + cell[:, 1]) * size[2] + cell[:, 2]
            _, inverse, number = torch.unique(key, return_inverse=True, return_counts=True)
            first = torch.empty_like(number).scatter_(
                0, inverse.flip(0), torch.arange(len(key), device=DEVICE).flip(0))
            points, colors = points[first], colors[first]
        return points, colors


def ssim(a, b):
    """Structural similarity map of two 1x3xHxW images."""
    x = torch.arange(11, device=a.device) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()

    def blur(v):
        v = F.conv2d(v, g.view(1, 1, 1, -1).expand(3, 1, 1, 11), padding=(0, 5), groups=3)
        return F.conv2d(v, g.view(1, 1, -1, 1).expand(3, 1, 11, 1), padding=(5, 0), groups=3)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    return ((2 * ma * mb + 0.01 ** 2) * (2 * cov + 0.03 ** 2)
            / ((ma ** 2 + mb ** 2 + 0.01 ** 2) * (va + vb + 0.03 ** 2)))


def move_poses(poses, change):
    """Apply small rotations and translations, in the camera's own frame."""
    x, y, z = change[:, :3].unbind(-1)
    o = torch.zeros_like(x)
    skew = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(-1, 3, 3)
    step = torch.eye(4, device=change.device).repeat(len(change), 1, 1)
    step = torch.cat([torch.cat([torch.linalg.matrix_exp(skew), change[:, 3:, None]], -1),
                      step[:, 3:]], 1)
    return poses @ step


def smear(image, depth, K, speed, shutter):
    """Blur an HxWx3 rendering by the camera's motion while the shutter was open."""
    height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height, device=DEVICE),
                          torch.arange(width, device=DEVICE), indexing="ij")
    a, b = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
    wx, wy, wz, vx, vy, vz = speed
    near = 1 / depth.detach().clamp(min=0.3)
    # How fast each pixel's surface moves across the image, in pixels per second.
    flow = torch.stack([(a * b * wx - (1 + a * a) * wy + b * wz + (a * vz - vx) * near) * K[0, 0],
                        ((1 + b * b) * wx - a * b * wy - a * wz + (b * vz - vy) * near) * K[1, 1]],
                       -1)
    size = torch.tensor([width, height], device=DEVICE)
    at = torch.stack([x, y], -1) + 0.5
    when = torch.linspace(-0.5, 0.5, BLUR_SAMPLES, device=DEVICE).view(-1, 1, 1, 1)
    grid = (at + when * shutter * flow) / size * 2 - 1
    copies = F.grid_sample(image.permute(2, 0, 1).expand(BLUR_SAMPLES, -1, -1, -1), grid,
                           padding_mode="border", align_corners=False)
    return copies.mean(0).permute(1, 2, 0)


class Splat:
    def __init__(self, points, colors, spacing_m):
        n = len(points)
        sh = torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3, device=DEVICE)
        self.params = torch.nn.ParameterDict({
            "means": points,
            "scales": torch.log(torch.ones(n, 3, device=DEVICE) * spacing_m * 0.6),
            "quats": F.normalize(torch.randn(n, 4, device=DEVICE), dim=-1),
            "opacities": torch.full((n,), 0.0, device=DEVICE),  # sigmoid(0) = 0.5
            "sh0": ((colors - 0.5) / 0.28209479)[:, None],
            "shN": sh,
        }).to(DEVICE)

    def render(self, poses, K, size, degree=SH_DEGREE):
        params = self.params
        images, alpha, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            torch.cat([params["sh0"], params["shN"]], 1), torch.linalg.inv(poses),
            K.expand(len(poses), 3, 3), *size, sh_degree=degree, render_mode="RGB+ED",
            near_plane=0.05,
            # Packed needs far less memory, but its gradient is 3x slower here.
            packed=not torch.is_grad_enabled())
        return images[..., :3], images[..., 3], alpha[..., 0], info

    @classmethod
    def load(cls, path):
        """Read a splat.ply written by save()."""
        with open(path, "rb") as f:
            names, count = [], 0
            while (line := f.readline().decode().strip()) != "end_header":
                if line.startswith("element vertex"):
                    count = int(line.split()[-1])
                elif line.startswith("property float"):
                    names.append(line.split()[-1])
            data = np.frombuffer(f.read(count * len(names) * 4), "<f4").reshape(count, -1)
        data = torch.from_numpy(data.copy()).to(DEVICE)
        column = {name: data[:, i] for i, name in enumerate(names)}

        def pick(prefix, number):
            return torch.stack([column[f"{prefix}{i}"] for i in range(number)], 1)

        splat = cls.__new__(cls)
        rest = (SH_DEGREE + 1) ** 2 - 1
        splat.params = {
            "means": torch.stack([column[c] for c in "xyz"], 1),
            "scales": pick("scale_", 3), "quats": pick("rot_", 4),
            "opacities": column["opacity"], "sh0": pick("f_dc_", 3)[:, None],
            "shN": pick("f_rest_", 3 * rest).reshape(count, 3, rest).transpose(1, 2)}
        return splat

    def save(self, path):
        params = self.params
        export_splats(*(params[name] for name in ("means", "scales", "quats", "opacities", "sh0",
                                                  "shN")), format="ply", save_to=str(path))


class SplatDepth:
    """Depth of a splat from any camera, where the splat is solid."""

    def __init__(self, path, K, width, height):
        if not path.exists():
            raise SystemExit(f"{path} does not exist; run splat.py first")
        self.splat = Splat.load(path)
        self.K, self.size = torch.from_numpy(K).float().to(DEVICE), (width, height)
        self.lock = threading.Lock()

    @torch.no_grad()
    def depth(self, pose):
        with self.lock:
            pose = torch.from_numpy(pose).float().to(DEVICE)
            _, depth, alpha, _ = self.splat.render(pose[None], self.K, self.size)
            depth = (depth[0] * (alpha[0] > 0.95)).cpu().numpy()
        depth[recording.object_edges(depth)] = 0
        return depth


def corrected(image, exposure):
    """Apply an image's fitted brightness: gain and offset per color channel."""
    return image * torch.exp(exposure[:3]) + exposure[3:]


def train(views, steps, max_gaussians, depth_weight=DEPTH_WEIGHT, pose_rate=POSE_RATE,
          fit_exposure=True, blur=True, log=partial(print, flush=True)):
    torch.manual_seed(0)
    spacing_m = START_SPACING_M
    focus = views.crop is not None
    room = max_gaussians * (0.3 if focus else 0.8)
    points, colors = views.points(spacing_m, False if focus else None)
    while len(points) > room:  # a large space starts coarser
        spacing_m *= 1.2
        points, colors = views.points(spacing_m, False if focus else None)
    log(f"starting from {len(points)} Gaussians, {spacing_m * 100:.1f} cm apart")
    if focus:
        fine, fine_colors = views.points(CROP_START_SPACING_M, True)
        log(f"and {len(fine)} in the box, {CROP_START_SPACING_M * 100:.2f} cm apart")
        spacing_m = torch.cat([
            torch.full((len(group), 1), group_spacing_m, device=DEVICE)
            for group, group_spacing_m in ((points, spacing_m), (fine, CROP_START_SPACING_M))])
        points, colors = torch.cat([points, fine]), torch.cat([colors, fine_colors])
    splat = Splat(points, colors, spacing_m)
    params = splat.params
    # Steps follow the viewing distance, not the size of the space: a house needs the same
    # precision as a room. The strategy's random jitter follows this rate too.
    rates = {"means": 1.6e-4 * views.distance, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
             "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    # Only Gaussians in view are updated. Otherwise the pull toward fewer and smaller ones,
    # at the end of the loss, slowly erases every room the camera isn't looking at.
    optimizers = {k: SelectiveAdam([{"params": [params[k]], "lr": rate}], eps=1e-15,
                                   betas=(0.9, 0.999)) for k, rate in rates.items()}
    fade = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1 / steps))
    strategy = MCMCStrategy(cap_max=max_gaussians, refine_start_iter=300,
                            refine_stop_iter=steps * 3 // 4)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    # Only the image just used is updated. Plain Adam would keep moving the others, and
    # with hundreds of images each one's rare turn becomes a wild jump.
    count = len(views.poses)
    change = torch.zeros(count, 6, device=DEVICE, requires_grad=True)
    exposure = torch.zeros(count, 6, device=DEVICE, requires_grad=True)
    shutter = torch.full((count, 1), math.log(START_SHUTTER_S), device=DEVICE, requires_grad=True)
    per_image = torch.optim.SparseAdam([{"params": [change], "lr": pose_rate},
                                        {"params": [shutter], "lr": SHUTTER_RATE},
                                        {"params": [exposure], "lr": EXPOSURE_RATE}])
    fade_image = torch.optim.lr_scheduler.ExponentialLR(per_image, 0.05 ** (1 / steps))

    order = []
    total = 0.0
    for step in range(steps):
        if not order:
            order = list(np.random.default_rng(step).permutation(views.train))
        i = int(order.pop())
        row = torch.tensor([i], device=DEVICE)
        moved, light, opened = (F.embedding(row, v, sparse=True)
                                for v in (change, exposure, shutter))
        if not fit_exposure:
            light = light * 0
        poses = move_poses(views.poses[i:i + 1], moved)
        image, depth, _, info = splat.render(poses, views.K, views.size,
                                             min(SH_DEGREE, step // 1000))
        real, measured, use = views.get(i)
        image = image[0]
        if blur:
            image = smear(image, depth[0], views.K, views.speeds[i], torch.exp(opened[0]))
        image = corrected(image, light[0]) * use
        error = (1 - SSIM_WEIGHT) * (image - real).abs()
        error = error + SSIM_WEIGHT * (1 - ssim(image.permute(2, 0, 1)[None],
                                                real.permute(2, 0, 1)[None])[0].permute(1, 2, 0))
        if focus:
            error = error * (OUTSIDE_WEIGHT + (1 - OUTSIDE_WEIGHT) * views.shows_box(i))
        loss = error.mean()
        if depth_weight:
            known = measured > 0
            # Depth noise grows with the square of the distance. Masked by multiplying:
            # the gradient of boolean indexing is very slow on the GPU.
            error = (depth[0] - measured).abs() / measured.clamp(min=1) ** 2 * known
            loss = loss + depth_weight * error.clamp(max=0.5).sum() / known.sum().clamp(min=1)
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean()
        loss = loss + 0.01 * torch.exp(params["scales"]).mean()
        total += loss.detach()
        loss.backward()
        in_view = (info["radii"][0] > 0).all(-1)
        for optimizer in optimizers.values():
            optimizer.step(in_view)
            optimizer.zero_grad(set_to_none=True)
        per_image.step()
        per_image.zero_grad(set_to_none=True)
        rate = optimizers["means"].param_groups[0]["lr"]
        fade.step()
        fade_image.step()
        strategy.step_post_backward(params, optimizers, state, step, info, lr=rate)
        if (step + 1) % 1000 == 0:
            log(f"step {step + 1}: mean loss {total / 1000:.4f}, {len(params['means'])} Gaussians")
            total = 0.0
    return splat, change.detach(), exposure.detach(), torch.exp(shutter.detach()[:, 0])


def fit_view(splat, views, i, steps, width=None, change=None, exposure=None):
    """Fit one image's pose, brightness and blur to a finished splat, using its first
    `width` columns. Returns the camera's (change, exposure, shutter)."""
    change = torch.zeros(1, 6, device=DEVICE) if change is None else change.clone()
    exposure = torch.zeros(6, device=DEVICE) if exposure is None else exposure.clone()
    shutter = torch.tensor(math.log(START_SHUTTER_S), device=DEVICE)
    for value in (change, exposure, shutter):
        value.requires_grad_()
    fit = torch.optim.Adam([{"params": [change], "lr": 1e-3},
                            {"params": [shutter], "lr": 5e-2},
                            {"params": [exposure], "lr": 1e-2}])
    real, _, use = views.get(i)
    for _ in range(steps):
        image, depth, _, _ = splat.render(move_poses(views.poses[i:i + 1], change),
                                          views.K, views.size)
        image = smear(image[0], depth[0], views.K, views.speeds[i], torch.exp(shutter))
        image = corrected(image, exposure).clamp(0, 1) * use
        (image - real)[:, :width].abs().mean().backward()
        fit.step()
        fit.zero_grad()
    return change.detach(), exposure.detach(), torch.exp(shutter.detach())


@torch.no_grad()
def score(splat, views, steps=40):
    """Render the held-out views. Pose, brightness and blur are fitted on the left half of
    each image and the scores come from the right half only. The returned pictures are
    without the blur, so they can look sharper than the photo."""
    for value in splat.params.values():
        value.requires_grad_(False)
    results, pairs = [], []
    half = views.size[0] // 2
    for i in views.test:
        with torch.enable_grad():
            change, exposure, shutter = fit_view(splat, views, i, steps, half)
        real, measured, use = views.get(i)
        if views.crop is not None:
            use = use * views.shows_box(i)
            measured = measured * views.in_box(views.world(i))
        image, depth, _, _ = splat.render(move_poses(views.poses[i:i + 1], change),
                                          views.K, views.size)
        crisp = corrected(image[0], exposure).clamp(0, 1) * use
        image = smear(image[0], depth[0], views.K, views.speeds[i], shutter)
        image = corrected(image, exposure).clamp(0, 1) * use
        valid = use[:, half:, 0] > 0
        if not valid.any():
            continue
        real = real * (use > 0)
        psnr = -10 * torch.log10(((image - real)[:, half:][valid] ** 2).mean())
        alike = ssim(image.permute(2, 0, 1)[None], real.permute(2, 0, 1)[None])
        alike = alike[0, :, :, half:].mean(0)[valid].mean()
        off = (depth[0] - measured).abs()[measured > 0]
        off = off.median() if len(off) else torch.tensor(math.nan)
        results.append((psnr.item(), alike.item(), off.item()))
        pairs.append(torch.cat([real, crisp], 1).mul(255).byte().cpu().numpy())
    return np.array(results), pairs


def save_views(path, views, used, change, exposure, shutter, **more):
    """Save what was learned about the images in `used`: pose, brightness, shutter time."""
    poses = move_poses(views.poses[used], change[used]).cpu().numpy().astype(float)
    steps = np.linalg.inv(views.start[used]) @ poses  # from the trajectory's poses
    total = [np.append(cv2.Rodrigues(s[:3, :3])[0], s[:3, 3]) for s in steps]
    np.savez(path, times=views.times[used], poses=poses, change=np.array(total),
             exposure=exposure[used].cpu().numpy(),
             shutter=shutter[used].cpu().numpy(), **more)


def main():
    parser = argparse.ArgumentParser(description="Train a Gaussian splat from a recording")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--steps", type=int,
                        help=f"default: {PASSES} per training image, at least 7000")
    parser.add_argument("--images", type=int, default=300, help="how many images to use")
    parser.add_argument("--max-gaussians", type=int, default=1_000_000)
    parser.add_argument("--filter-moving", action="store_true",
                        help="ignore moving objects found by objects.py")
    parser.add_argument("--start", type=float, default=0, metavar="SECONDS",
                        help="skip the photos before this, if their camera poses are off; "
                             "mesh.py --detail then skips them too")
    parser.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "Z", "SIZE"),
                        help="after a run without it: spend the detail on a box of SIZE "
                             "meters around a point; writes crop_splat.ply, crop_views.npz")
    args = parser.parse_args()
    prefix = "crop_" if args.crop else ""
    out = args.sequence / f"{prefix}splat.ply"

    start = time.time()
    views = Views(args.sequence, args.images, args.filter_moving, args.crop, args.start)
    print(f"{len(views.train)} training images, {len(views.test)} held out")
    steps = args.steps or max(7000, PASSES * len(views.train))
    splat, *fitted = train(views, steps, args.max_gaussians)
    more = {"skip": args.start}
    if args.crop:
        more |= {"crop": args.crop, "images": args.images}
    save_views(args.sequence / f"{prefix or 'splat_'}views.npz", views, views.train, *fitted,
               **more)
    results, pairs = score(splat, views)
    psnr, alike, off = np.nanmedian(results, axis=0)
    print(f"held-out views, median: PSNR {psnr:.1f} dB, SSIM {alike:.3f}, "
          f"depth error {off * 100:.1f} cm")
    if args.crop:
        keep = views.in_box(splat.params["means"])
        splat.params = {k: v[keep] for k, v in splat.params.items()}
        print(f"{len(splat.params['means'])} Gaussians in the box")
    splat.save(out)
    shown = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 6).astype(int)]
    rows = [np.hstack(shown[i:i + 2]) for i in (0, 2, 4)]
    cv2.imwrite(str(args.sequence / f"{prefix}splat_check.jpg"),
                cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print(f"wrote {out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
