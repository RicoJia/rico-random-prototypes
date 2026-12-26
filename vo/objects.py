"""Find moving objects, so vio.py and mesh.py can leave them out.

Something is moving if it sits where the camera saw empty space a few seconds
earlier or later. Only nearby moments are compared, so drift barely matters, and
the object needs neither texture nor a known category. RF-DETR also outlines
known objects: one that is mostly moving is removed whole, in every keyframe it
was followed through, and people and animals are always removed.

Reads trajectory.txt, so run vio.py first. Writes to objects/ in the sequence:
    moving/<t>.png   pixels to ignore
    labels/<t>.png   outlined objects: track id + 1 per pixel, 0 for none
    tracks.json      class, times, and motion of each outlined object
Then rerun vio.py and mesh.py with --filter-moving.
"""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import recording

ALWAYS_MOVING = {"person", "cat", "dog", "bird", "horse"}
MIN_SCORE = 0.4
IMAGES_PER_BATCH = 8
MIN_LINK_OVERLAP = 0.3  # mask overlap that links an outline to a track
MAX_LINK_GAP_KEYFRAMES = 5  # a track survives without being seen
LINK_SHRINK = 4  # link on masks shrunk by this much, for speed

COMPARED_OFFSETS = (-30, -20, -10, -5, 5, 10, 20, 30)  # keyframes to compare with, up to 3 s away
PIXEL_STEP = 2  # compare every 2nd pixel
MAX_DEPTH_M = 4.0
MIN_GAP_M = 0.06  # empty space behind a point that count as motion, up close
GAP_PER_DEPTH2 = 0.015  # extra per square meter of depth, for depth noise
MIN_VOTES = 2  # comparisons that must agree
MAX_SPREAD_PIXELS = 12  # compared pixels a moving region may spread, stopping at depth edges
ALIGN_POINT_COUNT = 1500
MIN_MOVING_REGION_PIXELS = 300  # compared pixels; smaller specks are noise
MIN_MOVING_SHARE = 0.3  # of an outlined object's pixels
MIN_MOVING_KEYFRAMES = 3


def detect(folder, files):
    """Yield (class names, scores, masks) for each image, best score first."""
    try:
        import rfdetr
        import torch
        from rfdetr.assets.coco_classes import COCO_CLASSES
    except ImportError:
        raise SystemExit("Install the object model first: pip install -r requirements-objects.txt")
    model = rfdetr.RFDETRSegLarge()
    if torch.cuda.is_available():  # half precision takes about half the time
        model = model.inference(compile=False, batch_size=IMAGES_PER_BATCH, dtype=torch.float16)

    def load(start):
        return [cv2.cvtColor(cv2.imread(str(folder / rgb)), cv2.COLOR_BGR2RGB)
                for rgb, _ in files[start:start + IMAGES_PER_BATCH]]

    starts = range(0, len(files), IMAGES_PER_BATCH)
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(load, start) for start in starts[:4]]
        for n in range(len(starts)):
            images = waiting.pop(0).result()
            if n + 4 < len(starts):
                waiting.append(pool.submit(load, starts[n + 4]))
            results = model.predict(images, threshold=MIN_SCORE)
            for found in results if isinstance(results, list) else [results]:
                order = np.argsort(-found.confidence)
                masks = [] if found.mask is None else [found.mask[i].astype(bool) for i in order]
                yield ([COCO_CLASSES[int(found.class_id[i])] for i in order],
                       [float(found.confidence[i]) for i in order], masks)


class Linker:
    """Joins outlines of the same class that overlap from one keyframe to the next,
    after shifting the old outline by how the camera turned in between."""

    def __init__(self, K, poses):
        shrink = np.diag([1 / LINK_SHRINK, 1 / LINK_SHRINK, 1])
        self.K = shrink @ K
        self.poses = poses
        self.tracks = []
        self.live = {}  # track id -> (keyframe, small mask) when last seen

    def expected(self, k, seen, mask):
        """Where a mask seen in one keyframe should appear in keyframe k."""
        turn = self.poses[k][:3, :3].T @ self.poses[seen][:3, :3]
        H = self.K @ turn @ np.linalg.inv(self.K)
        return cv2.warpPerspective(mask, H, mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0

    def add(self, k, names, scores, masks):
        """Return a label image: track id + 1 per pixel."""
        self.live = {i: v for i, v in self.live.items() if k - v[0] <= MAX_LINK_GAP_KEYFRAMES}
        expected = {i: self.expected(k, *v) for i, v in self.live.items()}
        small = [mask[::LINK_SHRINK, ::LINK_SHRINK] for mask in masks]
        options = []
        for n, mask in enumerate(small):
            for i, last in expected.items():
                if self.tracks[i]["class"] == names[n]:
                    overlap = np.count_nonzero(mask & last) / max(np.count_nonzero(mask | last), 1)
                    if overlap > MIN_LINK_OVERLAP:
                        options.append((overlap, n, i))
        chosen = {}
        for _, n, i in sorted(options, reverse=True):
            if n not in chosen and i not in chosen.values():
                chosen[n] = i

        labels = np.zeros(masks[0].shape, np.uint16) if masks else None
        for n, mask in enumerate(masks):
            if n not in chosen:
                chosen[n] = len(self.tracks)
                self.tracks.append({"class": names[n], "score": 0, "keyframes": []})
            track = self.tracks[chosen[n]]
            track["score"] = max(track["score"], round(scores[n], 3))
            track["keyframes"].append(k)
            self.live[chosen[n]] = (k, small[n].astype(np.uint8))
            labels[mask & (labels == 0)] = chosen[n] + 1  # the best score wins overlaps
        return labels


class View:
    """One keyframe's depth: raw, as measured, and ideal, with lens distortion removed."""

    def __init__(self, raw, maps):
        kernel = np.ones((9, 9), np.uint8)
        self.raw = raw[::PIXEL_STEP, ::PIXEL_STEP]
        self.raw_nearest = cv2.erode(raw, kernel)[::PIXEL_STEP, ::PIXEL_STEP]
        ideal = cv2.remap(raw, *maps, cv2.INTER_NEAREST)
        self.ideal = ideal[::PIXEL_STEP, ::PIXEL_STEP]
        # The nearest depth around each pixel, or 0 if any is missing.
        self.ideal_nearest = cv2.erode(ideal, kernel)[::PIXEL_STEP, ::PIXEL_STEP]


class Motion:
    """Finds pixels lying in space that was seen empty a few seconds away."""

    def __init__(self, folder, camera, files, poses):
        self.folder, self.files, self.poses = folder, files, poses
        self.scale = camera.depth_scale
        self.maps = camera.undistortion_maps()
        self.K = camera.K / PIXEL_STEP
        self.K[2, 2] = 1
        width, height = camera.size
        x, y = np.meshgrid(np.arange(0, width, PIXEL_STEP), np.arange(0, height, PIXEL_STEP))
        ideal = camera.undistort(np.column_stack([x.ravel(), y.ravel()]).astype(np.float64))
        self.rays = np.column_stack([(ideal[:, 0] - camera.K[0, 2]) / camera.K[0, 0],
                                     (ideal[:, 1] - camera.K[1, 2]) / camera.K[1, 1],
                                     np.ones(len(ideal))])
        self.shape = x.shape

    def view(self, k):
        depth = cv2.imread(str(self.folder / self.files[k][1]), cv2.IMREAD_UNCHANGED)
        return View(depth.astype(np.float32) * self.scale, self.maps)

    def project(self, points, view_to_other, margin=0):
        """Points in the other camera, their pixels there, and which land in its image."""
        local = points @ view_to_other[:3, :3].T + view_to_other[:3, 3]
        front = local[:, 2] > 0.3
        depth = np.where(front, local[:, 2], 1)
        col = np.round(local[:, 0] / depth * self.K[0, 0] + self.K[0, 2]).astype(int)
        row = np.round(local[:, 1] / depth * self.K[1, 1] + self.K[1, 2]).astype(int)
        seen = front & (col >= margin) & (row >= margin)
        seen &= (col < self.shape[1] - margin) & (row < self.shape[0] - margin)
        return local[seen], col[seen], row[seen], seen

    def align(self, points, other, view_to_other):
        """Refine view_to_other so the points lie on the other view's surfaces. Robust, so a
        moving object doesn't pull it."""
        points = points[::max(1, len(points) // ALIGN_POINT_COUNT)]
        depth = other.ideal
        side = 3

        def lift(col, row):
            point_depth = depth[row, col]
            return np.column_stack([(col - self.K[0, 2]) / self.K[0, 0] * point_depth,
                                    (row - self.K[1, 2]) / self.K[1, 1] * point_depth, point_depth])

        for reach in (0.3, 0.3, 0.3, 0.12, 0.12, 0.12, 0.12):
            local, col, row, _ = self.project(points, view_to_other, side)
            near = (depth[row, col] > 0) & (np.abs(depth[row, col] - local[:, 2]) < reach)
            local, col, row = local[near], col[near], row[near]
            across = [lift(col + side, row), lift(col - side, row)]
            down = [lift(col, row + side), lift(col, row - side)]
            ok = np.all([p[:, 2] > 0 for p in across + down], axis=0)
            across, down = across[0] - across[1], down[0] - down[1]
            normal = np.cross(across, down)
            length = np.linalg.norm(normal, axis=1)
            ok &= (length > 0) & (np.linalg.norm(across, axis=1) < 0.25)
            ok &= np.linalg.norm(down, axis=1) < 0.25
            if np.count_nonzero(ok) < ALIGN_POINT_COUNT // 10:
                return view_to_other
            normal, local = normal[ok] / length[ok][:, None], local[ok]
            error = ((lift(col[ok], row[ok]) - local) * normal).sum(1)
            jacobian = np.hstack([np.cross(local, normal), normal])
            weighted = jacobian / (1 + (error / 0.02) ** 2)[:, None]
            # The damping keeps directions the surfaces don't fix, such as along a wall.
            damping = 1e-3 * len(jacobian) * np.eye(6)
            step = np.linalg.solve(weighted.T @ jacobian + damping, weighted.T @ error)
            view_to_other = recording.create_pose(step[:3], step[3:]) @ view_to_other
        return view_to_other

    def vote(self, k, views, align):
        """Return (moving, compared) masks. views maps keyframe to View."""
        depth, nearest = views[k].raw, views[k].raw_nearest
        # Pixels beside a hole or an edge are unreliable.
        usable = (nearest > 0.3) & (depth < MAX_DEPTH_M) & (depth - nearest < 0.05 * depth)
        usable = usable.ravel()
        points = self.rays[usable] * depth.ravel()[usable][:, None]
        gap = MIN_GAP_M + GAP_PER_DEPTH2 * points[:, 2] ** 2
        votes = np.zeros(len(points), int)
        checks = np.zeros(len(points), int)
        for other in (k + o for o in COMPARED_OFFSETS):
            if other not in views:
                continue
            view_to_other = np.linalg.inv(self.poses[other]) @ self.poses[k]
            if align:
                view_to_other = self.align(points, views[other], view_to_other)
            local, col, row, seen = self.project(points, view_to_other)
            behind = views[other].ideal_nearest[row, col]
            checks[seen] += behind > 0
            votes[seen] += behind - local[:, 2] > gap[seen]
        moving = np.zeros(self.shape, np.uint8)
        moving.ravel()[usable] = votes >= MIN_VOTES
        compared = np.zeros(self.shape, bool)
        compared.ravel()[usable] = checks >= MIN_VOTES
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, parts, stats, _ = cv2.connectedComponentsWithStats(moving)
        large = stats[:, cv2.CC_STAT_AREA] >= MIN_MOVING_REGION_PIXELS
        large[0] = False
        moving = large[parts].astype(np.uint8)
        smooth = usable.reshape(self.shape).astype(np.uint8)
        for _ in range(MAX_SPREAD_PIXELS if moving.any() else 0):
            moving |= cv2.dilate(moving, np.ones((3, 3), np.uint8)) & smooth
        return moving > 0, compared

    def find(self, k, views):
        moving, compared = self.vote(k, views, align=False)
        if moving.any():  # could be a small pose error; line the views up and look again
            moving, compared = self.vote(k, views, align=True)
        return moving, compared


def read_labels(folder, time, shape):
    path = folder / "objects" / "labels" / f"{time:.6f}.png"
    if not path.exists():  # nothing was found in this keyframe
        return np.zeros(shape, np.uint16)
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def find_motion(folder, camera, files, times, poses):
    """Return a small moving mask per keyframe and the moving share of each outline."""
    motion = Motion(folder, camera, files, poses)
    masks, shares = [], {}

    def work(k, views):
        moving, compared = motion.find(k, views)
        labels = read_labels(folder, times[k], camera.size[::-1])[::PIXEL_STEP, ::PIXEL_STEP]
        share = {}
        for value in np.unique(labels[labels > 0]):
            mine = (labels == value) & compared
            if np.count_nonzero(mine) >= MIN_MOVING_REGION_PIXELS:
                share[int(value) - 1] = float(moving[mine].mean())
        return moving, share

    reach = max(COMPARED_OFFSETS)
    batch = 32
    views = {}
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(files), batch):
            now = range(start, min(start + batch, len(files)))
            needed = range(max(0, start - reach), min(len(files), now[-1] + reach + 1))
            new = [n for n in needed if n not in views]
            views = {n: v for n, v in views.items() if n in needed}
            views.update(zip(new, pool.map(motion.view, new)))
            for k, (moving, share) in zip(now, pool.map(lambda k: work(k, views), now)):
                masks.append(moving)
                for i, value in share.items():
                    shares.setdefault(i, []).append(value)
    return masks, shares


def main():
    parser = argparse.ArgumentParser(description="Find objects and which ones move")
    parser.add_argument("sequence", type=Path)
    folder = parser.parse_args().sequence

    times, poses = recording.read_trajectory(recording.best_trajectory(folder))
    frames = recording.Recording(folder, times)
    camera, files = frames.camera, frames.image_paths
    shape = camera.size[::-1]

    out = folder / "objects"
    if out.exists():
        shutil.rmtree(out)  # only ever holds this script's output
    (out / "labels").mkdir(parents=True)
    linker = Linker(camera.K, poses)
    for k, found in enumerate(detect(folder, files)):
        labels = linker.add(k, *found)
        if labels is not None:
            cv2.imwrite(str(out / "labels" / f"{times[k]:.6f}.png"), labels)
    tracks = linker.tracks

    masks, shares = find_motion(folder, camera, files, times, poses)
    for i, track in enumerate(tracks):
        seen = shares.get(i, [])
        track["compared_keyframes"] = len(seen)
        track["moving_keyframes"] = sum(share > MIN_MOVING_SHARE for share in seen)
        track["moving"] = (track["class"] in ALWAYS_MOVING
                           or track["moving_keyframes"] >= MIN_MOVING_KEYFRAMES)
        track["start"], track["end"] = (
            round(float(times[track["keyframes"][n]] - times[0]), 2) for n in (0, -1))
    (out / "tracks.json").write_text(json.dumps(tracks) + "\n")

    (out / "moving").mkdir()
    whole = [i + 1 for i, track in enumerate(tracks) if track["moving"]]
    filtered = 0
    for time, moving in zip(times, masks):
        mask = cv2.resize(moving.astype(np.uint8), camera.size, interpolation=cv2.INTER_NEAREST)
        mask[np.isin(read_labels(folder, time, shape), whole)] = 1
        if mask.any():
            filtered += 1
            cv2.imwrite(str(out / "moving" / f"{time:.6f}.png"), mask * 255)
    print(f"something is filtered in {filtered} of {len(times)} keyframes")

    living = sum(track["class"] in ALWAYS_MOVING for track in tracks)
    print(f"{len(tracks)} object tracks, {living} of them people or animals")
    print("other moving objects:" if sum(t["moving"] for t in tracks) > living
          else "no other moving objects")
    for i, track in enumerate(tracks):
        if track["moving"] and track["class"] not in ALWAYS_MOVING:
            print(f"  {i}: {track['class']} {track['start']:.1f}-{track['end']:.1f} s, "
                  f"moving in {track['moving_keyframes']} of "
                  f"{track['compared_keyframes']} keyframes")


if __name__ == "__main__":
    main()
