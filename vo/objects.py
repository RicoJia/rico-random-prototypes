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

import evaluate
import vo

ALWAYS_MOVING = {"person", "cat", "dog", "bird", "horse"}
MIN_SCORE = 0.4
BATCH = 8
LINK_OVERLAP = 0.3  # mask overlap that links an outline to a track
LINK_GAP = 5  # keyframes a track survives without being seen
LINK_SCALE = 4  # link on masks shrunk by this much, for speed

OFFSETS = (-30, -20, -10, -5, 5, 10, 20, 30)  # keyframes to compare with, up to 3 s away
STEP = 2  # compare every 2nd pixel
MAX_DEPTH = 4.0
GAP = 0.06  # meters of empty space behind a point that count as motion, up close
GAP_PER_DEPTH2 = 0.015  # extra per square meter of depth, for depth noise
MIN_VOTES = 2  # comparisons that must agree
GROW = 12  # compared pixels a moving region may spread, stopping at depth edges
ALIGN_POINTS = 1500
MIN_BLOB = 300  # compared pixels; smaller specks are noise
MOVING_FRACTION = 0.3  # of an outlined object's pixels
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
        model = model.inference(compile=False, batch_size=BATCH, dtype=torch.float16)

    def load(start):
        return [cv2.cvtColor(cv2.imread(str(folder / rgb)), cv2.COLOR_BGR2RGB)
                for rgb, _ in files[start:start + BATCH]]

    starts = range(0, len(files), BATCH)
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
        shrink = np.diag([1 / LINK_SCALE, 1 / LINK_SCALE, 1])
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
        self.live = {i: v for i, v in self.live.items() if k - v[0] <= LINK_GAP}
        expected = {i: self.expected(k, *v) for i, v in self.live.items()}
        small = [mask[::LINK_SCALE, ::LINK_SCALE] for mask in masks]
        options = []
        for n, mask in enumerate(small):
            for i, last in expected.items():
                if self.tracks[i]["class"] == names[n]:
                    overlap = np.count_nonzero(mask & last) / max(np.count_nonzero(mask | last), 1)
                    if overlap > LINK_OVERLAP:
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
        self.raw = raw[::STEP, ::STEP]
        self.raw_nearest = cv2.erode(raw, kernel)[::STEP, ::STEP]
        ideal = cv2.remap(raw, *maps, cv2.INTER_NEAREST)
        self.ideal = ideal[::STEP, ::STEP]
        # The nearest depth around each pixel, or 0 if any is missing.
        self.ideal_nearest = cv2.erode(ideal, kernel)[::STEP, ::STEP]


class Motion:
    """Finds pixels lying in space that was seen empty a few seconds away."""

    def __init__(self, folder, camera, files, poses):
        self.folder, self.files, self.poses = folder, files, poses
        self.scale = camera.depth_scale
        self.maps = camera.undistortion_maps()
        self.K = camera.K / STEP
        self.K[2, 2] = 1
        width, height = camera.size
        x, y = np.meshgrid(np.arange(0, width, STEP), np.arange(0, height, STEP))
        ideal = camera.undistort(np.column_stack([x.ravel(), y.ravel()]).astype(np.float64))
        self.rays = np.column_stack([(ideal[:, 0] - camera.K[0, 2]) / camera.K[0, 0],
                                     (ideal[:, 1] - camera.K[1, 2]) / camera.K[1, 1],
                                     np.ones(len(ideal))])
        self.shape = x.shape

    def view(self, k):
        z = cv2.imread(str(self.folder / self.files[k][1]), cv2.IMREAD_UNCHANGED)
        return View(z.astype(np.float32) * self.scale, self.maps)

    def project(self, points, T, margin=0):
        """Points in the other camera, their pixels there, and which land in its image."""
        local = points @ T[:3, :3].T + T[:3, 3]
        front = local[:, 2] > 0.3
        z = np.where(front, local[:, 2], 1)
        col = np.round(local[:, 0] / z * self.K[0, 0] + self.K[0, 2]).astype(int)
        row = np.round(local[:, 1] / z * self.K[1, 1] + self.K[1, 2]).astype(int)
        seen = front & (col >= margin) & (row >= margin)
        seen &= (col < self.shape[1] - margin) & (row < self.shape[0] - margin)
        return local[seen], col[seen], row[seen], seen

    def align(self, points, other, T):
        """Refine T so the points lie on the other view's surfaces. Robust, so a
        moving object doesn't pull it."""
        points = points[::max(1, len(points) // ALIGN_POINTS)]
        z = other.ideal
        side = 3

        def lift(col, row):
            d = z[row, col]
            return np.column_stack([(col - self.K[0, 2]) / self.K[0, 0] * d,
                                    (row - self.K[1, 2]) / self.K[1, 1] * d, d])

        for reach in (0.3, 0.3, 0.3, 0.12, 0.12, 0.12, 0.12):
            local, col, row, _ = self.project(points, T, side)
            near = (z[row, col] > 0) & (np.abs(z[row, col] - local[:, 2]) < reach)
            local, col, row = local[near], col[near], row[near]
            across = [lift(col + side, row), lift(col - side, row)]
            down = [lift(col, row + side), lift(col, row - side)]
            ok = np.all([p[:, 2] > 0 for p in across + down], axis=0)
            across, down = across[0] - across[1], down[0] - down[1]
            normal = np.cross(across, down)
            length = np.linalg.norm(normal, axis=1)
            ok &= (length > 0) & (np.linalg.norm(across, axis=1) < 0.25)
            ok &= np.linalg.norm(down, axis=1) < 0.25
            if np.count_nonzero(ok) < ALIGN_POINTS // 10:
                return T
            normal, local = normal[ok] / length[ok][:, None], local[ok]
            error = ((lift(col[ok], row[ok]) - local) * normal).sum(1)
            J = np.hstack([np.cross(local, normal), normal])
            weighted = J / (1 + (error / 0.02) ** 2)[:, None]
            # The damping keeps directions the surfaces don't fix, such as along a wall.
            step = np.linalg.solve(weighted.T @ J + 1e-3 * len(J) * np.eye(6), weighted.T @ error)
            change = np.eye(4)
            change[:3, :3] = cv2.Rodrigues(step[:3])[0]
            change[:3, 3] = step[3:]
            T = change @ T
        return T

    def vote(self, k, views, align):
        """Return (moving, compared) masks. views maps keyframe to View."""
        z, nearest = views[k].raw, views[k].raw_nearest
        # Pixels beside a hole or an edge are unreliable.
        usable = ((nearest > 0.3) & (z < MAX_DEPTH) & (z - nearest < 0.05 * z)).ravel()
        points = self.rays[usable] * z.ravel()[usable][:, None]
        gap = GAP + GAP_PER_DEPTH2 * points[:, 2] ** 2
        votes = np.zeros(len(points), int)
        checks = np.zeros(len(points), int)
        for other in (k + o for o in OFFSETS):
            if other not in views:
                continue
            T = np.linalg.inv(self.poses[other]) @ self.poses[k]
            if align:
                T = self.align(points, views[other], T)
            local, col, row, seen = self.project(points, T)
            behind = views[other].ideal_nearest[row, col]
            checks[seen] += behind > 0
            votes[seen] += behind - local[:, 2] > gap[seen]
        moving = np.zeros(self.shape, np.uint8)
        moving.ravel()[usable] = votes >= MIN_VOTES
        compared = np.zeros(self.shape, bool)
        compared.ravel()[usable] = checks >= MIN_VOTES
        moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, parts, stats, _ = cv2.connectedComponentsWithStats(moving)
        large = stats[:, cv2.CC_STAT_AREA] >= MIN_BLOB
        large[0] = False
        moving = large[parts].astype(np.uint8)
        smooth = usable.reshape(self.shape).astype(np.uint8)
        for _ in range(GROW if moving.any() else 0):
            moving |= cv2.dilate(moving, np.ones((3, 3), np.uint8)) & smooth
        return moving > 0, compared

    def find(self, k, views):
        moving, compared = self.vote(k, views, align=False)
        if moving.any():  # could be a small pose error; line the views up and look again
            moving, compared = self.vote(k, views, align=True)
        return moving, compared


def read_labels(folder, t, shape):
    path = folder / "objects" / "labels" / f"{t:.6f}.png"
    if not path.exists():  # nothing was found in this keyframe
        return np.zeros(shape, np.uint16)
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


class MovingMask:
    """Pixels to ignore in each keyframe, for vio.py and mesh.py."""

    def __init__(self, folder, grow=7):
        self.folder = folder / "objects" / "moving"
        if not self.folder.exists():
            raise SystemExit("--filter-moving needs objects.py to be run first")
        self.kernel = np.ones((2 * grow + 1,) * 2, np.uint8)  # outlines run a little small

    def at(self, t, shape):
        path = self.folder / f"{t:.6f}.png"
        if not path.exists():
            return np.zeros(shape, bool)
        return cv2.dilate(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), self.kernel) > 0


def find_motion(folder, camera, files, times, poses):
    """Return a small moving mask per keyframe and the moving share of each outline."""
    motion = Motion(folder, camera, files, poses)
    masks, shares = [], {}

    def work(k, views):
        moving, compared = motion.find(k, views)
        labels = read_labels(folder, times[k], camera.size[::-1])[::STEP, ::STEP]
        share = {}
        for value in np.unique(labels[labels > 0]):
            mine = (labels == value) & compared
            if np.count_nonzero(mine) >= MIN_BLOB:
                share[int(value) - 1] = float(moving[mine].mean())
        return moving, share

    reach = max(OFFSETS)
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

    camera = vo.Camera(folder / "camera.json")
    times, poses = evaluate.pose_matrices(evaluate.best_trajectory(folder))
    by_time = {round(t, 6): (rgb, depth) for t, rgb, depth in vo.read_sequence(folder)}
    files = [by_time[round(t, 6)] for t in times]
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
        track["moving_keyframes"] = sum(share > MOVING_FRACTION for share in seen)
        track["moving"] = (track["class"] in ALWAYS_MOVING
                           or track["moving_keyframes"] >= MIN_MOVING_KEYFRAMES)
        track["start"], track["end"] = (
            round(float(times[track["keyframes"][n]] - times[0]), 2) for n in (0, -1))
    (out / "tracks.json").write_text(json.dumps(tracks) + "\n")

    (out / "moving").mkdir()
    whole = [i + 1 for i, track in enumerate(tracks) if track["moving"]]
    filtered = 0
    for t, moving in zip(times, masks):
        mask = cv2.resize(moving.astype(np.uint8), camera.size, interpolation=cv2.INTER_NEAREST)
        mask[np.isin(read_labels(folder, t, shape), whole)] = 1
        if mask.any():
            filtered += 1
            cv2.imwrite(str(out / "moving" / f"{t:.6f}.png"), mask * 255)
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
