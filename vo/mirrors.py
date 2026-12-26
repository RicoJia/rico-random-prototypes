"""Mirrors marked in the viewer, stored in mirrors.json.

A depth camera sees a mirror as a window into a reflected room. Each mirror is
four corners in the frame of the keyframe that saw it best, so the marks follow
the trajectory when it is recomputed.
"""

import json

import numpy as np

MARGIN_M = 0.03  # added around the marked corners
SURFACE_TOLERANCE_M = 0.05  # anything further in front of the glass is a real object
MAX_BEND_M = 0.05  # a corner may lie off the common plane


def load(folder):
    path = folder / "mirrors.json"
    return json.loads(path.read_text()) if path.exists() else []


def save(folder, mirrors):
    (folder / "mirrors.json").write_text(json.dumps(mirrors, indent=2) + "\n")


def fit_plane(corners):
    """Center, normal, and largest corner distance from the best-fit plane."""
    corners = np.asarray(corners)
    center = corners.mean(0)
    normal = np.linalg.svd(corners - center)[2][2]
    return center, normal, abs((corners - center) @ normal).max()


def sort_corners(corners):
    """Corners sorted around the center, so they can be clicked in any order."""
    corners = np.asarray(corners)
    center, normal, _ = fit_plane(corners)
    x = corners[0] - center
    x = x - normal * (x @ normal)
    y = np.cross(normal, x)
    offset = corners - center
    return corners[np.argsort(np.arctan2(offset @ y, offset @ x))]


def anchor_to_keyframe(corners, times, poses, K, size):
    """Express world corners in the nearest keyframe that has them all in view."""
    corners = np.asarray(corners)
    best, best_distance = None, np.inf
    for k, pose in enumerate(poses):
        local = (corners - pose[:3, 3]) @ pose[:3, :3]
        if (local[:, 2] < 0.2).any():
            continue
        pixels = local @ K.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        outside = (pixels < 0).any() or (pixels >= size).any()
        # Partly visible is a fallback for mirrors never seen whole.
        distance = np.linalg.norm(local.mean(0)) + (100 if outside else 0)
        if distance < best_distance:
            best, best_distance = k, distance
    if best is None:
        return None
    pose = poses[best]
    return {"t": float(times[best]), "corners": ((corners - pose[:3, 3]) @ pose[:3, :3]).tolist()}


def place_in_world(mirrors, times, poses):
    """(corners, normal) of each mirror, with the normal facing the camera that saw it."""
    result = []
    for mirror in mirrors:
        pose = poses[int(np.argmin(abs(times - mirror["t"])))]
        corners = np.asarray(mirror["corners"]) @ pose[:3, :3].T + pose[:3, 3]
        center, normal, _ = fit_plane(corners)
        if normal @ (pose[:3, 3] - center) < 0:
            normal = -normal
        result.append((sort_corners(corners), normal))
    return result


def flatten(depth, rays, pose, mirrors):
    """Replace depth seen through a mirror by the depth of the glass.

    depth is in meters, and rays holds each pixel's direction with unit depth."""
    for corners, normal in mirrors:
        center = corners.mean(0)
        if normal @ (pose[:3, 3] - center) <= 0:
            continue  # behind the mirror, in another room
        rotation = pose[:3, :3]
        local = (corners - pose[:3, 3]) @ rotation
        local_normal = normal @ rotation
        slope = rays @ local_normal
        with np.errstate(divide="ignore", invalid="ignore"):
            glass = (local[0] @ local_normal) / slope
        inside = (slope < 0) & (glass > 0.1) & (depth > glass - SURFACE_TOLERANCE_M)
        if not inside.any():
            continue
        points = rays[inside] * glass[inside][:, None]
        keep = np.ones(len(points), bool)
        middle = local.mean(0)
        for corner, next_corner in zip(local, np.roll(local, -1, axis=0)):
            outward = np.cross(next_corner - corner, local_normal)
            outward /= np.linalg.norm(outward)
            if outward @ (corner - middle) < 0:
                outward = -outward
            keep &= (points - corner) @ outward < MARGIN_M
        inside[inside] = keep
        depth = np.where(inside, glass, depth)
    return depth
