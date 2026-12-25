"""Fuse depth and color along the trajectory into mesh.ply (TSDF fusion).

Uses trajectory_loop.txt when loop.py has written one, else trajectory.txt.
Mirrors marked in view.py become flat surfaces.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

import evaluate
import mirrors
import vo

TRUNCATION = 4.0  # voxels
MIN_WEIGHT = 5.0  # views a surface needs before it is kept


def undistortion_maps(camera, width, height):
    """Raw pixel to sample for each ideal pixel, by fixed-point inversion."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    ideal = np.column_stack([x.ravel(), y.ravel()]).astype(float)
    raw = ideal.copy()
    for _ in range(10):
        raw += ideal - camera.undistort(raw)
    raw = raw.reshape(height, width, 2).astype(np.float32)
    return raw[..., 0], raw[..., 1]


def main():
    parser = argparse.ArgumentParser(description="Fuse a sequence into a mesh")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--voxel", type=float, default=0.015, help="voxel size in meters")
    parser.add_argument("--max-depth", type=float, default=3.5, help="ignore depth past this")
    args = parser.parse_args()
    folder = args.sequence

    camera = vo.Camera(folder / "camera.json")
    files = {round(t, 6): (rgb, depth) for t, rgb, depth in vo.read_sequence(folder)}
    path = evaluate.best_trajectory(folder)
    print(f"using {path.name}")
    times, poses = evaluate.pose_matrices(path)
    height, width = cv2.imread(str(folder / files[round(times[0], 6)][0])).shape[:2]
    maps = undistortion_maps(camera, width, height)
    K = camera.K
    marked = mirrors.in_world(mirrors.load(folder), times, poses)
    if marked:
        print(f"flattening {len(marked)} mirrors")
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.dstack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)])
    core, tgeo = o3d.core, o3d.t.geometry
    device = core.Device("CUDA:0" if core.cuda.is_available() else "CPU:0")
    intrinsics = core.Tensor(K)
    depth_units = 1 / camera.depth_scale

    def load(k):
        rgb, depth = files[round(times[k], 6)]
        color = cv2.cvtColor(cv2.imread(str(folder / rgb)), cv2.COLOR_BGR2RGB)
        z = cv2.imread(str(folder / depth), cv2.IMREAD_UNCHANGED)
        color = cv2.remap(color, *maps, cv2.INTER_LINEAR)
        z = cv2.remap(z, *maps, cv2.INTER_NEAREST)
        # Depth smears across object edges; drop pixels next to a jump.
        meters = z.astype(np.float32) * camera.depth_scale
        if marked:
            meters = mirrors.flatten(meters, rays, poses[k], marked).astype(np.float32)
            z = meters / camera.depth_scale
        kernel = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(meters, kernel) - cv2.erode(meters, kernel)
        z[jump > 0.05 * meters] = 0
        return color.astype(np.float32) / 255, z.astype(np.float32)

    # The older ScalableTSDFVolume returns empty meshes in Open3D 0.20.
    volume = tgeo.VoxelBlockGrid(
        ("tsdf", "weight", "color"), (core.float32,) * 3, ((1), (1), (3)),
        voxel_size=args.voxel, block_resolution=16, block_count=20000, device=device)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(times), 16):  # small batches bound memory
            batch = range(start, min(start + 16, len(times)))
            for (color, z), pose in zip(pool.map(load, batch), poses[batch]):
                color = tgeo.Image(core.Tensor(color)).to(device)
                z = tgeo.Image(core.Tensor(z)).to(device)
                extrinsics = core.Tensor(np.linalg.inv(pose))
                blocks = volume.compute_unique_block_coordinates(
                    z, intrinsics, extrinsics, depth_units, args.max_depth, TRUNCATION)
                volume.integrate(blocks, z, color, intrinsics, intrinsics, extrinsics,
                                 depth_units, args.max_depth, TRUNCATION)

    # Extraction needs several times the volume's memory, too much for a laptop GPU.
    mesh = volume.cpu().extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
    if not len(mesh.triangles):
        raise SystemExit("No surface was reconstructed")
    # Remove small floating fragments.
    labels, sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < 500)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    out = folder / "mesh.ply"
    if not o3d.io.write_triangle_mesh(str(out), mesh):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, "
          f"extent {mesh.get_axis_aligned_bounding_box().get_extent().round(2)} m")


if __name__ == "__main__":
    main()
