"""Fuse depth and color along the trajectory into mesh.ply (TSDF fusion).

Uses the most refined trajectory there is.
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
import objects
import vo

TRUNCATION = 4.0  # voxels
CROP_TRUNCATION = 0.005  # meters
MIN_WEIGHT = 5.0  # views a surface needs before it is kept
BLOCK = 16  # voxels along each side of a block
SLAB_BLOCKS = 15000  # blocks turned into surface at a time
ATTRIBUTES = ("tsdf", "weight", "color"), (o3d.core.float32,) * 3, ((1), (1), (3))


def extract(volume, voxel):
    """Turn a voxel grid into a triangle mesh, one slab at a time.

    Open3D crashes on a grid the size of a house. Each slab is extracted with one more layer
    of blocks on both sides, so its surface continues into the next slab. Every triangle is
    kept only in the slab that holds its middle."""
    core = o3d.core
    table = volume.hashmap()
    active = table.active_buf_indices().to(core.int64)
    keys = table.key_tensor()[active]
    position = keys.numpy()
    if not len(position):
        return o3d.geometry.TriangleMesh()
    axis = int(np.ptp(position, axis=0).argmax())
    layer = position[:, axis]
    edges, blocks = [layer.min()], 0
    for k, count in enumerate(np.bincount(layer - layer.min())):
        if blocks and blocks + count > SLAB_BLOCKS:
            edges.append(layer.min() + k)
            blocks = 0
        blocks += count
    edges.append(layer.max() + 1)

    mesh = o3d.geometry.TriangleMesh()
    for low, high in zip(edges[:-1], edges[1:]):
        near = core.Tensor(np.flatnonzero((layer >= low - 1) & (layer <= high)))
        slab = o3d.t.geometry.VoxelBlockGrid(
            *ATTRIBUTES, voxel_size=voxel, block_resolution=BLOCK, block_count=len(near) + 1,
            device=volume.hashmap().device)
        slab.hashmap().insert(
            keys[near], [volume.attribute(name)[active[near]] for name in ATTRIBUTES[0]])
        part = slab.extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
        if not len(part.triangles):
            continue
        middle = np.asarray(part.vertices)[np.asarray(part.triangles), axis].mean(1)
        size = voxel * BLOCK
        part.remove_triangles_by_mask((middle < low * size) | (middle >= high * size))
        part.remove_unreferenced_vertices()
        mesh += part
    return mesh.remove_duplicated_vertices()  # joins the slabs


def main():
    parser = argparse.ArgumentParser(description="Fuse a sequence into a mesh")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--voxel", type=float,
                        help="voxel size in meters, default 0.015, or 0.012 with --detail")
    parser.add_argument("--detail", action="store_true",
                        help="finer and sharper, using the result of splat.py")
    parser.add_argument("--max-depth", type=float, default=3.5, help="ignore depth past this")
    parser.add_argument("--filter-moving", action="store_true",
                        help="leave out moving objects found by objects.py")
    parser.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "Z", "SIZE"),
                        help="build only a box of SIZE meters around a point, finely, into "
                             "crop.ply, from the result of splat.py --crop with the same box "
                             "(implies --detail, voxel 0.001)")
    args = parser.parse_args()
    folder = args.sequence
    args.detail = args.detail or args.crop is not None
    voxel = args.voxel or (0.001 if args.crop else 0.012 if args.detail else 0.015)
    # Keep the band around the surface wider than the depth noise.
    truncation = max(TRUNCATION, CROP_TRUNCATION / voxel) if args.crop else TRUNCATION
    moving = objects.MovingMask(folder) if args.filter_moving else None

    camera = vo.Camera(folder / "camera.json")
    files = {round(t, 6): (rgb, depth) for t, rgb, depth in vo.read_sequence(folder)}
    path = evaluate.best_trajectory(folder)
    print(f"using {path.name}")
    times, poses = evaluate.pose_matrices(path)
    if args.detail:
        import detail  # needs PyTorch
        views = detail.SplatViews(folder / ("crop_views.npz" if args.crop else "splat_views.npz"))
        speed = detail.speeds(times, poses)
        poses = views.correct(times, poses)
        gain, offset = views.even_out(times)
    height, width = cv2.imread(str(folder / files[round(times[0], 6)][0])).shape[:2]
    maps = camera.undistortion_maps()
    K = camera.K
    marked = mirrors.in_world(mirrors.load(folder), times, poses)
    if marked:
        print(f"flattening {len(marked)} mirrors")
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.dstack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)])
    core, tgeo = o3d.core, o3d.t.geometry
    intrinsics = core.Tensor(K)
    depth_units = 1 / camera.depth_scale

    def load(k):
        rgb, depth = files[round(times[k], 6)]
        color = cv2.cvtColor(cv2.imread(str(folder / rgb)), cv2.COLOR_BGR2RGB)
        z = cv2.imread(str(folder / depth), cv2.IMREAD_UNCHANGED)
        if moving:
            z[moving.at(times[k], z.shape)] = 0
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
        color = color.astype(np.float32) / 255
        if args.detail:
            color = (color - offset[k]) / gain[k]
        return color, z.astype(np.float32)

    order = np.flatnonzero(times - times[0] >= views.skip) if args.detail else range(len(times))
    source = load
    if args.crop:
        # The splat's depth: finer than the measured one, and without its gaps up close.
        index = {round(t, 6): k for k, t in enumerate(times)}
        order = [index[round(t, 6)] for t in views.times]
        poses[order] = views.poses
        shape = detail.SplatDepth(folder / "crop_splat.ply", K, width, height)

        def from_splat(k):
            return load(k)[0], shape.depth(poses[k]) * depth_units

        source = from_splat

    def fuse(device):
        # The older ScalableTSDFVolume returns empty meshes in Open3D 0.20.
        volume = tgeo.VoxelBlockGrid(
            *ATTRIBUTES, voxel_size=voxel, block_resolution=BLOCK, block_count=20000,
            device=device)
        with ThreadPoolExecutor(8) as pool:
            for start in range(0, len(order), 16):  # small batches bound memory
                batch = order[start:start + 16]
                for (color, z), pose in zip(pool.map(source, batch), poses[batch]):
                    color = tgeo.Image(core.Tensor(color)).to(device)
                    z = tgeo.Image(core.Tensor(z)).to(device)
                    extrinsics = core.Tensor(np.linalg.inv(pose))
                    blocks = volume.compute_unique_block_coordinates(
                        z, intrinsics, extrinsics, depth_units, args.max_depth, truncation)
                    volume.integrate(blocks, z, color, intrinsics, intrinsics, extrinsics,
                                     depth_units, args.max_depth, truncation)
        return volume

    volume = None
    if core.cuda.is_available():
        try:
            volume = fuse(core.Device("CUDA:0"))
        except RuntimeError as error:
            if "out of memory" not in str(error):
                raise
            print("too large for the GPU, using main memory instead (slower)", flush=True)
            core.cuda.release_cache()
    if volume is None:
        volume = fuse(core.Device("CPU:0"))

    # Extraction needs several times the volume's memory, too much for a laptop GPU.
    if core.cuda.is_available():
        core.cuda.release_cache()  # moving the volume needs some room
    volume = volume.cpu()
    if core.cuda.is_available():
        core.cuda.release_cache()
    mesh = extract(volume, voxel)
    del volume
    if not len(mesh.triangles):
        raise SystemExit("No surface was reconstructed")
    # Remove small floating fragments.
    labels, sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < 500)
    mesh.remove_unreferenced_vertices()
    if args.detail:
        # Color has finer detail than the depth can measure, so add points between.
        mesh = detail.subdivide(mesh)
    mesh.compute_vertex_normals()
    if args.detail:
        index = {round(t, 6): k for k, t in enumerate(times)}
        keys = [index[round(t, 6)] for t in views.times]

        surface = detail.Surface(mesh) if args.crop else None

        def photo(i):
            color, z = load(keys[i])
            z *= camera.depth_scale
            if surface:
                # Close photos are the sharpest but lack depth, so use the mesh's own.
                seen = surface.depth(poses[keys[i]], K, width, height).astype(np.float32)
                seen[(z > 0) & (z < seen - 0.02)] = 0  # something is in front
                if moving:
                    seen[cv2.remap(moving.at(times[keys[i]], z.shape).astype(np.uint8),
                                   *maps, cv2.INTER_NEAREST) > 0] = 0
                z = seen
            return color, z

        colors, share = detail.color_points(
            mesh.vertices, mesh.vertex_normals, mesh.vertex_colors, views, photo, K,
            speed[keys], 0.003 if args.crop else detail.TOLERANCE)
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
        print(f"{share:.0%} of points colored from their best photos")
    out = folder / ("crop.ply" if args.crop else "mesh.ply")
    if not o3d.io.write_triangle_mesh(str(out), mesh):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, "
          f"extent {mesh.get_axis_aligned_bounding_box().get_extent().round(2)} m")


if __name__ == "__main__":
    main()
