"""Build mesh.ply, the surface of everything the camera measured.

1. Average the depth and color of all keyframes in a grid of voxels (TSDF fusion), along the
   most refined trajectory there is. Mirrors marked in view.py become flat.
2. Turn the grid into triangles, and remove small loose pieces.
3. With --detail, follow the splat's path instead, split the triangles, and color each point
   from the photos that saw it best.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d

import mirrors
import recording

TRUNCATION_VOXELS = 4.0  # width of the band around the surface
CROP_TRUNCATION_M = 0.005
CROP_TOLERANCE_M = 0.003  # between a point and the depth of a photo that sees it
MIN_TRIANGLES = 500  # smaller loose pieces are removed
MIN_WEIGHT = 5.0  # views a surface needs before it is kept
VOXELS_PER_BLOCK_SIDE = 16
BLOCKS_PER_SLAB = 15000  # turned into surface at a time
ATTRIBUTES = ("tsdf", "weight", "color"), (o3d.core.float32,) * 3, ((1), (1), (3))


def extract_surface(volume, voxel_m):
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
        if blocks and blocks + count > BLOCKS_PER_SLAB:
            edges.append(layer.min() + k)
            blocks = 0
        blocks += count
    edges.append(layer.max() + 1)

    mesh = o3d.geometry.TriangleMesh()
    for low, high in zip(edges[:-1], edges[1:]):
        near = core.Tensor(np.flatnonzero((layer >= low - 1) & (layer <= high)))
        slab = o3d.t.geometry.VoxelBlockGrid(
            *ATTRIBUTES, voxel_size=voxel_m, block_resolution=VOXELS_PER_BLOCK_SIDE,
            block_count=len(near) + 1, device=volume.hashmap().device)
        slab.hashmap().insert(
            keys[near], [volume.attribute(name)[active[near]] for name in ATTRIBUTES[0]])
        part = slab.extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
        if not len(part.triangles):
            continue
        middle = np.asarray(part.vertices)[np.asarray(part.triangles), axis].mean(1)
        block_side_m = voxel_m * VOXELS_PER_BLOCK_SIDE
        part.remove_triangles_by_mask(
            (middle < low * block_side_m) | (middle >= high * block_side_m))
        part.remove_unreferenced_vertices()
        mesh += part
    return mesh.remove_duplicated_vertices()  # joins the slabs


class MeshRecording(recording.Recording):
    """The keyframes as they enter a mesh, with depth in marked mirrors made flat.

    Given what splat.py saved about its photos, the keyframes follow the splat's path, and
    their brightness is evened out."""

    def __init__(self, folder, filter_moving, splat_views_path=None):
        path = recording.best_trajectory(folder)
        print(f"using {path.name}")
        times, self.poses = recording.read_trajectory(path)
        super().__init__(folder, times, filter_moving)
        self.gain = self.offset = self.views = None
        if splat_views_path:
            self.views = recording.SplatViews(splat_views_path)
            self.speeds = recording.camera_speeds(times, self.poses)
            self.poses = self.views.correct(times, self.poses)
            self.gain, self.offset = self.views.even_out(times)
            self.photo_keyframes = self.keyframes_at(self.views.times)
        self.mirrors = mirrors.place_in_world(mirrors.load(folder), times, self.poses)
        if self.mirrors:
            print(f"flattening {len(self.mirrors)} mirrors")

    def color(self, k):
        """RGB from 0 to 1."""
        color = self.photo(k).astype(np.float32) / 255
        return color if self.views is None else (color - self.offset[k]) / self.gain[k]

    def depth(self, k):
        depth = super().depth(k)
        if self.mirrors:
            depth = mirrors.flatten(depth, self.rays, self.poses[k], self.mirrors)
        return depth.astype(np.float32)

    def surface_depth(self, k):
        """Depth of what stands still, without object edges."""
        depth = self.still_depth(k)
        depth[recording.object_edges(depth)] = 0
        return depth


def fuse(frames, keyframes, load, voxel_m, truncation_voxels, max_depth_m, device):
    """Averages the depth and color that load(keyframe) returns in a grid of voxels."""
    core = o3d.core
    intrinsics = core.Tensor(frames.camera.K)
    # The older ScalableTSDFVolume returns empty meshes in Open3D 0.20.
    volume = o3d.t.geometry.VoxelBlockGrid(
        *ATTRIBUTES, voxel_size=voxel_m, block_resolution=VOXELS_PER_BLOCK_SIDE,
        block_count=20000, device=device)
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(keyframes), 16):  # small batches bound memory
            batch = keyframes[start:start + 16]
            for (color, depth), pose in zip(pool.map(load, batch), frames.poses[batch]):
                color = o3d.t.geometry.Image(core.Tensor(color)).to(device)
                depth = o3d.t.geometry.Image(core.Tensor(depth)).to(device)
                extrinsics = core.Tensor(np.linalg.inv(pose))
                blocks = volume.compute_unique_block_coordinates(
                    depth, intrinsics, extrinsics, 1.0, max_depth_m, truncation_voxels)
                volume.integrate(blocks, depth, color, intrinsics, intrinsics, extrinsics,
                                 1.0, max_depth_m, truncation_voxels)
    return volume


def fuse_where_it_fits(*settings):
    """Fuses on the GPU, or in main memory if the grid is too large for it. The grid returned
    is always in main memory, since extracting the surface takes several times its size."""
    cuda = o3d.core.cuda
    if not cuda.is_available():
        return fuse(*settings, o3d.core.Device("CPU:0"))
    try:
        volume = fuse(*settings, o3d.core.Device("CUDA:0"))
    except RuntimeError as error:
        if "out of memory" not in str(error):
            raise
        print("too large for the GPU, using main memory instead (slower)", flush=True)
        cuda.release_cache()
        volume = fuse(*settings, o3d.core.Device("CPU:0"))
    cuda.release_cache()  # moving the volume needs some room
    volume = volume.cpu()
    cuda.release_cache()
    return volume


def remove_small_pieces(mesh, min_triangles):
    piece_by_triangle, piece_sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(
        np.asarray(piece_sizes)[np.asarray(piece_by_triangle)] < min_triangles)
    mesh.remove_unreferenced_vertices()


def color_from_best_photos(mesh, frames, load, tolerance_m):
    """Colors the mesh from the splat's photos. Returns the share of points they saw.

    load(k) returns the color and depth of keyframe k."""
    import surface  # needs PyTorch
    colors, share = surface.color_points(
        mesh.vertices, mesh.vertex_normals, mesh.vertex_colors, frames.views,
        lambda i: load(frames.photo_keyframes[i]), frames.camera.K,
        frames.speeds[frames.photo_keyframes], tolerance_m)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return share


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
    detail = args.detail or args.crop is not None
    voxel_m = args.voxel or (0.001 if args.crop else 0.012 if detail else 0.015)
    # Keep the band around the surface wider than the depth noise.
    truncation_voxels = (max(TRUNCATION_VOXELS, CROP_TRUNCATION_M / voxel_m) if args.crop
                         else TRUNCATION_VOXELS)
    views_path = folder / ("crop_views.npz" if args.crop else "splat_views.npz")
    frames = MeshRecording(folder, args.filter_moving, views_path if detail else None)
    K, size = frames.camera.K, frames.camera.size

    def load_measured(k):
        return frames.color(k), frames.surface_depth(k)

    keyframes, load = range(len(frames.times)), load_measured
    if args.crop:
        import splat  # needs PyTorch and gsplat
        # The splat's depth: finer than the measured one, and without its gaps up close.
        keyframes = frames.photo_keyframes
        frames.poses[keyframes] = frames.views.poses
        splat_depth = splat.SplatDepth(folder / "crop_splat.ply", K, *size)

        def load_with_splat_depth(k):
            return frames.color(k), splat_depth.depth(frames.poses[k])

        load = load_with_splat_depth
    elif detail:
        keyframes = np.flatnonzero(frames.times - frames.times[0] >= frames.views.skip)

    mesh = extract_surface(fuse_where_it_fits(
        frames, keyframes, load, voxel_m, truncation_voxels, args.max_depth), voxel_m)
    if not len(mesh.triangles):
        raise SystemExit("No surface was reconstructed")
    remove_small_pieces(mesh, MIN_TRIANGLES)
    if detail:
        import surface  # needs PyTorch
        # Color has finer detail than the depth can measure, so add points between.
        mesh = surface.subdivide(mesh)
    mesh.compute_vertex_normals()
    if args.crop:
        mesh_surface = surface.Surface(mesh)

        def load_with_mesh_depth(k):
            # Close photos are the sharpest but lack depth, so use the mesh's own.
            measured = frames.surface_depth(k)
            depth = mesh_surface.depth(frames.poses[k], K, *size).astype(np.float32)
            depth[(measured > 0) & (measured < depth - 0.02)] = 0  # something is in front
            depth[frames.moving_pixels(k)] = 0
            return frames.color(k), depth

        share = color_from_best_photos(mesh, frames, load_with_mesh_depth, CROP_TOLERANCE_M)
    elif detail:
        share = color_from_best_photos(mesh, frames, load_measured, surface.TOLERANCE_M)
    if detail:
        print(f"{share:.0%} of points colored from their best photos")
    out = folder / ("crop.ply" if args.crop else "mesh.ply")
    if not o3d.io.write_triangle_mesh(str(out), mesh):
        raise OSError(f"Could not write {out}")
    print(f"{out}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, "
          f"extent {mesh.get_axis_aligned_bounding_box().get_extent().round(2)} m")


if __name__ == "__main__":
    main()
