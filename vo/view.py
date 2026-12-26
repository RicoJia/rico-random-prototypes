"""View a mesh, measure distances on it, and mark mirrors.

Walk with W A S D. The arrow keys move up and down and turn left and right. Press F to fly
along the filmed path, where the splat looks best.
Shift+click two points to measure. Press M to mark mirrors: Shift+click the four corners of
each one, then rerun mesh.py. With --splat, G switches between the mesh and the Gaussian
splat from splat.py; the ruler always measures on the mesh.
The point cloud from cloud.py is drawn as small disks. V colors them by how many readings
each point has, and from how close.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from scipy.ndimage import gaussian_filter1d

import mirrors
import recording

HELP = """W A S D: walk
Up / Down: move up, down
Left / Right: look left, right
Hold Shift: move faster
F: fly the filmed path
Drag: look    Ctrl+drag: pan
Wheel: zoom    R: reset view

Shift+click: place a point
Backspace: undo
C: clear measurements
M: ruler / mirror mode
G: mesh / splat
V: photo colors / precision"""
DISK_SIDE_M = 0.012  # a little more than the spacing of the points, to close the gaps
PRECISE_M, IMPRECISE_M = 0.002, 0.012  # random errors at the ends of the precision colors
BACKGROUND = [0.15, 0.15, 0.15, 1]
WALK_SPEED_M_PER_S = 1.5
TURN_SPEED_RAD_PER_S = np.radians(60)
FLIGHT_STEP_S = 0.05  # between the points of the filmed path
FLIGHT_SMOOTHING_S = 0.7  # to take out the shaking of the hand
RULER_COLOR = [1, 0.85, 0, 1]
MIRROR_COLOR = [0, 0.9, 1, 1]
HANDLED = gui.Widget.EventCallbackResult.CONSUMED
IGNORED = gui.Widget.EventCallbackResult.IGNORED
KEY = gui.KeyName
MOVES = {KEY.W: (1, 0, 0), KEY.S: (-1, 0, 0), KEY.D: (0, 1, 0), KEY.A: (0, -1, 0),
         KEY.UP: (0, 0, 1), KEY.DOWN: (0, 0, -1)}  # forward, right, up
TURNS = {KEY.LEFT: 1, KEY.RIGHT: -1}  # counterclockwise seen from above


class SplatImage:
    """Draws the Gaussian splat behind the 3D view, from the same camera."""

    def __init__(self, path):
        import splat  # needs PyTorch and gsplat, which the mesh viewer does not
        import torch

        self.torch = torch
        self.splat = splat.Splat.load(path)
        self.last = None

    def update(self, scene, frame):
        """Redraw if the camera moved. Returns whether it did."""
        view = np.asarray(scene.camera.get_view_matrix())
        projection = np.asarray(scene.camera.get_projection_matrix())
        width, height = frame.width, frame.height
        now = (view.tobytes(), projection.tobytes(), width, height)
        if now == self.last or min(width, height) < 1:
            return False
        self.last = now
        pose = np.linalg.inv(view) @ np.diag([1.0, -1, -1, 1])  # to y down, z forward
        K = np.array([[projection[0, 0] * width / 2, 0, width / 2],
                      [0, projection[1, 1] * height / 2, height / 2], [0, 0, 1]])
        torch = self.torch
        with torch.no_grad():
            pose, K = (torch.from_numpy(m).float().cuda() for m in (pose, K))
            image = self.splat.render(pose[None], K, (width, height))[0][0]
            # Open3D shows a background image as if it held linear light; undo that.
            image = image.clamp(0, 1)
            image = torch.where(image < 0.0031308, image * 12.92,
                                1.055 * image.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
            image = image.mul(255).round().byte().cpu().numpy()
        scene.set_background([0, 0, 0, 1], o3d.geometry.Image(np.ascontiguousarray(image)))
        return True


def load_disks(path):
    """A small square along the surface for every point of a cloud, as one mesh, and its
    colors by precision (None if the file has none)."""
    cloud = o3d.t.io.read_point_cloud(str(path))
    if not len(cloud.point) or "normals" not in cloud.point:
        raise SystemExit(f"No mesh, and no points with normals, in {path}")
    points, normals = cloud.point.positions.numpy(), cloud.point.normals.numpy()
    count = len(points)
    # Two directions along the surface, starting from the axis furthest from the normal.
    axis = np.eye(3, dtype=np.float32)[abs(normals).argmin(1)]
    right = np.cross(normals, axis)
    right *= DISK_SIDE_M / 2 / np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(normals, right)
    corners = np.stack([points - right - up, points + right - up,
                        points + right + up, points - right + up], 1).reshape(-1, 3)
    first = 4 * np.arange(count, dtype=np.int32)[:, None, None]
    triangles = (first + np.array([[0, 1, 2], [0, 2, 3]], np.int32)).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners.astype(np.float64)),
                                     o3d.utility.Vector3iVector(triangles))
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.repeat(cloud.point.colors.numpy() / 255.0, 4, axis=0))
    if "uncertainty" not in cloud.point:
        return mesh, None
    level = np.log(cloud.point.uncertainty.numpy()[:, 0] / PRECISE_M)
    level /= np.log(IMPRECISE_M / PRECISE_M)
    level = (np.clip(level, 0, 1) * 255).astype(np.uint8)
    # From blue, precise, over green to red.
    ramp = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)
    ramp = ramp.reshape(256, 3)[:, ::-1]
    return mesh, o3d.utility.Vector3dVector(np.repeat(ramp[level] / 255.0, 4, axis=0))


def smooth_filmed_path(times, poses, skip):
    """Camera positions and viewing directions every FLIGHT_STEP_S seconds, smoothed, without
    the first skip seconds."""
    even_times = np.arange(times[0] + skip, times[-1], FLIGHT_STEP_S)

    def smooth(values):
        even = np.column_stack([np.interp(even_times, times, v) for v in values.T])
        return gaussian_filter1d(even, FLIGHT_SMOOTHING_S / FLIGHT_STEP_S, axis=0, mode="nearest")

    forward = smooth(poses[:, :3, 2])
    return smooth(poses[:, :3, 3]), forward / np.linalg.norm(forward, axis=1, keepdims=True)


class Viewer:
    def __init__(self, path, splat_path=None):
        mesh = o3d.io.read_triangle_mesh(str(path))
        self.other_colors = None  # of the mesh, by precision
        if not len(mesh.triangles):
            mesh, self.other_colors = load_disks(path)
        self.mesh = mesh if self.other_colors else None
        self.show_precision = False
        self.bounds = mesh.get_axis_aligned_bounding_box()
        self.rays = o3d.t.geometry.RaycastingScene()
        self.rays.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

        # Mirrors and gravity need the recording, not just the mesh.
        self.folder = path.parent if (path.parent / "trajectory.txt").exists() else None
        self.up = np.array([0, -1.0, 0])
        self.mirrors = []
        self.path_points, self.path_forward = np.zeros((1, 3)), np.array([[0, 0, 1.0]])
        self.flight = None  # seconds along the filmed path while flying it
        if self.folder:
            self.times, self.poses = recording.read_trajectory(
                recording.best_trajectory(self.folder))
            self.camera = recording.Camera(self.folder / "camera.json")
            self.mirrors = mirrors.load(self.folder)
            if (self.folder / "accel.csv").exists():
                self.up = recording.up_direction(self.folder, self.times[0])
            # Since the splat knows nothing about the seconds splat.py left out, skip them.
            views = self.folder / ("crop_views.npz" if path.name == "crop.ply"
                                   else "splat_views.npz")
            skip = 0
            if views.exists():
                views = recording.SplatViews(views)
                skip = views.skip
                if path.name != "cloud_clean.ply":  # the splat and mesh follow the splat's path
                    self.poses = views.correct(self.times, self.poses)
            if self.times[-1] - self.times[0] > skip + FLIGHT_STEP_S:
                self.path_points, self.path_forward = smooth_filmed_path(
                    self.times, self.poses, skip)

        self.points = []
        self.corners = []  # of the mirror being marked
        self.mirror_mode = False
        self.message = ""
        self.drawn = []  # names of overlay geometry in the scene
        self.labels = []
        self.pressed = set()
        self.last_tick = time.monotonic()

        self.window = gui.Application.instance.create_window(str(path), 1600, 900)
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background(BACKGROUND)
        self.widget.scene.view.set_post_processing(False)  # keep the recorded colors
        self.widget.set_on_mouse(self.on_mouse)
        self.window.set_on_key(self.on_key)
        self.window.set_on_tick_event(self.on_tick)
        self.add_mesh(mesh)

        self.splat = SplatImage(splat_path) if splat_path else None
        self.show_splat = False
        if self.splat:
            self.toggle_splat()

        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
        self.panel.add_child(gui.Label(HELP))
        self.readout = gui.Label("")
        self.panel.add_child(self.readout)
        self.window.add_child(self.widget)
        self.window.add_child(self.panel)
        self.window.set_on_layout(self.on_layout)
        self.reset_view()
        self.redraw()

    def on_layout(self, _):
        r = self.window.content_rect
        width = 15 * self.window.theme.font_size
        self.widget.frame = gui.Rect(r.x, r.y, r.width - width, r.height)
        self.panel.frame = gui.Rect(r.get_right() - width, r.y, width, r.height)

    def add_mesh(self, mesh):
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"  # the colors already contain the room's lighting
        self.widget.scene.add_geometry("mesh", mesh, material)

    def toggle_precision(self):
        self.show_precision = not self.show_precision
        shown = self.mesh.vertex_colors
        self.mesh.vertex_colors, self.other_colors = self.other_colors, o3d.utility.Vector3dVector(
            np.array(shown))
        self.widget.scene.remove_geometry("mesh")
        self.add_mesh(self.mesh)
        self.widget.scene.show_geometry("mesh", not self.show_splat)

    def toggle_splat(self):
        self.show_splat = not self.show_splat
        self.splat.last = None
        self.widget.scene.show_geometry("mesh", not self.show_splat)
        if not self.show_splat:
            self.widget.scene.set_background(BACKGROUND)

    def reset_view(self):
        # Start where the filmed path does. The mesh frame is the first camera's:
        # x right, y down, z forward.
        self.flight = None
        self.widget.setup_camera(60, self.bounds, [0, 0, 2])
        self.look(self.path_points[0], self.path_forward[0])

    def look(self, eye, forward):
        # Turn about a point just ahead, so dragging looks around instead of orbiting.
        ahead = eye + 0.1 * forward
        self.widget.look_at(ahead, eye, self.up)
        self.widget.center_of_rotation = ahead

    def on_tick(self):
        now = time.monotonic()
        elapsed, self.last_tick = min(now - self.last_tick, 0.1), now
        if not self.window.is_active_window:
            self.pressed.clear()  # the key release goes to the other window
        steps = [MOVES[k] for k in self.pressed if k in MOVES]
        turn = sum(TURNS[k] for k in self.pressed if k in TURNS)
        if steps or turn:
            self.flight = None
            self.walk(steps, turn, elapsed)
        elif self.flight is not None:
            self.fly(elapsed)
        redrawn = self.show_splat and self.splat.update(self.widget.scene, self.widget.frame)
        return bool(steps or turn or redrawn or self.flight is not None)

    def toggle_flight(self):
        """Stop the flight, or start it from the filmed spot nearest to the camera."""
        if self.flight is not None:
            self.flight = None
            return
        view = np.linalg.inv(np.asarray(self.widget.scene.camera.get_view_matrix()))
        distances = np.linalg.norm(self.path_points - view[:3, 3], axis=1)
        self.flight = distances.argmin() * FLIGHT_STEP_S

    def fly(self, elapsed):
        self.flight += elapsed
        place = self.flight / FLIGHT_STEP_S
        i = int(place)
        if i + 1 >= len(self.path_points):
            self.flight = None
            return
        part = place - i
        self.look((1 - part) * self.path_points[i] + part * self.path_points[i + 1],
                  (1 - part) * self.path_forward[i] + part * self.path_forward[i + 1])

    def walk(self, steps, turn, elapsed):
        speed = WALK_SPEED_M_PER_S * (3 if KEY.LEFT_SHIFT in self.pressed else 1)
        step = np.sum(steps, axis=0) if steps else np.zeros(3)
        self.move(step * speed * elapsed, turn * TURN_SPEED_RAD_PER_S * elapsed)

    def move(self, step, turn=0.0):
        """Move by (forward, right, up) meters, keeping forward and right level,
        then turn left by an angle in radians."""
        view = np.linalg.inv(np.asarray(self.widget.scene.camera.get_view_matrix()))
        eye, forward = view[:3, 3], -view[:3, 2]
        # Looking straight up or down, the top of the view points the way ahead.
        steep = abs(forward @ self.up) > 0.98
        level = view[:3, 1] * -np.sign(forward @ self.up) if steep else forward
        level = level - self.up * (level @ self.up)
        level /= np.linalg.norm(level)
        right = np.cross(level, self.up)
        if steep:  # look_at needs a direction that is not vertical
            forward = forward + 0.2 * level
            forward /= np.linalg.norm(forward)
        forward = cv2.Rodrigues(self.up * turn)[0] @ forward
        self.look(eye + step[0] * level + step[1] * right + step[2] * self.up, forward)

    def pick(self, x, y):
        """Surface point under a pixel of the 3D view, or None."""
        camera = self.widget.scene.camera
        projection = np.asarray(camera.get_projection_matrix())
        to_world = np.linalg.inv(np.asarray(camera.get_view_matrix()))
        ndc_x = 2 * (x + 0.5) / self.widget.frame.width - 1
        ndc_y = 1 - 2 * (y + 0.5) / self.widget.frame.height
        direction = to_world[:3, :3] @ [
            (ndc_x + projection[0, 2]) / projection[0, 0],
            (ndc_y + projection[1, 2]) / projection[1, 1], -1]
        origin = to_world[:3, 3]
        ray = o3d.core.Tensor([[*origin, *direction]], dtype=o3d.core.float32)
        distance = self.rays.cast_rays(ray)["t_hit"].item()
        return origin + distance * direction if np.isfinite(distance) else None

    def on_mouse(self, event):
        if event.type in (gui.MouseEvent.Type.BUTTON_DOWN, gui.MouseEvent.Type.WHEEL):
            self.flight = None
        shift = event.is_modifier_down(gui.KeyModifier.SHIFT)
        if not shift or not event.is_button_down(gui.MouseButton.LEFT):
            return IGNORED
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            point = self.pick(event.x - self.widget.frame.x, event.y - self.widget.frame.y)
            if point is not None:
                self.message = ""
                if self.mirror_mode:
                    self.add_corner(point)
                else:
                    self.points.append(point)
                self.redraw()
        return HANDLED

    def add_corner(self, point):
        self.corners.append(point)
        if len(self.corners) < 4:
            return
        corners, self.corners = self.corners, []
        bend = mirrors.fit_plane(corners)[2]
        if bend > mirrors.MAX_BEND_M:
            self.message = (f"Corners are {bend * 100:.0f} cm off flat.\nClick the frame or wall "
                            "beside\nthe glass, and try again.")
            return
        mirror = mirrors.anchor_to_keyframe(
            corners, self.times, self.poses, self.camera.K, self.camera.size)
        if mirror is None:
            self.message = "The camera never faced this mirror."
            return
        self.mirrors.append(mirror)
        mirrors.save(self.folder, self.mirrors)
        self.message = "Mirror saved. Rerun mesh.py\nto apply it."

    def undo(self):
        if not self.mirror_mode:
            self.points = self.points[:-1]
        elif self.corners:
            self.corners.pop()
        elif self.mirrors:
            self.mirrors.pop()
            mirrors.save(self.folder, self.mirrors)
            self.message = "Last mirror removed. Rerun\nmesh.py to apply."

    def on_key(self, event):
        moving = event.key in MOVES or event.key in TURNS
        if moving or event.key == KEY.LEFT_SHIFT:
            if event.type == gui.KeyEvent.Type.DOWN:
                self.pressed.add(event.key)
            else:
                self.pressed.discard(event.key)
            # Shift must still reach the 3D view for Shift+click.
            return moving
        if event.type != gui.KeyEvent.Type.DOWN:
            return False
        self.message = ""
        if event.key == KEY.BACKSPACE:
            self.undo()
        elif event.key == KEY.C:
            self.points = []
        elif event.key == KEY.R:
            self.reset_view()
        elif event.key == KEY.F:
            self.toggle_flight()
        elif event.key == KEY.G:
            if self.splat:
                self.toggle_splat()
            else:
                self.message = "Run splat.py, then start\nview.py with --splat."
        elif event.key == KEY.V:
            if self.mesh:
                self.toggle_precision()
            else:
                self.message = "Precision is only known for\ncloud_clean.ply, from cloud.py."
        elif event.key == KEY.M:
            if self.folder:
                self.mirror_mode = not self.mirror_mode
                self.corners = []
            else:
                self.message = "Marking mirrors needs a mesh\ninside its recording folder."
        else:
            return False
        self.redraw()
        return True

    def draw(self, name, geometry, shader, color):
        material = rendering.MaterialRecord()
        material.shader = shader
        material.base_color = color
        material.line_width = 3 * self.window.scaling
        self.widget.scene.add_geometry(name, geometry, material)
        self.drawn.append(name)

    def draw_points(self, name, points, color):
        for i, point in enumerate(points):
            marker = o3d.geometry.TriangleMesh.create_sphere(0.012)
            marker.translate(point)
            self.draw(f"{name}{i}", marker, "defaultUnlit", color)

    def draw_line(self, name, points, pairs, color):
        line = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array(points)),
                                    o3d.utility.Vector2iVector(pairs))
        self.draw(name, line, "unlitLine", color)

    def redraw(self):
        for name in self.drawn:
            self.widget.scene.remove_geometry(name)
        for label in self.labels:
            self.widget.remove_3d_label(label)
        self.drawn, self.labels = [], []

        self.draw_points("point", self.points, RULER_COLOR)
        lines = []
        for i, (a, b) in enumerate(zip(self.points[::2], self.points[1::2])):
            text = f"{np.linalg.norm(b - a) * 100:.1f} cm"
            lines.append(f"{i + 1}:  {text}")
            if not np.allclose(a, b):
                self.draw_line(f"line{i}", [a, b], [[0, 1]], RULER_COLOR)
            label = self.widget.add_3d_label((a + b) / 2, text)
            label.color = gui.Color(*RULER_COLOR[:3])
            self.labels.append(label)

        if self.points:
            x, y, z = self.points[-1]
            lines.append(f"Last point, for mesh.py --crop:\n{x:.3f} {y:.3f} {z:.3f}")

        self.draw_points("corner", self.corners, MIRROR_COLOR)
        if self.mirrors:
            world = mirrors.place_in_world(self.mirrors, self.times, self.poses)
            for i, (corners, _) in enumerate(world):
                self.draw_line(f"mirror{i}", corners, [[0, 1], [1, 2], [2, 3], [3, 0]],
                               MIRROR_COLOR)

        if self.mirror_mode:
            status = f"MIRROR MODE\nCorner {len(self.corners) + 1} of 4"
        else:
            status = "RULER MODE"
            if len(self.points) % 2:
                status += "\nPick the second point"
        if self.show_precision:
            status += "\nBlue: many close readings\nRed: few or far readings"
        parts = [status, self.message, f"Mirrors marked: {len(self.mirrors)}",
                 "Measurements\n" + ("\n".join(lines) or "none yet")]
        self.readout.text = "\n\n".join(p for p in parts if p)
        self.window.set_needs_layout()
        self.widget.force_redraw()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="a .ply file or a recording folder")
    parser.add_argument("--splat", action="store_true",
                        help="show the splat next to the mesh")
    parser.add_argument("--splat-file", type=Path, metavar="FILE",
                        help="show this splat instead of the recording's own")
    args = parser.parse_args()
    path = args.path
    if path.is_dir():
        path = path / "mesh.ply"
    if not path.exists():
        maker = "cloud.py" if path.name == "cloud_clean.ply" else "mesh.py"
        raise SystemExit(f"{path} does not exist; run {maker} first")
    name = "crop_splat.ply" if path.name == "crop.ply" else "splat.ply"
    sharp = path.parent / "crop_sharp.ply"  # from polish.py
    if path.name == "crop.ply" and sharp.exists():
        if sharp.stat().st_mtime > path.stat().st_mtime:
            name = sharp.name
    splat_path = args.splat_file or (path.parent / name if args.splat else None)
    if splat_path and not splat_path.exists():
        raise SystemExit(f"{splat_path} does not exist; run splat.py first")
    gui.Application.instance.initialize()
    viewer = Viewer(path, splat_path)  # noqa: F841 - keep a reference while the app runs
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
