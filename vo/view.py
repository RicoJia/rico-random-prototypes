"""View a mesh, measure distances on it, and mark mirrors.

Walk with W A S D. The arrow keys move up and down and turn left and right.
Shift+click two points to measure. Press M to mark mirrors: Shift+click the four corners of
each one, then rerun mesh.py.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

import evaluate
import mirrors
import vo

HELP = """W A S D: walk
Up / Down: move up, down
Left / Right: look left, right
Hold Shift: move faster
Drag: look    Ctrl+drag: pan
Wheel: zoom    R: reset view

Shift+click: place a point
Backspace: undo
C: clear measurements
M: ruler / mirror mode"""
SPEED = 1.5  # meters per second
TURN_SPEED = np.radians(60)  # per second
RULER_COLOR = [1, 0.85, 0, 1]
MIRROR_COLOR = [0, 0.9, 1, 1]
HANDLED = gui.Widget.EventCallbackResult.CONSUMED
IGNORED = gui.Widget.EventCallbackResult.IGNORED
KEY = gui.KeyName
MOVES = {KEY.W: (1, 0, 0), KEY.S: (-1, 0, 0), KEY.D: (0, 1, 0), KEY.A: (0, -1, 0),
         KEY.UP: (0, 0, 1), KEY.DOWN: (0, 0, -1)}  # forward, right, up
TURNS = {KEY.LEFT: 1, KEY.RIGHT: -1}  # counterclockwise seen from above


class Viewer:
    def __init__(self, path):
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not len(mesh.triangles):
            raise SystemExit(f"No mesh in {path}")
        self.bounds = mesh.get_axis_aligned_bounding_box()
        self.rays = o3d.t.geometry.RaycastingScene()
        self.rays.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

        # Mirrors and gravity need the recording, not just the mesh.
        self.folder = path.parent if (path.parent / "trajectory.txt").exists() else None
        self.up = np.array([0, -1.0, 0])
        self.mirrors = []
        if self.folder:
            self.times, self.poses = evaluate.pose_matrices(evaluate.best_trajectory(self.folder))
            self.camera = vo.Camera(self.folder / "camera.json")
            self.mirrors = mirrors.load(self.folder)
            if (self.folder / "accel.csv").exists():
                self.up = vo.up_direction(self.folder, self.times[0])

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
        self.widget.scene.set_background([0.15, 0.15, 0.15, 1])
        self.widget.scene.view.set_post_processing(False)  # keep the recorded colors
        self.widget.set_on_mouse(self.on_mouse)
        self.window.set_on_key(self.on_key)
        self.window.set_on_tick_event(self.on_tick)
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"  # the colors already contain the room's lighting
        self.widget.scene.add_geometry("mesh", mesh, material)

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

    def reset_view(self):
        # Start where the recording did. The mesh frame is the first camera's:
        # x right, y down, z forward.
        self.widget.setup_camera(60, self.bounds, [0, 0, 2])
        self.look(np.zeros(3), np.array([0, 0, 1.0]))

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
        if not steps and not turn:
            return False
        speed = SPEED * (3 if KEY.LEFT_SHIFT in self.pressed else 1)
        step = np.sum(steps, axis=0) if steps else np.zeros(3)
        self.move(step * speed * elapsed, turn * TURN_SPEED * elapsed)
        return True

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
        bend = mirrors.plane(corners)[2]
        if bend > mirrors.MAX_BEND:
            self.message = (f"Corners are {bend * 100:.0f} cm off flat.\nClick the frame or wall "
                            "beside\nthe glass, and try again.")
            return
        mirror = mirrors.anchor(corners, self.times, self.poses, self.camera.K, self.camera.size)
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

        self.draw_points("corner", self.corners, MIRROR_COLOR)
        if self.mirrors:
            world = mirrors.in_world(self.mirrors, self.times, self.poses)
            for i, (corners, _) in enumerate(world):
                self.draw_line(f"mirror{i}", corners, [[0, 1], [1, 2], [2, 3], [3, 0]],
                               MIRROR_COLOR)

        if self.mirror_mode:
            status = f"MIRROR MODE\nCorner {len(self.corners) + 1} of 4"
        else:
            status = "RULER MODE"
            if len(self.points) % 2:
                status += "\nPick the second point"
        parts = [status, self.message, f"Mirrors marked: {len(self.mirrors)}",
                 "Measurements\n" + ("\n".join(lines) or "none yet")]
        self.readout.text = "\n\n".join(p for p in parts if p)
        self.window.set_needs_layout()
        self.widget.force_redraw()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="a .ply file or a recording folder")
    path = parser.parse_args().path
    if path.is_dir():
        path = path / "mesh.ply"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; run mesh.py first")
    gui.Application.instance.initialize()
    viewer = Viewer(path)  # noqa: F841 - keep a reference while the app runs
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
