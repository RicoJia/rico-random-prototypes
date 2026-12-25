"""View a mesh and measure distances on it.

Shift+click two points to measure. Backspace undoes the last point, C clears,
R resets the view.
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

HELP = ("Shift+click: ruler point\nBackspace: undo point\nC: clear   R: reset view\n\n"
        "Drag: rotate\nCtrl+drag: pan\nWheel: zoom")


class Viewer:
    def __init__(self, path):
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not len(mesh.triangles):
            raise SystemExit(f"No mesh in {path}")
        self.bounds = mesh.get_axis_aligned_bounding_box()
        self.rays = o3d.t.geometry.RaycastingScene()
        self.rays.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.points = []
        self.drawn = []  # names of ruler geometry in the scene
        self.labels = []

        self.window = gui.Application.instance.create_window(str(path), 1600, 900)
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background([0.15, 0.15, 0.15, 1])
        self.widget.scene.view.set_post_processing(False)  # keep the recorded colors
        self.widget.set_on_mouse(self.on_mouse)
        self.widget.set_on_key(self.on_key)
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
        width = 13 * self.window.theme.font_size
        self.widget.frame = gui.Rect(r.x, r.y, r.width - width, r.height)
        self.panel.frame = gui.Rect(r.get_right() - width, r.y, width, r.height)

    def reset_view(self):
        # Start where the recording did. The mesh frame is the first camera's:
        # x right, y down, z forward.
        self.widget.setup_camera(60, self.bounds, [0, 0, 2])
        self.widget.look_at([0, 0, 2], [0, 0, 0], [0, -1, 0])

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
            return gui.Widget.EventCallbackResult.IGNORED
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            point = self.pick(event.x - self.widget.frame.x, event.y - self.widget.frame.y)
            if point is not None:
                self.points.append(point)
                self.redraw()
        return gui.Widget.EventCallbackResult.CONSUMED

    def on_key(self, event):
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.BACKSPACE:
            self.points = self.points[:-1]
        elif event.key == gui.KeyName.C:
            self.points = []
        elif event.key == gui.KeyName.R:
            self.reset_view()
        else:
            return gui.Widget.EventCallbackResult.IGNORED
        self.redraw()
        return gui.Widget.EventCallbackResult.CONSUMED

    def draw(self, name, geometry, shader):
        material = rendering.MaterialRecord()
        material.shader = shader
        material.base_color = [1, 0.85, 0, 1]
        material.line_width = 3 * self.window.scaling
        self.widget.scene.add_geometry(name, geometry, material)
        self.drawn.append(name)

    def redraw(self):
        for name in self.drawn:
            self.widget.scene.remove_geometry(name)
        for label in self.labels:
            self.widget.remove_3d_label(label)
        self.drawn, self.labels = [], []

        for i, point in enumerate(self.points):
            marker = o3d.geometry.TriangleMesh.create_sphere(0.012)
            marker.translate(point)
            self.draw(f"point{i}", marker, "defaultUnlit")
        lines = []
        for i, (a, b) in enumerate(zip(self.points[::2], self.points[1::2])):
            text = f"{np.linalg.norm(b - a) * 100:.1f} cm"
            lines.append(f"{i + 1}:  {text}")
            if not np.allclose(a, b):
                line = o3d.geometry.LineSet(o3d.utility.Vector3dVector([a, b]),
                                            o3d.utility.Vector2iVector([[0, 1]]))
                self.draw(f"line{i}", line, "unlitLine")
            label = self.widget.add_3d_label((a + b) / 2, text)
            label.color = gui.Color(1, 0.85, 0)
            self.labels.append(label)
        if len(self.points) % 2:
            lines.append("Pick the second point")
        self.readout.text = "Measurements\n" + ("\n".join(lines) or "none yet")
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
    viewer = Viewer(path)  # keep a reference while the app runs
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
