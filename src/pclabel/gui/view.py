"""The 3D view: draws a :class:`~pclabel.app.LabelApp` in a PyVista plotter and turns mouse input into
selections and count clicks.

Works with any PyVista plotter that has an interactor: the window's embedded ``QtInteractor`` or an
off-screen ``pyvista.Plotter`` (tests, and Qt platforms without OpenGL).

VTK caveats kept from the first version of the tool:

* VTK's built-in one-letter shortcuts (3 = stereo, e/q = quit, p = pick, s = surface, ...) are
  muted on both interactor styles; every key of the tool is a Qt action instead.
* The rotate style, the rubber-band style and the polygon (lasso) style all live for the whole
  session, and the switch back to rotating never happens inside a style's own event handler: doing
  that freed the style while VTK was still running it and crashed the window on Windows. A polygon
  closed by a double-click (inside the lasso style's handler) therefore goes back to rotating on
  the next click or key, like the rectangle.
* The lasso style is a trackball style whose left button is taken over by observers, so left drags
  never rotate while a polygon is drawn; right drag and the wheel still zoom, middle drag pans.
"""
from __future__ import annotations

import numpy as np

from pclabel.app import MARKER_MM, MARKER_RGB
from pclabel.core import COUNT_KINDS


class VtkView:
    def __init__(self, plotter, on_rectangle=None, on_click=None, on_polygon=None):
        self.plotter = plotter
        self.on_rectangle = on_rectangle      # (x0, y0, x1, y1, remove) -> None
        self.on_click = on_click              # (x, y, shift) -> None; only while clicks are wanted
        self.on_polygon = on_polygon          # ((K, 2) display corners, remove) -> None
        self.counting = lambda: False         # the window tells the view when clicks count (count / wand)
        self.rect_armed = False               # rubber-band style active
        self.rect_remove = False
        self.poly_armed = False               # lasso style active
        self.poly_remove = False
        self.poly = []                        # corners so far, display pixels
        self.on_poly_change = None            # () -> None: a corner was added or removed
        self._poly_actor = None
        self._restore_pending = False
        self._press_xy = None
        self._bound = False

    # -- View protocol (used by LabelApp) -----------------------------------------------------
    @property
    def render_window(self):
        return self.plotter.render_window

    def size(self) -> tuple[int, int]:
        w, h = self.render_window.GetSize()
        return int(w), int(h)

    def camera_matrix(self) -> np.ndarray:
        ren = self.plotter.renderer
        m = ren.GetActiveCamera().GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
        return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])

    def zbuffer(self, w: int, h: int) -> np.ndarray:
        """Raw depth buffer in [0, 1], row 0 = bottom (same convention as display coordinates)."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        markers = [a for name, a in self.plotter.renderer.actors.items() if name.startswith("marker-")]
        if self._poly_actor is not None and self._poly_actor.GetVisibility():
            markers.append(self._poly_actor)  # nor the polygon being drawn
        for a in markers:                     # count markers must not hide the voxels under them
            a.SetVisibility(False)
        self._render_now()
        grab = vtkWindowToImageFilter()
        grab.SetInput(self.render_window)
        grab.SetInputBufferTypeToZBuffer()
        grab.ReadFrontBufferOff()
        grab.Update()
        img = grab.GetOutput()
        gw, gh, _ = img.GetDimensions()
        z = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(gh, gw).copy()
        for a in markers:
            a.SetVisibility(True)
        if markers:
            self._render_now()
        return z if (gw, gh) == (w, h) else z[:h, :w]

    def _render_now(self) -> None:
        """Render synchronously (the Qt plotter otherwise renders through a signal)."""
        ensure = getattr(self.plotter, "_ensure_initialized", None)
        if ensure is not None:
            ensure()
        self.render_window.Render()

    # -- drawing --------------------------------------------------------------------------------
    def draw(self, app, reset_camera: bool = False) -> None:
        import pyvista as pv
        p = self.plotter
        if app is None:
            p.remove_actor("cloud")
            for kind in COUNT_KINDS:
                p.remove_actor(f"marker-{kind}")
            self.render()
            return
        idx = np.flatnonzero(app.shown())
        cloud = pv.PolyData(app.vox.centres[idx]) if len(idx) else pv.PolyData(app.vox.centres[:1] * np.nan)
        cloud["rgb"] = app.colours()[idx] if len(idx) else np.zeros((1, 3), np.uint8)
        p.add_points(cloud, scalars="rgb", rgb=True, point_size=app.point_size, name="cloud",
                     reset_camera=False, pickable=False)
        for kind in COUNT_KINDS:
            pts = np.asarray(app.counts.markers[kind], float).reshape(-1, 3)
            if len(pts):
                # real sphere meshes (point sprites as spheres did not render on every OpenGL)
                radius = MARKER_MM * (1.5 if kind == "plant" else 1.0)
                balls = pv.PolyData(pts).glyph(geom=pv.Sphere(radius=radius, theta_resolution=12,
                                                              phi_resolution=12), scale=False, orient=False)
                p.add_mesh(balls, color=MARKER_RGB[kind], name=f"marker-{kind}",
                           reset_camera=False, pickable=False, smooth_shading=True)
            else:
                p.remove_actor(f"marker-{kind}")
        if reset_camera:
            self.reset_camera()
        self.render()

    def reset_camera(self) -> None:
        self.plotter.reset_camera()
        self.plotter.view_xz()

    def render(self) -> None:
        self.plotter.render()

    # -- interaction ----------------------------------------------------------------------------
    @staticmethod
    def mute_vtk_keys(style) -> None:
        """Disable VTK's built-in one-letter shortcuts (3 = stereo, p = pick, s = surface, ...).

        A style with its own CharEvent observer calls that observer instead of its default OnChar.
        This leaves the interactor's observers intact; removing those (an earlier approach) made
        the window crash intermittently on Windows.
        """
        if not style.HasObserver("CharEvent"):
            style.AddObserver("CharEvent", lambda *_: None)

    @property
    def iren(self):
        return self.plotter.iren.interactor

    def bind(self) -> None:
        """Install both interactor styles and the mouse observers (once per plotter)."""
        if self._bound:
            return
        self._bound = True
        from vtkmodules.vtkInteractionStyle import (vtkInteractorStyleRubberBand2D,
                                                    vtkInteractorStyleTrackballCamera)
        p = self.plotter
        p.iren.clear_key_event_callbacks()        # PyVista's own keys (q closes, v, b, C, ...)
        self.rotate_style = p.iren.style          # PyVista's default style (kept referenced)
        self.mute_vtk_keys(self.rotate_style)
        self.rubber_style = vtkInteractorStyleRubberBand2D()
        self.mute_vtk_keys(self.rubber_style)
        self.rubber_style.AddObserver("SelectionChangedEvent", self._on_rectangle)
        self.lasso_style = vtkInteractorStyleTrackballCamera()
        self.mute_vtk_keys(self.lasso_style)
        # observers replace the style's own left-button handling: a left drag never rotates
        self.lasso_style.AddObserver("LeftButtonPressEvent", self._on_poly_press)
        self.lasso_style.AddObserver("LeftButtonReleaseEvent", lambda *_: None)
        self.iren.AddObserver("MouseMoveEvent", self._on_poly_move, 0.9)
        # a double-click (a press with a repeat count, or VTK's own double-click event) never reaches
        # the style's press observer, so it is caught on the interactor
        self.iren.AddObserver("LeftButtonDoubleClickEvent", self._on_double_click, 0.9)
        # runs before the active style sees the click (higher priority), outside its handler
        self.iren.AddObserver("LeftButtonPressEvent", self.restore_rotate, 1.0)
        self.iren.AddObserver("LeftButtonPressEvent", self._on_press, 0.9)
        # PyVista's style consumes the release on the interactor, so listen on the style itself
        # (alongside PyVista's own observer, which still ends the rotation)
        self.rotate_style.AddObserver("LeftButtonReleaseEvent", self._on_release, 1.0)

    def _set_style(self, style) -> None:
        self.mute_vtk_keys(style)
        self.iren.SetInteractorStyle(style)

    def start_rectangle(self, remove: bool = False) -> None:
        self.cancel_polygon()
        self._restore_pending = False
        self.rect_remove = remove
        self.rect_armed = True
        self._set_style(self.rubber_style)

    def _on_rectangle(self, style, _event) -> None:
        (x0, y0), (x1, y1) = style.GetStartPosition(), style.GetEndPosition()
        if abs(x1 - x0) < 3 and abs(y1 - y0) < 3:   # a click, not a drag: keep waiting for a drag
            return
        if self.on_rectangle is not None:
            self.on_rectangle(x0, y0, x1, y1, self.rect_remove)
        self._restore_pending = True              # back to rotating on the next click or key

    def restore_rotate(self, *_args) -> None:
        if self._restore_pending:
            self._restore_pending = False
            self.rect_armed = False
            self.poly_armed = False
            self._set_style(self.rotate_style)

    def disarm(self) -> None:
        """Leave rectangle or polygon mode from outside VTK's handlers (Esc, an action, a new pot)."""
        self.poly = []
        self._draw_poly()
        if self.rect_armed or self.poly_armed:
            self._restore_pending = True
            self.restore_rotate()

    # -- polygon (lasso) ---------------------------------------------------------------------------
    @property
    def poly_drawing(self) -> bool:
        """A polygon is being drawn (armed and not yet closed)."""
        return self.poly_armed and not self._restore_pending

    def start_polygon(self, remove: bool = False) -> None:
        """Arm the lasso: left clicks add corners (call from outside VTK's handlers: a Qt action)."""
        self.rect_armed = False
        self._restore_pending = False
        self.poly_remove = remove
        self.poly_armed = True
        self.poly = []
        self._draw_poly()
        self._set_style(self.lasso_style)

    def cancel_polygon(self) -> None:
        if self.poly_armed:
            self.disarm()

    def close_polygon(self) -> bool:
        """Close the polygon and hand its corners to ``on_polygon``. False if it has < 3 corners."""
        if not self.poly_drawing or len(self.poly) < 3:
            return False
        corners = np.array(self.poly, float)
        self.poly = []
        self._draw_poly()
        self._restore_pending = True              # back to rotating on the next click or key
        if self.on_polygon is not None:
            self.on_polygon(corners, self.poly_remove)
        return True

    def undo_corner(self) -> None:
        if self.poly_drawing and self.poly:
            self.poly.pop()
            self._draw_poly()
            self.render()

    def _on_double_click(self, *_args) -> None:
        """Double-click while drawing closes the polygon (its first click placed the last corner)."""
        if self.poly_drawing:
            self.close_polygon()

    def _on_poly_press(self, *_args) -> None:
        if not self.poly_drawing or self.iren.GetRepeatCount() > 0:
            return
        x, y = self.iren.GetEventPosition()
        if not self.poly or (abs(x - self.poly[-1][0]) > 1 or abs(y - self.poly[-1][1]) > 1):
            self.poly.append((float(x), float(y)))
        self._draw_poly()
        self.render()
        if self.on_poly_change is not None:
            self.on_poly_change()

    def _on_poly_move(self, *_args) -> None:
        if self.poly_drawing and self.poly:
            self._draw_poly(self.iren.GetEventPosition())
            self.render()

    def _draw_poly(self, cursor=None) -> None:
        """Overlay: the corners, their edges, and a rubber edge to the cursor closing the shape."""
        if not self.poly:
            if self._poly_actor is not None:
                self._poly_actor.SetVisibility(False)
            return
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D
        corners = list(self.poly) + ([tuple(cursor)] if cursor is not None else [])
        pts = vtkPoints()
        for x, y in corners:
            pts.InsertNextPoint(float(x), float(y), 0.0)
        lines = vtkCellArray()
        k = len(corners)
        if k > 1:                                   # closed outline from three corners on
            lines.InsertNextCell(k + 1 if k > 2 else k)
            for i in list(range(k)) + ([0] if k > 2 else []):
                lines.InsertCellPoint(i)
        verts = vtkCellArray()
        for i in range(len(self.poly)):
            verts.InsertNextCell(1)
            verts.InsertCellPoint(i)
        pd = vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(lines)
        pd.SetVerts(verts)
        if self._poly_actor is None:
            self._poly_mapper = vtkPolyDataMapper2D()
            self._poly_mapper.SetInputData(pd)
            self._poly_actor = vtkActor2D()
            self._poly_actor.SetMapper(self._poly_mapper)
            prop = self._poly_actor.GetProperty()
            prop.SetColor(1.0, 0.0, 1.0)
            prop.SetLineWidth(2)
            prop.SetPointSize(7)
            self.plotter.renderer.add_actor(self._poly_actor, name="pclabel-polygon", reset_camera=False,
                                            pickable=False)
        self._poly_mapper.SetInputData(pd)
        self._poly_actor.SetVisibility(True)

    def _on_press(self, *_args) -> None:
        self._press_xy = self.iren.GetEventPosition()
        if self.iren.GetRepeatCount() > 0:
            self._on_double_click()

    def _on_release(self, *_args) -> None:
        """A click (not a drag) while counting places or removes a marker; with the wand it grows a
        region (shift-click: removes it)."""
        if not self.counting() or self._press_xy is None:
            return
        if self.iren.GetInteractorStyle() is not self.rotate_style:   # a selection rectangle is in progress
            return
        x, y = self.iren.GetEventPosition()
        x0, y0 = self._press_xy
        self._press_xy = None
        if abs(x - x0) > 3 or abs(y - y0) > 3:
            return                                               # a drag: the view was rotated
        if self.on_click is not None:
            self.on_click(x, y, bool(self.iren.GetShiftKey()))
