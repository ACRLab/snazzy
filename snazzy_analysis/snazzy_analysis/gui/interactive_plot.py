from PyQt6.QtCore import QEvent, QPointF, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication
import pyqtgraph as pg


class InteractivePlotWidget(pg.PlotWidget):
    """A PlotWidget that emits custom signals for CTRL + click and SHIFT + click."""

    add_peak_fired = pyqtSignal(float, float)
    remove_peak_fired = pyqtSignal(float, float)
    peak_edit_hovered = pyqtSignal(float, str)
    peak_edit_hover_ended = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._last_mouse_pos = None
        self._peak_edit_mode = None
        self._application = QApplication.instance()
        if self._application is not None:
            self._application.installEventFilter(self)

    def mousePressEvent(self, ev):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        super().mousePressEvent(ev)
        if ev.button() == Qt.MouseButton.LeftButton:
            x, y = self._map_mouse_position(ev)

            modifier = QApplication.keyboardModifiers()
            if modifier == Qt.KeyboardModifier.ShiftModifier:
                self.add_peak_fired.emit(x, y)
            elif modifier == Qt.KeyboardModifier.ControlModifier:
                self.remove_peak_fired.emit(x, y)

    def mouseMoveEvent(self, ev):
        super().mouseMoveEvent(ev)
        self._last_mouse_pos = ev.pos()
        self._emit_peak_edit_hover(self._last_mouse_pos, ev.modifiers())

    def leaveEvent(self, ev):
        self._last_mouse_pos = None
        self._end_peak_edit_hover()
        super().leaveEvent(ev)

    def eventFilter(self, obj, ev):
        if ev.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            cursor_is_inside = self._last_mouse_pos is not None
            if cursor_is_inside and ev.key() in (
                Qt.Key.Key_Shift,
                Qt.Key.Key_Control,
            ):
                if ev.type() == QEvent.Type.KeyPress:
                    modifier = (
                        Qt.KeyboardModifier.ShiftModifier
                        if ev.key() == Qt.Key.Key_Shift
                        else Qt.KeyboardModifier.ControlModifier
                    )
                    self._emit_peak_edit_hover(self._last_mouse_pos, modifier)
                else:
                    self._end_peak_edit_hover()

        return super().eventFilter(obj, ev)

    def closeEvent(self, ev):
        if self._application is not None:
            self._application.removeEventFilter(self)
        super().closeEvent(ev)

    def _emit_peak_edit_hover(self, mouse_pos, modifiers=None):
        if mouse_pos is None:
            self._end_peak_edit_hover()
            return

        mouse_point = self.getPlotItem().vb.mapSceneToView(QPointF(mouse_pos))
        modifier = modifiers or QApplication.keyboardModifiers()
        if modifier == Qt.KeyboardModifier.ShiftModifier:
            self._peak_edit_mode = "add"
            self.peak_edit_hovered.emit(mouse_point.x(), "add")
        elif modifier == Qt.KeyboardModifier.ControlModifier:
            self._peak_edit_mode = "remove"
            self.peak_edit_hovered.emit(mouse_point.x(), "remove")
        else:
            self._end_peak_edit_hover()

    def _end_peak_edit_hover(self):
        if self._peak_edit_mode is not None:
            self._peak_edit_mode = None
            self.peak_edit_hover_ended.emit()

    def _map_mouse_position(self, ev):
        plot_item = self.getPlotItem()
        mouse_point = plot_item.vb.mapSceneToView(QPointF(ev.pos()))
        return mouse_point.x(), mouse_point.y()

    def get_items(self):
        """Returns the list of `QGraphicsItem` associated to this PlotWidget."""
        return super().items()
