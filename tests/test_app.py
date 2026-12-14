import unittest
import numpy as np

from face_detection import FaceDetector
from face_warp import FaceWarpController, WarpMode
from filters import FilterManager, FilterType
from overlays import OverlayController, OverlayType
from ui import UIManager


def _make_dummy_landmarks(w: int = 1280, h: int = 720) -> np.ndarray:
    """Create a synthetic 468-landmark face array."""
    lm = np.zeros((468, 3), dtype=np.float32)
    lm[:, 0] = w * 0.5
    lm[:, 1] = h * 0.5
    lm[33] = [w * 0.42, h * 0.44, 0.0]
    lm[133] = [w * 0.46, h * 0.44, 0.0]
    lm[362] = [w * 0.54, h * 0.44, 0.0]
    lm[263] = [w * 0.58, h * 0.44, 0.0]
    lm[234] = [w * 0.36, h * 0.50, 0.0]
    lm[454] = [w * 0.64, h * 0.50, 0.0]
    lm[10] = [w * 0.50, h * 0.30, 0.0]
    lm[152] = [w * 0.50, h * 0.72, 0.0]
    lm[1] = [w * 0.50, h * 0.54, 0.0]
    lm[61] = [w * 0.45, h * 0.62, 0.0]
    lm[291] = [w * 0.55, h * 0.62, 0.0]
    return lm


class TestFaceFilterStudio(unittest.TestCase):
    def test_detector_handles_empty_frame(self):
        detector = FaceDetector()
        try:
            self.assertEqual(detector.detect(np.array([], dtype=np.uint8)), [])
        finally:
            detector.close()

    def test_all_filters_preserve_shape(self):
        fm = FilterManager()
        frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        for ft in FilterType:
            fm.set_filter(ft)
            out = fm.apply(frame)
            self.assertEqual(out.shape, frame.shape)

    def test_overlay_scaling_and_switching(self):
        oc = OverlayController()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        lm = _make_dummy_landmarks()
        for ot in OverlayType:
            oc.set_overlay(ot)
            out = oc.apply(frame, lm)
            self.assertEqual(out.shape, frame.shape)

    def test_warp_controller_none_passthrough(self):
        wc = FaceWarpController()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        lm = _make_dummy_landmarks(320, 240)
        wc.warper.set_mode(WarpMode.NONE)
        out = wc.apply(frame, lm)
        self.assertTrue(np.array_equal(out, frame))

    def test_ui_manager_hud_and_tray(self):
        ui = UIManager()
        ui.preset_tray.set_items("filter", [(f.value, f) for f in FilterType])
        ui.preset_tray.toggle_category("filter")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = ui.draw(frame)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(len(ui.preset_tray.chips), len(list(FilterType)))

        ui.toggle_hud()
        out_hidden = ui.draw(frame)
        self.assertEqual(out_hidden.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
