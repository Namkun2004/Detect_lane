"""Unit tests for line following modules."""

import unittest
import numpy as np
import cv2

from config import Params
from preprocess import preprocess
from segment import SEGMENTERS, segment_otsu, segment_adaptive, segment_hsv
from locate import find_line
from detector import LineDetector, Result
from debug import draw_overlay, stack_views


class TestLineFollowPipeline(unittest.TestCase):

    def setUp(self):
        self.params = Params(
            roi_top=0.5,
            roi_bottom=1.0,
            roi_left=0.1,
            roi_right=0.9,
            blur_ksize=3,
            invert_binary=True
        )
        # Tạo ảnh giả lập: nền trắng (255) có vạch đen (0) ở giữa
        self.frame = np.full((480, 640, 3), 255, dtype=np.uint8)
        # Vẽ line đen rộng 20px ở x = 320 từ y = 200 đến 480
        cv2.line(self.frame, (320, 200), (320, 480), (0, 0, 0), 20)

    def test_params_serialization(self):
        p = Params()
        d = p.to_dict()
        p2 = Params.from_dict(d)
        self.assertEqual(p.segment_method, p2.segment_method)
        self.assertEqual(p.blur_ksize, p2.blur_ksize)

    def test_preprocess(self):
        roi_bgr, gray = preprocess(self.frame, self.params)
        self.assertIsNotNone(roi_bgr)
        self.assertIsNotNone(gray)
        # Chiều cao ROI: 480 * 0.5 = 240
        # Chiều rộng ROI: 640 * 0.8 = 512
        self.assertEqual(roi_bgr.shape[:2], (240, 512))
        self.assertEqual(gray.shape, (240, 512))

    def test_segmenters(self):
        roi_bgr, gray = preprocess(self.frame, self.params)

        for name in ["otsu", "adaptive", "hsv"]:
            self.assertIn(name, SEGMENTERS)
            seg_func = SEGMENTERS[name]
            mask = seg_func(gray, roi_bgr, self.params)
            self.assertEqual(mask.shape, gray.shape)
            self.assertEqual(mask.dtype, np.uint8)
            # Line đen trên nền trắng + invert_binary=True -> mask phải có điểm trắng 255
            self.assertGreater(np.sum(mask == 255), 0)

    def test_locate(self):
        roi_bgr, gray = preprocess(self.frame, self.params)
        mask = segment_otsu(gray, roi_bgr, self.params)
        loc = find_line(mask, self.params)
        self.assertIsNotNone(loc)
        cx, cy = loc
        # Line ở giữa frame x=320, roi_left = 64px -> trong ROI tâm x xấp xỉ 320 - 64 = 256
        self.assertAlmostEqual(cx, 256.0, delta=10.0)

    def test_detector_process(self):
        detector = LineDetector(self.params)
        result = detector.process(self.frame)
        self.assertIsInstance(result, Result)
        self.assertTrue(result.detected)
        self.assertIsNotNone(result.cx_global)
        self.assertAlmostEqual(result.cx_global, 320.0, delta=10.0)
        self.assertIsNotNone(result.error)

    def test_debug_draw_and_stack(self):
        detector = LineDetector(self.params)
        result = detector.process(self.frame)
        overlay = draw_overlay(self.frame, result, self.params)
        self.assertEqual(overlay.shape, self.frame.shape)

        stacked = stack_views(result, overlay)
        self.assertIsNotNone(stacked)
        self.assertEqual(len(stacked.shape), 3)


if __name__ == "__main__":
    unittest.main()

