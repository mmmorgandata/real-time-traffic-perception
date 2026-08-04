import unittest

import numpy as np
import torch

from deep_sort.deep_sort.sort.iou_matching import ciou
from models.common import GSConv, SimAM
from models.yolo import Model
from utils.distance import collision_risk, estimate_distance_m, estimate_speed_kmh, time_to_collision_s
from utils.loss import WiseIoULoss


class ImprovedDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model("models/improved_yolov8s_slimneck.yaml")

    def test_model_contains_thesis_modules_and_runs(self):
        self.assertTrue(any(isinstance(module, GSConv) for module in self.model.modules()))
        self.assertTrue(any(isinstance(module, SimAM) for module in self.model.modules()))
        self.model.train()
        outputs = self.model(torch.randn(1, 3, 128, 128))
        self.assertEqual(len(outputs), 3)
        self.assertEqual(outputs[0].shape[-1], 10)  # x, y, w, h, objectness + five classes

    def test_wise_iou_prefers_aligned_boxes(self):
        loss_fn = WiseIoULoss()
        target = torch.tensor([[10.0, 10.0, 4.0, 4.0]])
        aligned = torch.tensor([[10.0, 10.0, 4.0, 4.0]])
        displaced = torch.tensor([[16.0, 16.0, 4.0, 4.0]])
        aligned_loss, aligned_iou = loss_fn(aligned, target)
        displaced_loss, displaced_iou = loss_fn(displaced, target)
        self.assertLess(aligned_loss.item(), displaced_loss.item())
        self.assertGreater(aligned_iou.item(), displaced_iou.item())


class TrackingAssociationTests(unittest.TestCase):
    def test_ciou_preserves_distance_information_without_overlap(self):
        reference = np.array([0.0, 0.0, 10.0, 10.0])
        candidates = np.array([
            [11.0, 0.0, 10.0, 10.0],
            [50.0, 0.0, 10.0, 10.0],
        ])
        scores = ciou(reference, candidates)
        self.assertEqual(float(scores[0] < 0), 1.0)
        self.assertGreater(scores[0], scores[1])


class GeometryTests(unittest.TestCase):
    def test_pinhole_distance(self):
        self.assertAlmostEqual(estimate_distance_m(100, "car", focal_length_px=500), 7.5)

    def test_speed_and_collision_risk(self):
        speed = estimate_speed_kmh(10, 100, 2.0, fps=25, frame_interval=5, perspective_scale=1.0)
        self.assertAlmostEqual(speed, 3.6)
        self.assertAlmostEqual(time_to_collision_s(10, 36), 1.0)
        self.assertEqual(collision_risk(10, 36, braking_time_s=3.0)[0], "High risk")


if __name__ == "__main__":
    unittest.main()
