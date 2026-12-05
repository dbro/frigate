"""Tests for superclass tracking (objects.track_class_groups) in NorfairTracker."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from frigate.config import CameraConfig
from frigate.track.norfair_tracker import NorfairTracker


def _make_camera_config(track_class_groups: list[list[str]]):
    return CameraConfig.model_validate(
        {
            "name": "front_door",
            "ffmpeg": {
                "inputs": [
                    {"path": "rtsp://example/stream", "roles": ["detect"]}
                ]
            },
            "detect": {
                "width": 640,
                "height": 480,
                "fps": 5,
                "min_initialized": 2,
                "max_disappeared": 5,
                "stationary": {"threshold": 50},
            },
            "objects": {
                "track": ["person", "bicycle", "dog", "cat"],
                "track_class_groups": track_class_groups,
            },
        }
    )


def _make_ptz_metrics():
    return SimpleNamespace(autotracker_enabled=SimpleNamespace(value=False))


class TestTrackClassGroups(unittest.TestCase):
    def test_grouped_dog_cat_flicker_stays_single_track_and_uses_cumulative_score(
        self,
    ) -> None:
        cam_cfg = _make_camera_config([["dog", "cat"]])
        tracker = NorfairTracker(cam_cfg, _make_ptz_metrics())

        # Same physical animal moving slightly right while flickering dog/cat:
        # frame 1: dog 0.80, frame 2: cat 0.85 (single noisy spike),
        # frame 3: dog 0.78, frame 4: dog 0.79 -> cumulative dog=2.37 vs cat=0.85
        frames = [
            (100.0, [("dog", 0.80, [100, 200, 180, 280], 6400, 1.0, [0, 0, 320, 320])]),
            (100.2, [("cat", 0.85, [104, 200, 184, 280], 6400, 1.0, [0, 0, 320, 320])]),
            (100.4, [("dog", 0.78, [108, 200, 188, 280], 6400, 1.0, [0, 0, 320, 320])]),
            (100.6, [("dog", 0.79, [112, 200, 192, 280], 6400, 1.0, [0, 0, 320, 320])]),
        ]
        for ts, dets in frames:
            tracker.match_and_update(f"frame-{ts}", ts, dets)

        # Must be a single unified track, not split into dog + cat
        self.assertEqual(len(tracker.tracked_objects), 1)
        obj = next(iter(tracker.tracked_objects.values()))
        # Reported label is a real class name ("dog"), never "__group__:0",
        # and cumulative score (2.37 vs 0.85) beats the single 0.85 cat spike.
        self.assertEqual(obj["label"], "dog")

    def test_ungrouped_overlapping_person_and_bicycle_stay_separate_tracks(
        self,
    ) -> None:
        cam_cfg = _make_camera_config([["dog", "cat"]])
        tracker = NorfairTracker(cam_cfg, _make_ptz_metrics())

        # Cyclist: overlapping person and bicycle on every frame
        for i in range(4):
            ts = 200.0 + i * 0.2
            dx = i * 5
            dets = [
                ("person", 0.90, [100 + dx, 100, 180 + dx, 260], 12800, 0.5, [0, 0, 320, 320]),
                ("bicycle", 0.88, [95 + dx, 150, 185 + dx, 270], 10800, 0.75, [0, 0, 320, 320]),
            ]
            tracker.match_and_update(f"frame-{ts}", ts, dets)

        self.assertEqual(len(tracker.tracked_objects), 2)
        labels = {obj["label"] for obj in tracker.tracked_objects.values()}
        self.assertEqual(labels, {"person", "bicycle"})


if __name__ == "__main__":
    unittest.main()
