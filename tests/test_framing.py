import numpy as np

from src.person_tracker.framing import (
    SmoothContainmentBox,
    build_reappearance_transitions,
    build_smooth_boxes,
    build_target_frames,
    crop_frame,
)


def test_target_frames_choose_highest_confidence_identity():
    tracking_history = {
        10: [
            {"track_id": 3, "bbox": [10, 10, 30, 50], "confidence": 0.9},
            {"track_id": 8, "bbox": [50, 20, 80, 80], "confidence": 0.8},
        ],
    }
    identity_history = {
        10: {
            3: {"person_id": 4, "confidence": 0.70},
            8: {"person_id": 4, "confidence": 0.95},
        },
    }

    target_frames = build_target_frames(
        tracking_history,
        identity_history,
        target_person_id=4,
        start_frame=10,
        end_frame=11,
    )

    assert target_frames[10]["track"]["track_id"] == 8
    assert target_frames[10]["identity"]["confidence"] == 0.95


def test_reappearance_transition_reaches_future_target():
    target_frames = {
        0: {"container_box": (0, 0, 90, 160)},
        4: {"container_box": (90, 0, 180, 160)},
    }

    transitions = build_reappearance_transitions(
        target_frames,
        start_frame=0,
        end_frame=5,
    )

    assert transitions[1]["progress"] == 1 / 3
    assert transitions[2]["progress"] == 2 / 3
    assert transitions[3]["progress"] == 1.0
    assert transitions[3]["reappearance_frame"] == 4
    assert transitions[3]["target_box"] == (90, 0, 180, 160)


def test_smooth_boxes_cover_leading_and_invisible_frames():
    target_frames = {
        2: {"container_box": (0, 0, 90, 160)},
        5: {"container_box": (90, 0, 180, 160)},
    }
    transitions = build_reappearance_transitions(
        target_frames,
        start_frame=0,
        end_frame=6,
    )
    smoother = SmoothContainmentBox(
        fps=30,
        response_time=0.1,
        visible_expansion=0,
        transition_expansion=0,
    )

    smooth_boxes = build_smooth_boxes(
        target_frames,
        transitions,
        start_frame=0,
        end_frame=6,
        smoother=smoother,
    )

    assert set(smooth_boxes) == set(range(6))
    assert smooth_boxes[0] == smooth_boxes[2]
    assert smooth_boxes[1] == smooth_boxes[2]


def test_crop_frame_pads_regions_outside_source():
    frame = np.full((4, 4, 3), 255, dtype=np.uint8)

    cropped = crop_frame(
        frame,
        bbox=(-2, -2, 4, 4),
        output_size=(6, 6),
    )

    assert cropped.shape == (6, 6, 3)
    assert np.all(cropped[:2, :] == 0)
    assert np.all(cropped[:, :2] == 0)
    assert np.all(cropped[2:, 2:] == 255)
