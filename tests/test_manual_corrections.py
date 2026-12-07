import json

from src.person_tracker.manual_corrections import (
    build_corrected_target_frames,
    load_manual_corrections,
)


def correction(correction_type, start, end, **values):
    return {
        "schema_version": 1,
        "correction_id": f"{correction_type}-{start}-{end}",
        "type": correction_type,
        "person_id": 7,
        "start_frame": start,
        "end_frame": end,
        "created_at": values.pop("created_at", "2026-01-01T00:00:00+00:00"),
        **values,
    }


def track(track_id, bbox):
    return {
        "track_id": track_id,
        "bbox": bbox,
        "confidence": 0.9,
    }


def test_manual_precedence_and_rejected_automatic_tracker():
    tracking = {
        frame_no: [
            track(1, [10, 10, 30, 50]),
            track(2, [50, 10, 70, 50]),
        ]
        for frame_no in range(5)
    }
    identities = {
        frame_no: {
            1: {"person_id": 7, "confidence": 0.9},
            2: {"person_id": 99, "confidence": 0.8},
        }
        for frame_no in range(5)
    }
    corrections = [
        correction("reject_identity", 0, 2, track_id=1),
        correction("assign_track", 1, 3, track_id=2),
        correction("manual_box_range", 2, 4, bbox=[100, 20, 140, 80]),
        correction("person_absent", 3, 4),
    ]

    targets, resolutions = build_corrected_target_frames(
        tracking, identities, 7, 0, 5, corrections,
    )

    assert 0 not in targets
    assert resolutions[0]["source"] == "rejected_identity"
    assert targets[1]["source"] == "assigned_track"
    assert targets[1]["track"]["track_id"] == 2
    assert targets[2]["source"] == "manual_box"
    assert targets[2]["track"]["bbox"].tolist() == [100, 20, 140, 80]
    assert 3 not in targets
    assert resolutions[3]["source"] == "person_absent"
    assert targets[4]["source"] == "automatic"
    assert targets[4]["track"]["track_id"] == 1


def test_missing_assigned_tracker_does_not_fall_back_to_automatic():
    tracking = {0: [track(1, [10, 10, 30, 50])]}
    identities = {0: {1: {"person_id": 7, "confidence": 0.9}}}
    corrections = [correction("assign_track", 0, 1, track_id=99)]

    targets, resolutions = build_corrected_target_frames(
        tracking, identities, 7, 0, 1, corrections,
    )

    assert targets == {}
    assert resolutions[0]["source"] == "assigned_track_missing"
    assert resolutions[0]["track_id"] == 99


def test_latest_manual_box_wins_when_ranges_overlap():
    corrections = [
        correction(
            "manual_box_range", 0, 2,
            bbox=[10, 10, 30, 50],
            created_at="2026-01-01T00:00:00+00:00",
        ),
        correction(
            "manual_box_range", 0, 2,
            bbox=[100, 20, 140, 80],
            created_at="2026-01-02T00:00:00+00:00",
        ),
    ]

    targets, _ = build_corrected_target_frames(
        {}, {}, 7, 0, 1, corrections,
    )

    assert targets[0]["track"]["bbox"].tolist() == [100, 20, 140, 80]


def test_loader_filters_person_scene_and_open_records(tmp_path):
    path = tmp_path / "manual_corrections.jsonl"
    records = [
        correction("person_absent", 0, 1, scene_id="scene-a"),
        {**correction("person_absent", 1, 2), "person_id": 8},
        correction("person_absent", 2, 3, scene_id="scene-b"),
        correction("person_absent", 3, 4, scene_id="scene-a", open=True),
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    loaded = load_manual_corrections(
        path,
        target_person_id=7,
        scene_id="scene-a",
        include_open=False,
    )

    assert [record["start_frame"] for record in loaded] == [0]
