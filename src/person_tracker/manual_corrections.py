"""Load and apply non-destructive manual target corrections."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import fit_aspect_box


CORRECTION_SCHEMA_VERSION = 1
SUPPORTED_CORRECTION_TYPES = frozenset({
    "person_absent",
    "assign_track",
    "reject_identity",
    "manual_box_range",
    "manual_box",
})


def _validate_record(record: Mapping[str, Any], *, line_number: int | None = None) -> None:
    location = "" if line_number is None else f" on line {line_number}"
    if int(record.get("schema_version", 0)) != CORRECTION_SCHEMA_VERSION:
        raise ValueError(f"Unsupported manual-correction schema{location}")

    correction_type = record.get("type")
    if correction_type not in SUPPORTED_CORRECTION_TYPES:
        raise ValueError(
            f"Unsupported manual-correction type {correction_type!r}{location}"
        )

    start_frame = int(record["start_frame"])
    end_frame = int(record["end_frame"])
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError(
            f"Invalid correction range {start_frame}:{end_frame}{location}"
        )

    if correction_type in {"assign_track", "reject_identity"}:
        int(record["track_id"])

    if correction_type in {"manual_box_range", "manual_box"}:
        bbox = np.asarray(record["bbox"], dtype=float)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            raise ValueError(f"Invalid manual box{location}: {record.get('bbox')!r}")
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"Manual box has no area{location}: {bbox.tolist()}")


def filter_manual_corrections(
    corrections: Sequence[Mapping[str, Any]],
    *,
    target_person_id: int,
    scene_id: str | None = None,
    include_open: bool = True,
) -> list[dict[str, Any]]:
    """Return validated corrections applicable to one person and scene."""
    selected = []
    for correction in corrections:
        _validate_record(correction)
        if int(correction.get("person_id", -1)) != int(target_person_id):
            continue
        if scene_id is not None and correction.get("scene_id") not in {None, scene_id}:
            continue
        if not include_open and correction.get("open", False):
            continue
        selected.append(dict(correction))
    return selected


def load_manual_corrections(
    path: str | Path,
    *,
    target_person_id: int,
    scene_id: str | None = None,
    include_open: bool = True,
) -> list[dict[str, Any]]:
    """Load applicable JSONL corrections, returning an empty list if absent."""
    correction_path = Path(path).expanduser().resolve()
    if not correction_path.exists():
        return []

    records = []
    with correction_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            _validate_record(record, line_number=line_number)
            records.append(record)

    return filter_manual_corrections(
        records,
        target_person_id=target_person_id,
        scene_id=scene_id,
        include_open=include_open,
    )


def _latest(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return max(
        records,
        key=lambda record: (
            str(record.get("created_at", "")),
            str(record.get("correction_id", "")),
        ),
        default=None,
    )


def _active(
    records: Sequence[Mapping[str, Any]],
    frame_no: int,
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in records
        if int(record["start_frame"]) <= frame_no < int(record["end_frame"])
    ]


def _track_by_id(
    tracks: Sequence[Mapping[str, Any]],
    track_id: int,
) -> Mapping[str, Any] | None:
    return next(
        (
            track
            for track in tracks
            if int(track["track_id"]) == int(track_id)
        ),
        None,
    )


def _target_record(
    *,
    track: Mapping[str, Any],
    identity: Mapping[str, Any],
    source: str,
    aspect_ratio: tuple[int, int],
    horizontal_padding: float,
    vertical_padding: float,
    correction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    bbox = np.asarray(track["bbox"], dtype=float)
    target = {
        "track": {**dict(track), "bbox": bbox},
        "identity": dict(identity),
        "container_box": fit_aspect_box(
            bbox,
            aspect_ratio=aspect_ratio,
            horizontal_padding=horizontal_padding,
            vertical_padding=vertical_padding,
        ),
        "source": source,
    }
    if correction is not None:
        target["correction_id"] = correction.get("correction_id")
        target["correction_type"] = correction.get("type")
    return target


def build_corrected_target_frames(
    tracking_history: Mapping[int, Sequence[Mapping[str, Any]]],
    identity_history: Mapping[int, Mapping[int, Mapping[str, Any]]],
    target_person_id: int,
    start_frame: int,
    end_frame: int,
    corrections: Sequence[Mapping[str, Any]],
    *,
    scene_id: str | None = None,
    include_open: bool = True,
    aspect_ratio: tuple[int, int] = (9, 16),
    horizontal_padding: float = 0.0,
    vertical_padding: float = 0.0,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """
    Resolve the target observation for every frame using manual overrides.

    Precedence is person absence, manual box, assigned tracker, then the
    automatic target identity after rejected trackers have been excluded.
    An assigned tracker is authoritative: if it is missing, no automatic
    fallback is selected for that frame.
    """
    if end_frame <= start_frame:
        raise ValueError("end_frame must be greater than start_frame")

    selected = filter_manual_corrections(
        corrections,
        target_person_id=target_person_id,
        scene_id=scene_id,
        include_open=include_open,
    )
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for correction in selected:
        by_type[str(correction["type"])].append(correction)

    target_frames: dict[int, dict[str, Any]] = {}
    resolution_history: dict[int, dict[str, Any]] = {}

    for frame_no in range(int(start_frame), int(end_frame)):
        tracks = tracking_history.get(frame_no, ())
        identities = identity_history.get(frame_no, {})

        absent = _latest(_active(by_type["person_absent"], frame_no))
        if absent is not None:
            resolution_history[frame_no] = {
                "source": "person_absent",
                "correction_id": absent.get("correction_id"),
            }
            continue

        manual_candidates = _active(by_type["manual_box_range"], frame_no)
        manual_candidates.extend(
            record
            for record in _active(by_type["manual_box"], frame_no)
            if int(record.get("frame_no", -1)) == frame_no
        )
        manual = _latest(manual_candidates)
        if manual is not None:
            bbox = np.asarray(manual["bbox"], dtype=float)
            track = {
                "track_id": -1,
                "bbox": bbox,
                "confidence": 1.0,
            }
            identity = {
                "person_id": int(target_person_id),
                "confidence": 1.0,
            }
            target_frames[frame_no] = _target_record(
                track=track,
                identity=identity,
                source="manual_box",
                correction=manual,
                aspect_ratio=aspect_ratio,
                horizontal_padding=horizontal_padding,
                vertical_padding=vertical_padding,
            )
            resolution_history[frame_no] = {
                "source": "manual_box",
                "correction_id": manual.get("correction_id"),
            }
            continue

        assignment = _latest(_active(by_type["assign_track"], frame_no))
        if assignment is not None:
            track_id = int(assignment["track_id"])
            track = _track_by_id(tracks, track_id)
            if track is None:
                resolution_history[frame_no] = {
                    "source": "assigned_track_missing",
                    "track_id": track_id,
                    "correction_id": assignment.get("correction_id"),
                }
                continue

            original_identity = identities.get(track_id)
            identity = {
                "person_id": int(target_person_id),
                "confidence": 1.0,
            }
            if original_identity is not None:
                identity["original_person_id"] = original_identity.get("person_id")
                identity["original_confidence"] = original_identity.get("confidence")
            target_frames[frame_no] = _target_record(
                track=track,
                identity=identity,
                source="assigned_track",
                correction=assignment,
                aspect_ratio=aspect_ratio,
                horizontal_padding=horizontal_padding,
                vertical_padding=vertical_padding,
            )
            resolution_history[frame_no] = {
                "source": "assigned_track",
                "track_id": track_id,
                "correction_id": assignment.get("correction_id"),
            }
            continue

        rejected_track_ids = {
            int(record["track_id"])
            for record in _active(by_type["reject_identity"], frame_no)
        }
        candidates = []
        for track in tracks:
            track_id = int(track["track_id"])
            identity = identities.get(track_id)
            if identity is None:
                continue
            if int(identity["person_id"]) != int(target_person_id):
                continue
            if track_id in rejected_track_ids:
                continue
            candidates.append((track, identity))

        if not candidates:
            resolution_history[frame_no] = {
                "source": (
                    "rejected_identity"
                    if rejected_track_ids
                    else "no_target"
                ),
                "rejected_track_ids": sorted(rejected_track_ids),
            }
            continue

        track, identity = max(
            candidates,
            key=lambda candidate: float(candidate[1].get("confidence", 0.0)),
        )
        target_frames[frame_no] = _target_record(
            track=track,
            identity=identity,
            source="automatic",
            aspect_ratio=aspect_ratio,
            horizontal_padding=horizontal_padding,
            vertical_padding=vertical_padding,
        )
        resolution_history[frame_no] = {
            "source": "automatic",
            "track_id": int(track["track_id"]),
        }

    return target_frames, resolution_history
