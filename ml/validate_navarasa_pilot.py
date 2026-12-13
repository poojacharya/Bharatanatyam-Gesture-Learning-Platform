"""Read-only preflight validation for a newly collected Navarasa pilot dataset."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import cv2
except ImportError:
    cv2 = None


RASA_LABELS = (
    "Shringara",
    "Hasya",
    "Karuna",
    "Raudra",
    "Veera",
    "Bhayanaka",
    "Bibhatsa",
    "Adbhuta",
    "Shanta",
)

ANNOTATION_STATUSES = {
    "pending",
    "independent_annotated",
    "needs_expert",
    "adjudicated",
    "insufficient_visual_evidence",
    "unusable",
}
EXPERT_REVIEW_STATUSES = {
    "not_requested",
    "pending",
    "confirmed",
    "revised",
    "unresolved",
}
CONSENT_STATUSES = {
    "pending",
    "approved_internal",
    "approved_internal_and_features",
    "restricted",
    "withdrawn",
}
MEDIA_TYPES = {"image", "video_clip", "video_segment", "derived_frame"}
PERFORMER_ID_SOURCES = {
    "consent_registry_verified",
    "filename_inference",
    "unknown",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}
REQUIRED_FIELDS = {
    "sample_id",
    "performer_id",
    "performer_id_verified",
    "performer_id_source",
    "session_id",
    "source_file",
    "media_type",
    "frame_number",
    "timestamp_ms",
    "rasa_label",
    "annotator_id",
    "annotation_status",
    "expert_review_status",
    "consent_status",
    "capture_date",
    "camera_conditions",
    "notes",
}
SPLIT_NAMES = {"train", "validation", "test"}
SPLIT_PERFORMER_FLOORS = {"train": 5, "validation": 3, "test": 5}
MINIMUM_PERFORMERS_FOR_PLANNING = sum(SPLIT_PERFORMER_FLOORS.values())
DEFAULT_DHASH_THRESHOLD = 5


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    sample_id: str = ""
    source_file: str = ""
    row_number: int | None = None


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: str) -> str:
        self.add(item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


class BKTree:
    """Small Hamming-distance index for optional 64-bit dHash comparisons."""

    def __init__(self) -> None:
        self.root: dict[str, Any] | None = None

    def add(self, value: int, payload: str) -> None:
        if self.root is None:
            self.root = {"value": value, "payloads": [payload], "children": {}}
            return
        node = self.root
        while True:
            distance = _hamming_distance(value, node["value"])
            if distance == 0:
                node["payloads"].append(payload)
                return
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {
                    "value": value,
                    "payloads": [payload],
                    "children": {},
                }
                return
            node = child

    def search(self, value: int, radius: int) -> list[tuple[int, str]]:
        matches: list[tuple[int, str]] = []
        if self.root is None:
            return matches
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = _hamming_distance(value, node["value"])
            if distance <= radius:
                matches.extend((distance, payload) for payload in node["payloads"])
            lower = max(1, distance - radius)
            upper = distance + radius
            pending.extend(
                child
                for edge_distance, child in node["children"].items()
                if lower <= edge_distance <= upper
            )
        return matches


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def _is_empty(value: Any) -> bool:
    return _text(value).lower() in {"", "null", "none", "nan"}


def _parse_bool(value: Any) -> bool | None:
    normalized = _text(value).lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def _parse_int(value: Any) -> int | None:
    if _is_empty(value):
        return None
    try:
        return int(_text(value))
    except (TypeError, ValueError):
        return None


def _hamming_distance(left: int, right: int) -> int:
    return bin(left ^ right).count("1")


def _dhash(path: Path) -> int:
    if Image is None:
        raise RuntimeError("Pillow is required for perceptual hashing.")
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8)).load()
        digest = 0
        for row in range(8):
            for column in range(8):
                digest = (digest << 1) | int(
                    pixels[column + 1, row] > pixels[column, row]
                )
        return digest


def _add_issue(
    issues: list[Issue],
    severity: str,
    code: str,
    message: str,
    row: dict[str, Any] | None = None,
) -> None:
    row = row or {}
    issues.append(
        Issue(
            severity=severity,
            code=code,
            message=message,
            sample_id=_text(row.get("sample_id")),
            source_file=_text(row.get("source_file")),
            row_number=row.get("_row_number"),
        )
    )


def _read_metadata(path: Path) -> tuple[list[dict[str, Any]], list[str], list[Issue]]:
    issues: list[Issue] = []
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    return [], [], [
                        Issue("ERROR", "missing_header", "The CSV has no header row.")
                    ]
                columns = list(reader.fieldnames)
                rows = [
                    {**row, "_row_number": row_number}
                    for row_number, row in enumerate(reader, start=2)
                ]
            return rows, columns, issues
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            return [], [], [
                Issue("ERROR", "metadata_read_error", f"Could not read CSV: {error}")
            ]

    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        columns: set[str] = set()
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        issues.append(
                            Issue(
                                "ERROR",
                                "invalid_jsonl_record",
                                f"Line {line_number} is not valid JSON: {error.msg}.",
                                row_number=line_number,
                            )
                        )
                        continue
                    if not isinstance(record, dict):
                        issues.append(
                            Issue(
                                "ERROR",
                                "invalid_jsonl_record",
                                f"Line {line_number} must contain a JSON object.",
                                row_number=line_number,
                            )
                        )
                        continue
                    rows.append({**record, "_row_number": line_number})
                    columns.update(str(key) for key in record)
            return rows, sorted(columns), issues
        except (OSError, UnicodeDecodeError) as error:
            return [], [], [
                Issue("ERROR", "metadata_read_error", f"Could not read JSONL: {error}")
            ]

    return [], [], [
        Issue(
            "ERROR",
            "unsupported_metadata_format",
            "Metadata must be a .csv, .jsonl, or .ndjson file.",
        )
    ]


def _camera_conditions(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value if value else None
    if _is_empty(value):
        return None
    try:
        decoded = json.loads(_text(value))
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) and decoded else None


def _safe_source_path(
    dataset_root: Path, source_file: str, row: dict[str, Any], issues: list[Issue]
) -> Path | None:
    if _is_empty(source_file):
        _add_issue(issues, "ERROR", "missing_source_file", "source_file is empty.", row)
        return None
    candidate_text = source_file.strip()
    windows_path = PureWindowsPath(candidate_text)
    candidate_path = Path(candidate_text)
    if candidate_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        _add_issue(
            issues,
            "ERROR",
            "absolute_source_path",
            "source_file must be a relative path inside the dataset directory.",
            row,
        )
        return None
    try:
        resolved = (dataset_root / candidate_path).resolve()
        resolved.relative_to(dataset_root)
    except (OSError, ValueError):
        _add_issue(
            issues,
            "ERROR",
            "source_path_outside_dataset",
            "source_file resolves outside the dataset directory.",
            row,
        )
        return None
    return resolved


def _validate_metadata(
    rows: list[dict[str, Any]], columns: list[str], issues: list[Issue]
) -> list[dict[str, Any]]:
    missing_columns = sorted(REQUIRED_FIELDS.difference(columns))
    for field in missing_columns:
        _add_issue(
            issues,
            "ERROR",
            "missing_required_field",
            f"Metadata is missing the required field/column '{field}'.",
        )
    if not rows:
        _add_issue(issues, "ERROR", "empty_metadata", "Metadata contains no records.")

    sample_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    for row in rows:
        sample_id = _text(row.get("sample_id"))
        annotation_status = _text(row.get("annotation_status"))
        expert_status = _text(row.get("expert_review_status"))
        consent_status = _text(row.get("consent_status"))
        rasa_label = _text(row.get("rasa_label"))
        performer_id = _text(row.get("performer_id"))

        if not sample_id:
            _add_issue(issues, "ERROR", "missing_sample_id", "sample_id is empty.", row)
        elif sample_id in sample_ids:
            _add_issue(
                issues,
                "ERROR",
                "duplicate_sample_id",
                f"sample_id '{sample_id}' occurs more than once in the sample-level metadata.",
                row,
            )
        else:
            sample_ids.add(sample_id)

        for field in ("performer_id", "session_id", "source_file", "media_type"):
            if _is_empty(row.get(field)):
                _add_issue(
                    issues,
                    "ERROR",
                    f"missing_{field}",
                    f"Required field '{field}' is empty.",
                    row,
                )
        if performer_id.lower() in {"unknown", "none", "unidentified"}:
            _add_issue(
                issues,
                "ERROR",
                "performer_id_unknown",
                "A performer ID is required; unknown IDs cannot support performer-grouped evaluation.",
                row,
            )

        if annotation_status not in ANNOTATION_STATUSES:
            _add_issue(
                issues,
                "ERROR",
                "invalid_annotation_status",
                f"annotation_status '{annotation_status}' is not an allowed value.",
                row,
            )
        elif annotation_status == "unusable":
            _add_issue(
                issues,
                "ERROR",
                "sample_marked_unusable",
                "This sample is marked unusable and must not enter an active dataset.",
                row,
            )
        elif annotation_status != "adjudicated":
            _add_issue(
                issues,
                "WARNING",
                "annotation_not_final",
                f"annotation_status is '{annotation_status}', not 'adjudicated'.",
                row,
            )

        if expert_status not in EXPERT_REVIEW_STATUSES:
            _add_issue(
                issues,
                "ERROR",
                "invalid_expert_review_status",
                f"expert_review_status '{expert_status}' is not an allowed value.",
                row,
            )
        elif expert_status in {"pending", "unresolved"}:
            _add_issue(
                issues,
                "WARNING",
                "expert_review_needed",
                f"expert_review_status is '{expert_status}'.",
                row,
            )
        elif annotation_status == "adjudicated" and expert_status not in {
            "confirmed",
            "revised",
            "not_requested",
        }:
            _add_issue(
                issues,
                "WARNING",
                "adjudication_status_inconsistent",
                "The annotation is marked adjudicated but its expert-review status is not final.",
                row,
            )

        if rasa_label and rasa_label not in RASA_LABELS:
            _add_issue(
                issues,
                "ERROR",
                "invalid_rasa_label",
                f"rasa_label '{rasa_label}' is not one of the nine approved working labels.",
                row,
            )
        elif not rasa_label and annotation_status not in {
            "pending",
            "needs_expert",
            "insufficient_visual_evidence",
            "unusable",
        }:
            _add_issue(
                issues,
                "ERROR",
                "missing_rasa_label",
                "A final/annotated sample must have a rasa_label.",
                row,
            )

        if consent_status not in CONSENT_STATUSES:
            _add_issue(
                issues,
                "ERROR",
                "invalid_consent_status",
                f"consent_status '{consent_status}' is not an allowed value.",
                row,
            )
        elif consent_status in {"pending", "withdrawn", "restricted"}:
            _add_issue(
                issues,
                "ERROR",
                "consent_not_cleared",
                f"consent_status is '{consent_status}'; exclude this record from active project use.",
                row,
            )
        elif consent_status == "approved_internal":
            _add_issue(
                issues,
                "WARNING",
                "feature_consent_not_confirmed",
                "Consent is marked approved_internal, not approved_internal_and_features; confirm feature/model use before extracting features.",
                row,
            )

        performer_verified = _parse_bool(row.get("performer_id_verified"))
        if performer_verified is None:
            _add_issue(
                issues,
                "ERROR",
                "invalid_performer_id_verified",
                "performer_id_verified must be true or false.",
                row,
            )
        performer_source = _text(row.get("performer_id_source"))
        if performer_source not in PERFORMER_ID_SOURCES:
            _add_issue(
                issues,
                "ERROR",
                "invalid_performer_id_source",
                f"performer_id_source '{performer_source}' is not an allowed value.",
                row,
            )
        if performer_source == "filename_inference":
            _add_issue(
                issues,
                "WARNING",
                "filename_identity_unverified",
                "Filename-derived grouping is not a verified performer identity.",
                row,
            )
        if performer_verified and performer_source != "consent_registry_verified":
            _add_issue(
                issues,
                "ERROR",
                "performer_verification_conflict",
                "performer_id_verified is true but performer_id_source is not consent_registry_verified.",
                row,
            )
        if performer_source == "consent_registry_verified" and performer_verified is not True:
            _add_issue(
                issues,
                "WARNING",
                "performer_identity_not_verified",
                "Performer linkage is not verified; this sample cannot support a performer-independent claim.",
                row,
            )

        capture_date = _text(row.get("capture_date"))
        if not capture_date:
            _add_issue(
                issues, "ERROR", "missing_capture_date", "capture_date is empty.", row
            )
        else:
            try:
                date.fromisoformat(capture_date)
            except ValueError:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_capture_date",
                    "capture_date must use ISO date format YYYY-MM-DD.",
                    row,
                )

        conditions = _camera_conditions(row.get("camera_conditions"))
        if conditions is None:
            _add_issue(
                issues,
                "ERROR",
                "invalid_camera_conditions",
                "camera_conditions must be a non-empty JSON object.",
                row,
            )
        elif not {"resolution", "fps", "camera_angle", "lighting_setup"}.issubset(
            conditions
        ):
            _add_issue(
                issues,
                "WARNING",
                "incomplete_camera_conditions",
                "Record resolution, fps, camera_angle, and lighting_setup where available.",
                row,
            )

        if "split" in columns:
            split = _text(row.get("split")).lower()
            if split and split not in SPLIT_NAMES | {"unassigned"}:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_split",
                    f"split '{split}' must be train, validation, test, or unassigned.",
                    row,
                )

        feature_status = _text(row.get("feature_extraction_status"))
        if feature_status in {"face_not_detected", "blendshapes_missing", "failed"}:
            _add_issue(
                issues,
                "WARNING",
                "feature_extraction_issue",
                f"Recorded feature_extraction_status is '{feature_status}'.",
                row,
            )

        record = dict(row)
        record["_sample_id"] = sample_id
        record["_performer_id"] = performer_id
        record["_performer_verified"] = (
            performer_verified is True
            and performer_source == "consent_registry_verified"
            and performer_id.lower()
            not in {"", "unknown", "none", "unidentified"}
        )
        record["_rasa_label"] = rasa_label if rasa_label in RASA_LABELS else ""
        record["_annotation_status"] = annotation_status
        record["_expert_status"] = expert_status
        record["_consent_status"] = consent_status
        record["_media_type"] = _text(row.get("media_type"))
        record["_split"] = _text(row.get("split")).lower() or "unassigned"
        records.append(record)

    return records


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(path: Path, near_duplicates: bool) -> dict[str, Any]:
    if Image is None:
        raise RuntimeError("Pillow is not installed; image readability cannot be checked.")
    with Image.open(path) as image:
        image_format = image.format or "UNKNOWN"
        width, height = image.size
        image.verify()
    with Image.open(path) as image:
        image.load()
    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"Image format '{image_format}' is unsupported.")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    result = {
        "image_format": image_format,
        "width": width,
        "height": height,
        "sha256": _file_sha256(path),
        "dhash": _dhash(path) if near_duplicates else None,
        "bytes": path.stat().st_size,
        "read_status": "readable",
    }
    return result


def _inspect_video(path: Path) -> dict[str, Any]:
    if cv2 is None:
        return {
            "read_status": "metadata_unavailable",
            "video_metadata_status": "opencv_unavailable",
        }
    capture = None
    try:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return {
                "read_status": "unreadable",
                "video_metadata_status": "could_not_open",
            }
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        duration_ms = (
            int(round(frame_count * 1000 / fps))
            if frame_count > 0 and math.isfinite(fps) and fps > 0
            else None
        )
        metadata_available = frame_count > 0 and math.isfinite(fps) and fps > 0
        return {
            "read_status": "readable" if metadata_available else "metadata_unavailable",
            "video_metadata_status": (
                "available" if metadata_available else "incomplete_header_metadata"
            ),
            "frame_count": frame_count if frame_count > 0 else None,
            "fps": fps if math.isfinite(fps) and fps > 0 else None,
            "duration_ms": duration_ms,
        }
    except Exception as error:
        return {
            "read_status": "unreadable",
            "video_metadata_status": f"reader_error: {type(error).__name__}: {error}",
        }
    finally:
        if capture is not None:
            capture.release()


def _inspect_files(
    dataset_root: Path,
    records: list[dict[str, Any]],
    issues: list[Issue],
    near_duplicates: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    file_records: dict[str, dict[str, Any]] = {}
    row_file_keys: dict[str, str] = {}
    rows_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in records:
        source_file = _text(row.get("source_file"))
        path = _safe_source_path(dataset_root, source_file, row, issues)
        if path is None:
            continue
        key = str(path).casefold()
        row_file_keys[row["_sample_id"]] = key
        rows_by_file[key].append(row)
        if key in file_records:
            continue

        info: dict[str, Any] = {
            "source_file": source_file,
            "resolved_path": path,
            "sample_count": 0,
            "sample_ids": [],
            "file_type": path.suffix.lower().lstrip("."),
            "read_status": "missing",
            "image_format": "",
            "width": None,
            "height": None,
            "sha256": "",
            "dhash": None,
            "bytes": None,
            "frame_count": None,
            "fps": None,
            "duration_ms": None,
            "video_metadata_status": "",
            "rasa_labels": set(),
            "splits": set(),
        }
        if not path.is_file():
            file_records[key] = info
            _add_issue(
                issues,
                "ERROR",
                "missing_source_file",
                "The referenced source_file does not exist.",
                row,
            )
            continue

        suffix = path.suffix.lower()
        try:
            if suffix in IMAGE_EXTENSIONS:
                inspected = _inspect_image(path, near_duplicates)
                info.update(inspected)
                if info["image_format"].lower() != suffix.lstrip(".").replace("jpg", "jpeg") and not (
                    suffix in {".jpg", ".jpeg"} and info["image_format"] == "JPEG"
                ):
                    _add_issue(
                        issues,
                        "WARNING",
                        "extension_format_mismatch",
                        f"File extension '{suffix}' does not match detected format '{info['image_format']}'.",
                        row,
                    )
            elif suffix in VIDEO_EXTENSIONS:
                info.update(_inspect_video(path))
                info["bytes"] = path.stat().st_size
                if info["read_status"] == "unreadable":
                    _add_issue(
                        issues,
                        "ERROR",
                        "unreadable_video",
                        f"Video reader could not validate the source ({info['video_metadata_status']}).",
                        row,
                    )
                elif info["read_status"] == "metadata_unavailable":
                    _add_issue(
                        issues,
                        "WARNING",
                        "video_metadata_unavailable",
                        f"Video exists, but frame/timestamp metadata could not be verified ({info['video_metadata_status']}).",
                        row,
                    )
            else:
                info["read_status"] = "unsupported"
                _add_issue(
                    issues,
                    "ERROR",
                    "unsupported_file_type",
                    f"Unsupported source file extension '{suffix or '(none)'}'.",
                    row,
                )
        except Exception as error:
            info["read_status"] = "corrupt_or_unreadable"
            _add_issue(
                issues,
                "ERROR",
                "corrupt_or_unreadable_image",
                f"Image could not be fully decoded: {type(error).__name__}: {error}",
                row,
            )
        file_records[key] = info

    for key, file_rows in rows_by_file.items():
        info = file_records[key]
        info["sample_count"] = len(file_rows)
        info["sample_ids"] = sorted(row["_sample_id"] for row in file_rows)
        info["rasa_labels"] = {
            row["_rasa_label"] for row in file_rows if row["_rasa_label"]
        }
        info["splits"] = {
            row["_split"]
            for row in file_rows
            if row["_split"] in SPLIT_NAMES
        }
        suffix = Path(info["source_file"]).suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            _validate_video_rows(info, file_rows, issues)
        elif suffix in IMAGE_EXTENSIONS and len(file_rows) > 1:
            _add_issue(
                issues,
                "WARNING",
                "repeated_image_source",
                "The same image file is referenced by multiple sample records.",
                file_rows[1],
            )
            if len(info["rasa_labels"]) > 1:
                _add_issue(
                    issues,
                    "POTENTIAL_LABEL_CONFLICT",
                    "repeated_image_label_conflict",
                    "The same image file is assigned more than one rasa label; review without automatically relabeling.",
                    file_rows[1],
                )

    return file_records, row_file_keys


def _validate_video_rows(
    file_info: dict[str, Any],
    rows: list[dict[str, Any]],
    issues: list[Issue],
) -> None:
    frame_count = file_info.get("frame_count")
    duration_ms = file_info.get("duration_ms")
    seen_positions: dict[tuple[int | None, int | None], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        frame_raw = row.get("frame_number")
        timestamp_raw = row.get("timestamp_ms")
        frame_number = _parse_int(frame_raw)
        timestamp_ms = _parse_int(timestamp_raw)
        has_frame = not _is_empty(frame_raw)
        has_timestamp = not _is_empty(timestamp_raw)
        if not has_frame and not has_timestamp:
            _add_issue(
                issues,
                "ERROR",
                "video_position_missing",
                "A video-backed sample needs frame_number or timestamp_ms.",
                row,
            )
        if has_frame and frame_number is None:
            _add_issue(
                issues,
                "ERROR",
                "invalid_frame_number",
                "frame_number must be a non-negative integer.",
                row,
            )
        elif frame_number is not None:
            if frame_number < 0:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_frame_number",
                    "frame_number cannot be negative.",
                    row,
                )
            elif frame_count is not None and frame_number >= frame_count:
                _add_issue(
                    issues,
                    "ERROR",
                    "frame_number_out_of_range",
                    f"frame_number {frame_number} is outside the source video ({frame_count} frames).",
                    row,
                )

        if has_timestamp and timestamp_ms is None:
            _add_issue(
                issues,
                "ERROR",
                "invalid_timestamp",
                "timestamp_ms must be a non-negative integer.",
                row,
            )
        elif timestamp_ms is not None:
            if timestamp_ms < 0:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_timestamp",
                    "timestamp_ms cannot be negative.",
                    row,
                )
            elif duration_ms is not None and timestamp_ms > duration_ms:
                _add_issue(
                    issues,
                    "ERROR",
                    "timestamp_out_of_range",
                    f"timestamp_ms {timestamp_ms} exceeds source video duration {duration_ms} ms.",
                    row,
                )

        end_raw = row.get("timestamp_end_ms")
        if not _is_empty(end_raw):
            end_ms = _parse_int(end_raw)
            if end_ms is None or end_ms < 0:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_timestamp_end",
                    "timestamp_end_ms must be a non-negative integer.",
                    row,
                )
            elif timestamp_ms is None or end_ms <= timestamp_ms:
                _add_issue(
                    issues,
                    "ERROR",
                    "invalid_timestamp_range",
                    "timestamp_end_ms must be greater than timestamp_ms.",
                    row,
                )
            elif duration_ms is not None and end_ms > duration_ms:
                _add_issue(
                    issues,
                    "ERROR",
                    "timestamp_end_out_of_range",
                    f"timestamp_end_ms {end_ms} exceeds source video duration {duration_ms} ms.",
                    row,
                )
        seen_positions[(frame_number, timestamp_ms)].append(row)

    repeated = [
        grouped_rows
        for grouped_rows in seen_positions.values()
        if len(grouped_rows) > 1
    ]
    for grouped_rows in repeated:
        _add_issue(
            issues,
            "WARNING",
            "repeated_video_position",
            "Multiple sample records point to the same source-video frame/timestamp.",
            grouped_rows[1],
        )
        labels = {row["_rasa_label"] for row in grouped_rows if row["_rasa_label"]}
        if len(labels) > 1:
            _add_issue(
                issues,
                "POTENTIAL_LABEL_CONFLICT",
                "repeated_video_position_label_conflict",
                "The same source-video position has different rasa labels; request manual review.",
                grouped_rows[1],
            )


def _duplicate_analysis(
    records: list[dict[str, Any]],
    file_records: dict[str, dict[str, Any]],
    row_file_keys: dict[str, str],
    issues: list[Issue],
    near_duplicates: bool,
    dhash_threshold: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    image_files = {
        key: info
        for key, info in file_records.items()
        if info.get("read_status") == "readable"
        and info.get("image_format")
        and info.get("sha256")
    }
    samples_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = row_file_keys.get(row["_sample_id"])
        if key in image_files:
            samples_by_file[key].append(row)

    sha_groups: dict[str, list[str]] = defaultdict(list)
    for key, info in image_files.items():
        sha_groups[info["sha256"]].append(key)

    duplicate_edges: list[dict[str, Any]] = []
    disjoint = DisjointSet()
    for key in image_files:
        disjoint.add(key)

    exact_group_count = 0
    for keys in sha_groups.values():
        if len(keys) < 2:
            continue
        exact_group_count += 1
        keys.sort()
        for key in keys[1:]:
            disjoint.union(keys[0], key)
            duplicate_edges.append(
                _duplicate_edge_row(keys[0], key, "exact", 0, image_files, samples_by_file)
            )

    near_edge_count = 0
    if near_duplicates:
        tree = BKTree()
        for key, info in sorted(image_files.items()):
            digest = info.get("dhash")
            if digest is None:
                continue
            for distance, other_key in tree.search(digest, dhash_threshold):
                if image_files[other_key]["sha256"] == info["sha256"]:
                    continue
                near_edge_count += 1
                disjoint.union(key, other_key)
                duplicate_edges.append(
                    _duplicate_edge_row(
                        other_key,
                        key,
                        "near_candidate",
                        distance,
                        image_files,
                        samples_by_file,
                    )
                )
            tree.add(digest, key)

    grouped_keys: dict[str, list[str]] = defaultdict(list)
    for key in image_files:
        grouped_keys[disjoint.find(key)].append(key)

    edges_by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in duplicate_edges:
        left_key = next(
            key
            for key, info in image_files.items()
            if info["source_file"] == edge["left_source_file"]
        )
        edges_by_root[disjoint.find(left_key)].append(edge)

    duplicate_groups: list[dict[str, Any]] = []
    group_number = 0
    for root, keys in sorted(grouped_keys.items()):
        if len(keys) < 2:
            continue
        group_number += 1
        group_id = f"dup_{group_number:05d}"
        group_rows = [row for key in keys for row in samples_by_file[key]]
        labels = sorted(
            {row["_rasa_label"] for row in group_rows if row["_rasa_label"]}
        )
        splits = sorted(
            {row["_split"] for row in group_rows if row["_split"] in SPLIT_NAMES}
        )
        edge_kinds = {edge["duplicate_type"] for edge in edges_by_root[root]}
        kind = "mixed" if len(edge_kinds) > 1 else next(iter(edge_kinds), "unknown")
        label_conflict = len(labels) > 1
        split_crossing = len(splits) > 1
        duplicate_groups.append(
            {
                "duplicate_group_id": group_id,
                "duplicate_type": kind,
                "source_file_count": len(keys),
                "sample_count": len(group_rows),
                "sample_ids": "|".join(
                    sorted(row["_sample_id"] for row in group_rows)
                ),
                "source_files": "|".join(
                    sorted(image_files[key]["source_file"] for key in keys)
                ),
                "rasa_labels": "|".join(labels),
                "potential_label_conflict": label_conflict,
                "splits": "|".join(splits),
                "crosses_assigned_splits": split_crossing,
            }
        )
        if label_conflict:
            _add_issue(
                issues,
                "POTENTIAL_LABEL_CONFLICT",
                "duplicate_group_label_conflict",
                f"{kind} duplicate candidate group {group_id} contains labels {', '.join(labels)}. Review source/context; do not auto-relabel.",
                group_rows[0] if group_rows else None,
            )
        if split_crossing:
            severity = "ERROR" if kind == "exact" else "WARNING"
            _add_issue(
                issues,
                severity,
                "duplicate_group_split_leakage",
                f"{kind} duplicate group {group_id} appears in multiple assigned splits: {', '.join(splits)}.",
                group_rows[0] if group_rows else None,
            )

    pair_rows = duplicate_edges
    stats = [
        {
            "metric": "exact_duplicate_group_count",
            "value": exact_group_count,
        },
        {
            "metric": "exact_duplicate_file_count",
            "value": sum(len(keys) for keys in sha_groups.values() if len(keys) > 1),
        },
        {
            "metric": "near_duplicate_candidate_pair_count",
            "value": near_edge_count if near_duplicates else 0,
        },
        {
            "metric": "duplicate_groups_with_label_conflict",
            "value": sum(bool(group["potential_label_conflict"]) for group in duplicate_groups),
        },
    ]
    return duplicate_groups, pair_rows, stats


def _duplicate_edge_row(
    left_key: str,
    right_key: str,
    duplicate_type: str,
    distance: int,
    image_files: dict[str, dict[str, Any]],
    samples_by_file: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    left_info = image_files[left_key]
    right_info = image_files[right_key]
    left_rows = samples_by_file[left_key]
    right_rows = samples_by_file[right_key]
    labels = sorted(
        {
            row["_rasa_label"]
            for row in left_rows + right_rows
            if row["_rasa_label"]
        }
    )
    splits = sorted(
        {
            row["_split"]
            for row in left_rows + right_rows
            if row["_split"] in SPLIT_NAMES
        }
    )
    return {
        "duplicate_type": duplicate_type,
        "hamming_distance": distance if duplicate_type == "near_candidate" else "",
        "left_source_file": left_info["source_file"],
        "right_source_file": right_info["source_file"],
        "left_sample_ids": "|".join(sorted(row["_sample_id"] for row in left_rows)),
        "right_sample_ids": "|".join(sorted(row["_sample_id"] for row in right_rows)),
        "rasa_labels": "|".join(labels),
        "potential_label_conflict": len(labels) > 1,
        "splits": "|".join(splits),
        "crosses_assigned_splits": len(splits) > 1,
    }


def _check_group_split_leakage(
    records: list[dict[str, Any]], issues: list[Issue], split_present: bool
) -> None:
    if not split_present:
        return
    group_fields = (
        ("performer_id", "_performer_id"),
        ("session_id", "session_id"),
        ("source_group_id", "source_group_id"),
        ("clip_id", "clip_id"),
        ("duplicate_group_id", "duplicate_group_id"),
        ("source_file", "source_file"),
    )
    for display_name, field in group_fields:
        splits_by_group: dict[str, set[str]] = defaultdict(set)
        rows_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            value = (
                row.get(field, "")
                if field.startswith("_")
                else _text(row.get(field))
            )
            split = row["_split"]
            if not _is_empty(value) and split in SPLIT_NAMES:
                key = _text(value).casefold()
                splits_by_group[key].add(split)
                rows_by_group[key].append(row)
        for value, splits in splits_by_group.items():
            if len(splits) > 1:
                _add_issue(
                    issues,
                    "ERROR",
                    "group_split_leakage",
                    f"{display_name} group '{value}' appears in multiple splits: {', '.join(sorted(splits))}.",
                    rows_by_group[value][0],
                )

    assigned = [row for row in records if row["_split"] in SPLIT_NAMES]
    unassigned = [row for row in records if row["_split"] == "unassigned"]
    if assigned and unassigned:
        _add_issue(
            issues,
            "WARNING",
            "split_assignment_incomplete",
            f"{len(unassigned)} records are unassigned while other records have a split.",
        )


def _is_ml_eligible(row: dict[str, Any], file_records: dict[str, dict[str, Any]], row_file_keys: dict[str, str]) -> bool:
    key = row_file_keys.get(row["_sample_id"])
    file_info = file_records.get(key or "")
    return bool(
        row["_rasa_label"]
        and row["_annotation_status"] == "adjudicated"
        and row["_expert_status"] in {"confirmed", "revised", "not_requested"}
        and row["_consent_status"] == "approved_internal_and_features"
        and row["_performer_verified"]
        and file_info
        and file_info.get("read_status") == "readable"
    )


def _summaries(
    records: list[dict[str, Any]],
    file_records: dict[str, dict[str, Any]],
    row_file_keys: dict[str, str],
    split_present: bool,
    issues: list[Issue],
) -> dict[str, Any]:
    labels_by_class: dict[str, list[dict[str, Any]]] = {
        label: [] for label in RASA_LABELS
    }
    for row in records:
        if row["_rasa_label"]:
            labels_by_class[row["_rasa_label"]].append(row)

    class_rows = []
    split_assigned = split_present and any(row["_split"] in SPLIT_NAMES for row in records)
    for label in RASA_LABELS:
        label_rows = labels_by_class[label]
        eligible_rows = [
            row
            for row in label_rows
            if _is_ml_eligible(row, file_records, row_file_keys)
        ]
        performers = {
            row["_performer_id"]
            for row in eligible_rows
            if row["_performer_verified"]
        }
        row_summary: dict[str, Any] = {
            "rasa_label": label,
            "sample_count": len(label_rows),
            "distinct_performer_ids": len(
                {row["_performer_id"] for row in label_rows if row["_performer_id"]}
            ),
            "verified_performers_eligible_for_ml": len(performers),
            "meets_future_split_planning_floor": (
                len(performers) >= MINIMUM_PERFORMERS_FOR_PLANNING
            ),
            "train_verified_performers": 0,
            "validation_verified_performers": 0,
            "test_verified_performers": 0,
        }
        for split_name in SPLIT_NAMES:
            split_performers = {
                row["_performer_id"]
                for row in eligible_rows
                if row["_split"] == split_name and row["_performer_verified"]
            }
            row_summary[f"{split_name}_verified_performers"] = len(split_performers)

        if split_assigned:
            meets_assigned_floors = all(
                row_summary[f"{split}_verified_performers"] >= floor
                for split, floor in SPLIT_PERFORMER_FLOORS.items()
            )
            row_summary["split_status"] = (
                "assigned_meets_planning_floors"
                if meets_assigned_floors
                else "assigned_below_planning_floors"
            )
            if not meets_assigned_floors:
                _add_issue(
                    issues,
                    "WARNING",
                    "class_split_under_supported",
                    f"{label} has fewer than the planning-floor performer counts in at least one assigned split.",
                )
        elif len(performers) >= MINIMUM_PERFORMERS_FOR_PLANNING:
            row_summary["split_status"] = "candidate_feasible_not_assigned"
        else:
            row_summary["split_status"] = "insufficient_performers"
            _add_issue(
                issues,
                "WARNING",
                "class_has_few_independent_performers",
                f"{label} has {len(performers)} verified, ML-eligible performers; {MINIMUM_PERFORMERS_FOR_PLANNING} are needed to meet the proposed 5/3/5 planning floors.",
            )
        class_rows.append(row_summary)

    performer_counts = Counter(
        row["_performer_id"] for row in records if row["_performer_id"]
    )
    session_counts = Counter(_text(row.get("session_id")) for row in records if _text(row.get("session_id")))
    distribution_rows: list[dict[str, Any]] = []
    for field, output_name in (
        ("_rasa_label", "rasa_label"),
        ("_performer_id", "performer_id"),
        ("session_id", "session_id"),
        ("source_file", "source_file"),
        ("_annotation_status", "annotation_status"),
        ("_expert_status", "expert_review_status"),
        ("_consent_status", "consent_status"),
    ):
        counts = Counter(
            _text(row.get(field))
            for row in records
            if not _is_empty(row.get(field))
        )
        for category, count in sorted(counts.items()):
            category_rows = [
                row for row in records if _text(row.get(field)) == category
            ]
            distribution_rows.append(
                {
                    "dimension": output_name,
                    "value": category,
                    "sample_count": count,
                    "distinct_performers": len(
                        {
                            row["_performer_id"]
                            for row in category_rows
                            if row["_performer_id"]
                        }
                    ),
                }
            )

    performer_rows = [
        {
            "performer_id": performer_id,
            "sample_count": count,
            "verified": all(
                row["_performer_verified"]
                for row in records
                if row["_performer_id"] == performer_id
            ),
            "rasa_labels": "|".join(
                sorted(
                    {
                        row["_rasa_label"]
                        for row in records
                        if row["_performer_id"] == performer_id
                        and row["_rasa_label"]
                    }
                )
            ),
            "session_count": len(
                {
                    _text(row.get("session_id"))
                    for row in records
                    if row["_performer_id"] == performer_id
                    and _text(row.get("session_id"))
                }
            ),
        }
        for performer_id, count in sorted(performer_counts.items())
    ]
    session_rows = [
        {
            "session_id": session_id,
            "sample_count": count,
            "performer_ids": "|".join(
                sorted(
                    {
                        row["_performer_id"]
                        for row in records
                        if _text(row.get("session_id")) == session_id
                        and row["_performer_id"]
                    }
                )
            ),
            "rasa_labels": "|".join(
                sorted(
                    {
                        row["_rasa_label"]
                        for row in records
                        if _text(row.get("session_id")) == session_id
                        and row["_rasa_label"]
                    }
                )
            ),
        }
        for session_id, count in sorted(session_counts.items())
    ]
    source_video_rows = []
    for key, info in sorted(file_records.items()):
        path = Path(info["source_file"])
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        rows = [row for row in records if row_file_keys.get(row["_sample_id"]) == key]
        positions = {
            (_parse_int(row.get("frame_number")), _parse_int(row.get("timestamp_ms")))
            for row in rows
        }
        source_video_rows.append(
            {
                "source_file": info["source_file"],
                "sample_count": len(rows),
                "unique_positions": len(positions),
                "repeated_positions": max(0, len(rows) - len(positions)),
                "performer_ids": "|".join(
                    sorted({row["_performer_id"] for row in rows if row["_performer_id"]})
                ),
                "rasa_labels": "|".join(
                    sorted({row["_rasa_label"] for row in rows if row["_rasa_label"]})
                ),
                "frame_count": info.get("frame_count"),
                "fps": info.get("fps"),
                "duration_ms": info.get("duration_ms"),
                "read_status": info.get("read_status"),
            }
        )

    missing_or_unverified = sum(
        not row["_performer_verified"] for row in records
    )
    if missing_or_unverified:
        _add_issue(
            issues,
            "WARNING",
            "performer_independence_not_established",
            f"{missing_or_unverified} records do not have a verified pseudonymous performer identity; no performer-independent claim is supported.",
        )

    class_counts = {label: len(rows) for label, rows in labels_by_class.items()}
    return {
        "class_summary": class_rows,
        "performer_summary": performer_rows,
        "session_summary": session_rows,
        "source_video_summary": source_video_rows,
        "distribution_summary": distribution_rows,
        "class_counts": class_counts,
        "split_assigned": split_assigned,
    }


def _file_inventory_rows(file_records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for info in sorted(file_records.values(), key=lambda item: item["source_file"]):
        rows.append(
            {
                "source_file": info["source_file"],
                "file_type": info["file_type"],
                "sample_count": info["sample_count"],
                "sample_ids": "|".join(info["sample_ids"]),
                "read_status": info["read_status"],
                "image_format": info["image_format"],
                "width": info["width"],
                "height": info["height"],
                "sha256": info["sha256"],
                "dhash": (
                    f"{info['dhash']:016x}" if info.get("dhash") is not None else ""
                ),
                "bytes": info["bytes"],
                "frame_count": info["frame_count"],
                "fps": info["fps"],
                "duration_ms": info["duration_ms"],
                "video_metadata_status": info["video_metadata_status"],
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cleaned = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cleaned) + " |")
    return "\n".join(lines)


def _render_report(
    dataset_root: Path,
    metadata_file: Path,
    records: list[dict[str, Any]],
    file_records: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    duplicate_stats: list[dict[str, Any]],
    issues: list[Issue],
    near_duplicates: bool,
    dhash_threshold: int,
) -> str:
    counts = Counter(issue.severity for issue in issues)
    if counts["ERROR"]:
        status = "Errors found — fix or exclude affected records before dataset use."
    elif counts["WARNING"] or counts["POTENTIAL_LABEL_CONFLICT"]:
        status = "Warnings found — review them before deciding the dataset is ready."
    else:
        status = "No blocking issues found by these checks."

    class_table_rows = []
    for row in summary["class_summary"]:
        class_table_rows.append(
            [
                row["rasa_label"],
                row["sample_count"],
                row["verified_performers_eligible_for_ml"],
                row["train_verified_performers"],
                row["validation_verified_performers"],
                row["test_verified_performers"],
                row["split_status"],
            ]
        )

    severity_sections = []
    for severity, heading in (
        ("ERROR", "Errors — fix or exclude before use"),
        ("WARNING", "Warnings — manual review"),
        ("POTENTIAL_LABEL_CONFLICT", "Potential label conflicts — not automatic relabeling"),
        ("INFO", "Informational findings"),
    ):
        selected = [issue for issue in issues if issue.severity == severity]
        severity_sections.append(f"## {heading}\n")
        if not selected:
            severity_sections.append("- None found.\n")
            continue
        counts_by_code = Counter(issue.code for issue in selected)
        severity_sections.append(
            _markdown_table(
                ["Check", "Count", "Example"],
                [
                    [
                        code,
                        count,
                        next(
                            (
                                issue.sample_id or issue.message
                                for issue in selected
                                if issue.code == code
                            ),
                            "",
                        ),
                    ]
                    for code, count in sorted(counts_by_code.items())
                ],
            )
        )
        severity_sections.append(
            "\nSee `navarasa_pilot_validation_issues.csv` for each record-level finding.\n"
        )

    file_status_counts = Counter(info["read_status"] for info in file_records.values())
    unique_performers = len(
        {row["_performer_id"] for row in records if row["_performer_id"]}
    )
    unique_sessions = len(
        {_text(row.get("session_id")) for row in records if _text(row.get("session_id"))}
    )
    video_count = len(summary["source_video_summary"])
    split_note = (
        "A split column was present and assigned groups were checked for leakage."
        if summary["split_assigned"]
        else "No split was generated. This report only assesses future split feasibility."
    )

    duplicate_table = _markdown_table(
        ["Metric", "Value"],
        [[row["metric"], row["value"]] for row in duplicate_stats],
    )
    class_table = _markdown_table(
        [
            "Rasa",
            "Samples",
            "Verified performers eligible for ML",
            "Train performers",
            "Validation performers",
            "Test performers",
            "Split status",
        ],
        class_table_rows,
    )
    report = [
        "# Navarasa Pilot Dataset Validation Report",
        "",
        f"**Overall status:** {status}",
        "",
        "This is a read-only preflight. It does not modify source files, relabel samples, remove duplicates, generate a split, or train a model.",
        "",
        "## Run details",
        "",
        f"- Dataset directory: `{dataset_root.name}`",
        f"- Metadata file: `{metadata_file.name}`",
        f"- Validation time: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Samples in metadata: **{len(records)}**",
        f"- Referenced unique files: **{len(file_records)}**",
        f"- Unique non-empty performer IDs: **{unique_performers}**",
        f"- Unique non-empty sessions: **{unique_sessions}**",
        f"- Referenced source videos: **{video_count}**",
        f"- File read statuses: `{json.dumps(dict(file_status_counts), sort_keys=True)}`",
        f"- Errors: **{counts['ERROR']}**; warnings: **{counts['WARNING']}**; potential label conflicts: **{counts['POTENTIAL_LABEL_CONFLICT']}**",
        f"- Near-duplicate search: **{'enabled (64-bit dHash, threshold ' + str(dhash_threshold) + ')' if near_duplicates else 'not run'}**",
        f"- Split check: {split_note}",
        "",
        "## Class distribution and performer support",
        "",
        "The proposed split planning floors are 5 verified performers in training, 3 in validation, and 5 in test per class. These are screening thresholds, not a guarantee of statistical sufficiency. A class below the threshold is flagged rather than balanced by moving the same performer across splits.",
        "",
        class_table,
        "",
        "## Duplicate review",
        "",
        duplicate_table,
        "",
        "Duplicate and near-duplicate findings are candidates for review only. The tool does not delete images or decide that a label is wrong. Exact or near-identical samples with different labels are reported as potential conflicts.",
        "",
        "## Split feasibility and limitations",
        "",
        "- " + split_note,
        "- Performer independence is only supportable when `performer_id_verified` is true and the declared source is `consent_registry_verified`. The validator checks these metadata declarations; it cannot independently prove identity or consent.",
        "- A filename-derived prefix is not accepted as a verified performer ID.",
        "- Samples with unknown IDs, unapproved consent, non-final annotations, missing/corrupt files, or unresolved source relationships reduce the eligible performer counts.",
        "- Sessions, source groups, source files, duplicate groups, and any supplied split are checked for cross-split overlap. Near-hash matches are warnings until manually reviewed.",
        "- No split is silently generated. If there are too few independent performers, collect more data and report per-class performer counts.",
        "",
        *severity_sections,
        "## Machine-readable outputs",
        "",
        "- `navarasa_pilot_validation_summary.json`: run totals, findings, and split feasibility.",
        "- `navarasa_pilot_validation_issues.csv`: every error, warning, and potential label conflict.",
        "- `navarasa_pilot_validation_inventory.csv`: referenced files, dimensions/read status, hashes, and available video metadata.",
        "- `navarasa_pilot_validation_class_summary.csv`: per-class samples and verified performer counts by split.",
        "- `navarasa_pilot_validation_distribution.csv`: counts by rasa, performer, session, source file, annotation, expert-review, and consent status.",
        "- `navarasa_pilot_validation_performers.csv`, `..._sessions.csv`, and `..._source_videos.csv`: traceable group counts.",
        "- `navarasa_pilot_validation_duplicate_groups.csv` and `..._duplicate_pairs.csv`: exact/near-duplicate candidates and potential label conflicts.",
        "",
        "## Interpretation",
        "",
        "Errors indicate a schema, consent, path, media, or split problem that needs correction or explicit exclusion. Warnings require a person to review metadata or media. Potential label conflicts are not proof of mislabeling. Informational counts describe this collected sample only. Passing these checks does not prove that labels are artistically correct, that all expressions are visible, or that a future model will generalize.",
        "",
    ]
    return "\n".join(report)


def validate_dataset(
    dataset_dir: Path,
    metadata_file: Path,
    output_dir: Path | None = None,
    near_duplicates: bool = False,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> dict[str, Any]:
    """Validate metadata/media read-only and write Markdown, JSON, and CSV reports."""
    dataset_root = Path(dataset_dir).resolve()
    metadata_path = Path(metadata_file).resolve()
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_root}")
    if not metadata_path.is_file():
        raise ValueError(f"Metadata file does not exist: {metadata_path}")
    if not 0 <= dhash_threshold <= 64:
        raise ValueError("dhash_threshold must be between 0 and 64.")
    report_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else Path(__file__).resolve().parent / "reports"
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    rows, columns, issues = _read_metadata(metadata_path)
    missing_columns = sorted(REQUIRED_FIELDS.difference(columns))
    records = _validate_metadata(rows, columns, issues)
    file_records, row_file_keys = _inspect_files(
        dataset_root, records, issues, near_duplicates
    )
    duplicate_groups, duplicate_pairs, duplicate_stats = _duplicate_analysis(
        records,
        file_records,
        row_file_keys,
        issues,
        near_duplicates,
        dhash_threshold,
    )
    _check_group_split_leakage(records, issues, "split" in columns)
    summaries = _summaries(
        records,
        file_records,
        row_file_keys,
        "split" in columns,
        issues,
    )

    issue_rows = [asdict(issue) for issue in issues]
    inventory_rows = _file_inventory_rows(file_records)
    issue_counts = Counter(issue.severity for issue in issues)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "dataset_directory": dataset_root.name,
        "metadata_file": metadata_path.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(records),
        "required_fields_missing": missing_columns,
        "file_count": len(file_records),
        "file_read_status_counts": dict(
            Counter(info["read_status"] for info in file_records.values())
        ),
        "class_counts": summaries["class_counts"],
        "performer_count": len(summaries["performer_summary"]),
        "verified_performer_count": sum(
            performer["verified"] for performer in summaries["performer_summary"]
        ),
        "session_count": len(summaries["session_summary"]),
        "source_video_count": len(summaries["source_video_summary"]),
        "near_duplicate_search_enabled": near_duplicates,
        "dhash_threshold": dhash_threshold if near_duplicates else None,
        "split_generated": False,
        "split_column_present": "split" in columns,
        "split_assigned": summaries["split_assigned"],
        "split_performer_floors": SPLIT_PERFORMER_FLOORS,
        "minimum_verified_performers_per_class_for_planning": MINIMUM_PERFORMERS_FOR_PLANNING,
        "class_split_feasibility": summaries["class_summary"],
        "duplicate_statistics": duplicate_stats,
        "issues": {
            "error_count": issue_counts["ERROR"],
            "warning_count": issue_counts["WARNING"],
            "potential_label_conflict_count": issue_counts["POTENTIAL_LABEL_CONFLICT"],
            "items": issue_rows,
        },
        "output_files": [
            "navarasa_pilot_validation_report.md",
            "navarasa_pilot_validation_summary.json",
            "navarasa_pilot_validation_issues.csv",
            "navarasa_pilot_validation_inventory.csv",
            "navarasa_pilot_validation_class_summary.csv",
            "navarasa_pilot_validation_distribution.csv",
            "navarasa_pilot_validation_performers.csv",
            "navarasa_pilot_validation_sessions.csv",
            "navarasa_pilot_validation_source_videos.csv",
            "navarasa_pilot_validation_duplicate_groups.csv",
            "navarasa_pilot_validation_duplicate_pairs.csv",
        ],
    }

    prefix = "navarasa_pilot_validation_"
    (report_dir / f"{prefix}summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_csv(
        report_dir / f"{prefix}issues.csv",
        issue_rows,
        ["severity", "code", "message", "sample_id", "source_file", "row_number"],
    )
    _write_csv(
        report_dir / f"{prefix}inventory.csv",
        inventory_rows,
        [
            "source_file",
            "file_type",
            "sample_count",
            "sample_ids",
            "read_status",
            "image_format",
            "width",
            "height",
            "sha256",
            "dhash",
            "bytes",
            "frame_count",
            "fps",
            "duration_ms",
            "video_metadata_status",
        ],
    )
    _write_csv(
        report_dir / f"{prefix}class_summary.csv",
        summaries["class_summary"],
        [
            "rasa_label",
            "sample_count",
            "distinct_performer_ids",
            "verified_performers_eligible_for_ml",
            "meets_future_split_planning_floor",
            "train_verified_performers",
            "validation_verified_performers",
            "test_verified_performers",
            "split_status",
        ],
    )
    _write_csv(
        report_dir / f"{prefix}distribution.csv",
        summaries["distribution_summary"],
        ["dimension", "value", "sample_count", "distinct_performers"],
    )
    _write_csv(
        report_dir / f"{prefix}performers.csv",
        summaries["performer_summary"],
        [
            "performer_id",
            "sample_count",
            "verified",
            "rasa_labels",
            "session_count",
        ],
    )
    _write_csv(
        report_dir / f"{prefix}sessions.csv",
        summaries["session_summary"],
        ["session_id", "sample_count", "performer_ids", "rasa_labels"],
    )
    _write_csv(
        report_dir / f"{prefix}source_videos.csv",
        summaries["source_video_summary"],
        [
            "source_file",
            "sample_count",
            "unique_positions",
            "repeated_positions",
            "performer_ids",
            "rasa_labels",
            "frame_count",
            "fps",
            "duration_ms",
            "read_status",
        ],
    )
    _write_csv(
        report_dir / f"{prefix}duplicate_groups.csv",
        duplicate_groups,
        [
            "duplicate_group_id",
            "duplicate_type",
            "source_file_count",
            "sample_count",
            "sample_ids",
            "source_files",
            "rasa_labels",
            "potential_label_conflict",
            "splits",
            "crosses_assigned_splits",
        ],
    )
    _write_csv(
        report_dir / f"{prefix}duplicate_pairs.csv",
        duplicate_pairs,
        [
            "duplicate_type",
            "hamming_distance",
            "left_source_file",
            "right_source_file",
            "left_sample_ids",
            "right_sample_ids",
            "rasa_labels",
            "potential_label_conflict",
            "splits",
            "crosses_assigned_splits",
        ],
    )
    report_text = _render_report(
        dataset_root,
        metadata_path,
        records,
        file_records,
        summaries,
        duplicate_stats,
        issues,
        near_duplicates,
        dhash_threshold,
    )
    (report_dir / "navarasa_pilot_validation_report.md").write_text(
        report_text, encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only preflight validation for a Bharatanatyam Navarasa pilot dataset."
    )
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for reports (default: ml/reports).",
    )
    parser.add_argument(
        "--near-duplicates",
        action="store_true",
        help="Run optional 64-bit dHash near-duplicate search (Hamming distance <= threshold).",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"dHash Hamming-distance threshold (default: {DEFAULT_DHASH_THRESHOLD}).",
    )
    args = parser.parse_args(argv)
    try:
        summary = validate_dataset(
            args.dataset_dir,
            args.metadata,
            args.output_dir,
            args.near_duplicates,
            args.dhash_threshold,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
        return 2

    issue_summary = summary["issues"]
    print(
        "Validation complete: "
        f"{summary['sample_count']} samples, "
        f"{issue_summary['error_count']} errors, "
        f"{issue_summary['warning_count']} warnings, "
        f"{issue_summary['potential_label_conflict_count']} potential label conflicts."
    )
    print("Reports written to:", str(args.output_dir or Path(__file__).resolve().parent / "reports"))
    return 1 if issue_summary["error_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
