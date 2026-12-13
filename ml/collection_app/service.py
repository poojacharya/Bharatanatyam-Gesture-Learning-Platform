"""Application rules for importing, annotating, exporting, and validating samples."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import uuid
import zipfile
from typing import Any, Iterable

from PIL import Image

from ml.collection_app import repository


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
IMAGE_FORMAT_EXTENSIONS = {
    "JPEG": {".jpg", ".jpeg"},
    "PNG": {".png"},
    "BMP": {".bmp"},
    "TIFF": {".tif", ".tiff"},
    "WEBP": {".webp"},
}
EXPORT_FIELDS = [
    "sample_id",
    "performer_id",
    "performer_id_verified",
    "performer_id_source",
    "session_id",
    "clip_id",
    "source_group_id",
    "source_file",
    "media_type",
    "frame_number",
    "timestamp_ms",
    "timestamp_end_ms",
    "rasa_label",
    "annotator_id",
    "annotation_status",
    "expert_review_status",
    "consent_status",
    "capture_date",
    "camera_conditions",
    "face_visibility_status",
    "feature_extraction_status",
    "duplicate_group_id",
    "split",
    "rubric_version",
    "notes",
]


def default_workspace_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "BharatanatyamNavarasa" / "workspaces"
    return Path.home() / "AppData" / "Local" / "BharatanatyamNavarasa" / "workspaces"


def create_workspace(workspace_root: Path, name: str) -> dict[str, str]:
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("Enter a short, non-identifying workspace name.")
    if len(cleaned_name) > 80:
        raise ValueError("Workspace name must be 80 characters or fewer.")
    workspace_path = Path(workspace_root).expanduser().resolve() / uuid.uuid4().hex
    return repository.initialize_workspace(workspace_path, cleaned_name)


def new_pseudonymous_id(prefix: str) -> str:
    if prefix not in {"p", "s", "ann", "clip", "src"}:
        raise ValueError(f"Unsupported ID prefix: {prefix}")
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _validate_performer_id(performer_id: str) -> str:
    value = performer_id.strip()
    if not re.fullmatch(r"p_[a-zA-Z0-9_-]{3,32}", value):
        raise ValueError(
            "Performer IDs must use a pseudonymous code such as p_4f81a2c0; "
            "do not enter names or contact details."
        )
    return value


def _validate_annotator_id(annotator_id: str) -> str:
    value = annotator_id.strip()
    if not re.fullmatch(r"ann_[a-zA-Z0-9_-]{3,32}", value):
        raise ValueError(
            "Annotator IDs must be pseudonymous codes such as ann_13ab82ef."
        )
    return value


def _validate_image(data: bytes, filename: str) -> tuple[str, str, int, int]:
    suffix = Path(filename).suffix.lower()
    if not suffix:
        raise ValueError("The uploaded image has no file extension.")
    try:
        with Image.open(BytesIO(data)) as image:
            image_format = image.format or "UNKNOWN"
            width, height = image.size
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
    except Exception as error:
        raise ValueError(
            f"Image could not be decoded ({type(error).__name__}: {error})."
        ) from error

    permitted_extensions = IMAGE_FORMAT_EXTENSIONS.get(image_format)
    if permitted_extensions is None or suffix not in permitted_extensions:
        raise ValueError(
            f"File extension '{suffix}' does not match supported image format "
            f"'{image_format}'."
        )
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    return suffix, image_format, width, height


def _safe_original_path(workspace_path: Path, relative_path: str) -> Path:
    originals_dir = (Path(workspace_path).resolve() / "originals").resolve()
    candidate = (Path(workspace_path).resolve() / relative_path).resolve()
    try:
        candidate.relative_to(originals_dir)
    except ValueError as error:
        raise ValueError("Stored source path escapes the workspace originals folder.") from error
    return candidate


def import_images(
    workspace_path: Path,
    files: Iterable[tuple[str, bytes]],
    metadata: dict[str, Any],
) -> dict[str, list[dict[str, str]]]:
    """Import validated images as byte-identical copies; report duplicates explicitly."""
    workspace_path = Path(workspace_path).resolve()
    database_path = workspace_path / repository.DATABASE_NAME
    if not database_path.is_file():
        raise FileNotFoundError(f"Workspace database not found: {database_path}")

    performer_id = _validate_performer_id(str(metadata.get("performer_id", "")))
    session_id = str(metadata.get("session_id", "")).strip()
    if not re.fullmatch(r"s_[a-zA-Z0-9_-]{3,32}", session_id):
        raise ValueError("Use a pseudonymous session ID such as s_28c41fd0.")
    capture_date = str(metadata.get("capture_date", "")).strip()
    try:
        date.fromisoformat(capture_date)
    except ValueError as error:
        raise ValueError("Capture date must use YYYY-MM-DD format.") from error

    consent_status = str(metadata.get("consent_status", "pending"))
    if consent_status not in CONSENT_STATUSES:
        raise ValueError(f"Unsupported consent status: {consent_status}")
    consent_record_ref = str(metadata.get("consent_record_ref", "")).strip()
    if consent_status not in {
        "approved_internal",
        "approved_internal_and_features",
    }:
        raise ValueError(
            "Images can only be imported after consent for internal project use "
            "has been recorded."
        )
    if not consent_record_ref:
        raise ValueError(
            "Enter a pseudonymous consent-record reference; keep the actual consent "
            "record separately."
        )
    consent_recorded_by = _validate_annotator_id(
        str(metadata.get("consent_recorded_by", ""))
    )
    camera_conditions = metadata.get("camera_conditions", {})
    if not isinstance(camera_conditions, dict):
        raise ValueError("Camera conditions must be supplied as structured fields.")

    performer_verified_value = metadata.get("performer_id_verified", False)
    if not isinstance(performer_verified_value, bool):
        raise ValueError("Performer verification must be a true/false selection.")
    performer_verified = performer_verified_value
    performer_id_source = (
        "consent_registry_verified" if performer_verified else "unknown"
    )
    imported: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []
    originals_dir = workspace_path / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)

    for filename, image_bytes in files:
        display_name = Path(filename).name
        try:
            suffix, image_format, width, height = _validate_image(
                image_bytes, display_name
            )
        except ValueError as error:
            rejected.append({"filename": display_name, "reason": str(error)})
            continue

        digest = sha256(image_bytes).hexdigest()
        existing = repository.find_sample_by_hash(database_path, digest)
        if existing:
            duplicates.append(
                {
                    "filename": display_name,
                    "sample_id": str(existing["sample_id"]),
                }
            )
            continue

        sample_id = f"sample_{uuid.uuid4().hex}"
        relative_path = f"originals/{sample_id}{suffix}"
        destination = _safe_original_path(workspace_path, relative_path)
        temporary_path = originals_dir / f".{sample_id}.part"
        sample = {
            "sample_id": sample_id,
            "sha256": digest,
            "source_file": relative_path,
            "file_extension": suffix,
            "image_format": image_format,
            "width": width,
            "height": height,
            "performer_id": performer_id,
            "performer_id_verified": int(performer_verified),
            "performer_id_source": performer_id_source,
            "session_id": session_id,
            "clip_id": str(metadata.get("clip_id", "")).strip() or None,
            "source_group_id": str(metadata.get("source_group_id", "")).strip() or None,
            "capture_date": capture_date,
            "camera_conditions": json.dumps(
                camera_conditions, sort_keys=True, ensure_ascii=False
            ),
            "media_type": "image",
            "frame_number": metadata.get("frame_number"),
            "timestamp_ms": metadata.get("timestamp_ms"),
            "source_note": str(metadata.get("source_note", "")).strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            with temporary_path.open("xb") as handle:
                handle.write(image_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            temporary_path.replace(destination)
            repository.add_sample(
                database_path,
                sample,
                {
                    "consent_status": consent_status,
                    "consent_record_ref": consent_record_ref,
                    "recorded_by": consent_recorded_by,
                },
            )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise
        imported.append({"filename": display_name, "sample_id": sample_id})

    return {"imported": imported, "duplicates": duplicates, "rejected": rejected}


def annotate_sample(
    workspace_path: Path,
    sample_id: str,
    *,
    annotator_id: str,
    rasa_label: str | None,
    annotation_status: str,
    expert_review_status: str,
    ambiguous: bool,
    notes: str,
    rubric_version: str,
) -> None:
    annotator_id = _validate_annotator_id(annotator_id)
    if annotation_status not in ANNOTATION_STATUSES:
        raise ValueError(f"Unsupported annotation status: {annotation_status}")
    if expert_review_status not in EXPERT_REVIEW_STATUSES:
        raise ValueError(f"Unsupported expert-review status: {expert_review_status}")
    if rasa_label and rasa_label not in RASA_LABELS:
        raise ValueError(f"Unsupported rasa label: {rasa_label}")
    if not rasa_label and annotation_status not in {
        "pending",
        "needs_expert",
        "insufficient_visual_evidence",
        "unusable",
    }:
        raise ValueError("Choose a rasa label or use an uncertainty/rejection status.")
    if annotation_status == "adjudicated" and expert_review_status not in {
        "confirmed",
        "revised",
    }:
        raise ValueError(
            "Adjudicated samples require expert review status confirmed or revised."
        )
    if len(notes) > 4000:
        raise ValueError("Notes must be 4,000 characters or fewer.")
    if len(rubric_version.strip()) > 80 or not rubric_version.strip():
        raise ValueError("Enter a rubric version of 1–80 characters.")

    repository.record_annotation(
        Path(workspace_path).resolve() / repository.DATABASE_NAME,
        sample_id,
        {
            "annotator_id": annotator_id,
            "rasa_label": rasa_label,
            "annotation_status": annotation_status,
            "expert_review_status": expert_review_status,
            "ambiguous": ambiguous,
            "notes": notes.strip(),
            "rubric_version": rubric_version.strip(),
        },
    )


def update_consent(
    workspace_path: Path,
    sample_id: str,
    consent_status: str,
    consent_record_ref: str,
    recorded_by: str,
) -> None:
    if consent_status not in CONSENT_STATUSES - {"withdrawn"}:
        raise ValueError("Use the explicit withdrawal action for withdrawn samples.")
    if consent_status in {
        "approved_internal",
        "approved_internal_and_features",
    } and not consent_record_ref.strip():
        raise ValueError(
            "Approved consent requires a pseudonymous reference to the separate record."
        )
    if len(consent_record_ref.strip()) > 100:
        raise ValueError("Consent reference must be 100 characters or fewer.")
    repository.record_consent(
        Path(workspace_path).resolve() / repository.DATABASE_NAME,
        sample_id,
        consent_status,
        consent_record_ref.strip(),
        _validate_annotator_id(recorded_by),
    )


def set_sample_excluded(
    workspace_path: Path, sample_id: str, excluded: bool, reason: str = ""
) -> None:
    if excluded and not reason.strip():
        raise ValueError("Explain why the sample is excluded.")
    if len(reason) > 500:
        raise ValueError("Exclusion reason must be 500 characters or fewer.")
    repository.set_excluded(
        Path(workspace_path).resolve() / repository.DATABASE_NAME,
        sample_id,
        excluded,
        reason,
    )


def withdraw_sample(workspace_path: Path, sample_id: str) -> None:
    """Remove the app-owned image copy and identifying metadata after confirmation."""
    workspace_path = Path(workspace_path).resolve()
    database_path = workspace_path / repository.DATABASE_NAME
    sample = next(
        (
            item
            for item in repository.list_samples(database_path)
            if item["sample_id"] == sample_id
        ),
        None,
    )
    if sample is None:
        raise KeyError(f"Unknown sample ID: {sample_id}")
    if sample["withdrawn_at"] is not None:
        raise ValueError("This sample is already withdrawn.")
    original_path = _safe_original_path(workspace_path, sample["source_file"])
    quarantine_dir = workspace_path / ".withdrawal-staging"
    quarantine_dir.mkdir(exist_ok=True)
    staged_path = quarantine_dir / f"{sample_id}{sample['file_extension']}"
    if original_path.exists():
        original_path.replace(staged_path)
    try:
        repository.mark_withdrawn(database_path, sample_id)
    except Exception:
        if staged_path.exists():
            staged_path.replace(original_path)
        raise
    try:
        staged_path.unlink(missing_ok=True)
    except OSError as error:
        raise OSError(
            "Withdrawal was recorded, but the app-owned image copy could not be "
            f"removed from {staged_path}. Remove that file manually."
        ) from error


def _export_reasons(sample: dict[str, Any], export_kind: str) -> list[str]:
    reasons = []
    if sample["withdrawn_at"] is not None:
        return ["withdrawn"]
    if sample["excluded"]:
        reasons.append("manually_excluded")
    if sample["consent_status"] not in {
        "approved_internal",
        "approved_internal_and_features",
    }:
        reasons.append("internal_use_consent_not_approved")
    elif not sample.get("consent_record_ref"):
        reasons.append("consent_record_reference_missing")
    if export_kind == "training":
        if sample["consent_status"] != "approved_internal_and_features":
            reasons.append("feature_or_model_use_consent_not_approved")
        if sample["annotation_status"] != "adjudicated":
            reasons.append("annotation_not_adjudicated")
        if sample["expert_review_status"] not in {"confirmed", "revised"}:
            reasons.append("expert_review_not_final")
        if not sample["rasa_label"]:
            reasons.append("rasa_label_missing")
        if sample["ambiguous"]:
            reasons.append("marked_ambiguous")
    return reasons


def export_preview(workspace_path: Path) -> dict[str, Any]:
    samples = repository.list_samples(
        Path(workspace_path).resolve() / repository.DATABASE_NAME
    )
    active_samples = [sample for sample in samples if sample["withdrawn_at"] is None]
    return {
        "total_samples": len(active_samples),
        "qa_eligible": sum(
            not _export_reasons(sample, "qa") for sample in active_samples
        ),
        "training_eligible": sum(
            not _export_reasons(sample, "training") for sample in active_samples
        ),
        "excluded": sum(bool(sample["excluded"]) for sample in active_samples),
        "withdrawn": sum(sample["withdrawn_at"] is not None for sample in samples),
        "pending_consent": sum(
            sample["consent_status"] in {None, "pending"}
            for sample in active_samples
        ),
    }


def _validator_row(sample: dict[str, Any], relative_image_path: str) -> dict[str, Any]:
    return {
        "sample_id": sample["sample_id"],
        "performer_id": sample["performer_id"] or "",
        "performer_id_verified": str(bool(sample["performer_id_verified"])).lower(),
        "performer_id_source": sample["performer_id_source"] or "unknown",
        "session_id": sample["session_id"] or "",
        "clip_id": sample["clip_id"] or "",
        "source_group_id": sample["source_group_id"] or "",
        "source_file": relative_image_path,
        "media_type": sample["media_type"] or "image",
        "frame_number": sample["frame_number"] if sample["frame_number"] is not None else "",
        "timestamp_ms": sample["timestamp_ms"] if sample["timestamp_ms"] is not None else "",
        "timestamp_end_ms": "",
        "rasa_label": sample["rasa_label"] or "",
        "annotator_id": sample["annotator_id"] or "",
        "annotation_status": sample["annotation_status"] or "pending",
        "expert_review_status": sample["expert_review_status"] or "not_requested",
        "consent_status": sample["consent_status"] or "pending",
        "capture_date": sample["capture_date"] or "",
        "camera_conditions": sample["camera_conditions"] or "{}",
        "face_visibility_status": sample["face_visibility_status"] or "not_assessed",
        "feature_extraction_status": sample["feature_extraction_status"] or "not_run",
        "duplicate_group_id": sample["duplicate_group_id"] or "",
        "split": "unassigned",
        "rubric_version": sample["rubric_version"] or "draft-0.1",
        "notes": sample["annotation_notes"] or "",
    }


def export_dataset(workspace_path: Path, export_kind: str) -> dict[str, Any]:
    if export_kind not in {"qa", "training"}:
        raise ValueError("Export kind must be 'qa' or 'training'.")
    workspace_path = Path(workspace_path).resolve()
    database_path = workspace_path / repository.DATABASE_NAME
    samples = repository.list_samples(database_path, include_withdrawn=False)
    eligible = []
    skipped = Counter()
    for sample in samples:
        reasons = _export_reasons(sample, export_kind)
        if reasons:
            skipped.update(reasons)
        else:
            eligible.append(sample)
    if not eligible:
        raise ValueError(
            f"No samples are eligible for the {export_kind} export. "
            "Review consent, exclusion, annotation, and expert-review status."
        )

    export_id = f"{export_kind}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    exports_dir = workspace_path / "exports"
    staging_root = exports_dir / f".{export_id}.staging"
    export_root = exports_dir / export_id
    dataset_dir = staging_root / "dataset"
    image_dir = dataset_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=False)

    import csv

    metadata_path = dataset_dir / "metadata.csv"
    rows = []
    try:
        for sample in eligible:
            source_path = _safe_original_path(workspace_path, sample["source_file"])
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Image for sample {sample['sample_id']} is missing: {source_path}"
                )
            current_hash = sha256(source_path.read_bytes()).hexdigest()
            if current_hash != sample["sha256"]:
                raise ValueError(
                    f"Stored image bytes changed for sample {sample['sample_id']}; "
                    "export stopped without modifying the source."
                )
            filename = f"{sample['sample_id']}{sample['file_extension']}"
            relative_image_path = f"images/{filename}"
            shutil.copyfile(source_path, image_dir / filename)
            rows.append(_validator_row(sample, relative_image_path))

        with metadata_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EXPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        archive_path = staging_root / "dataset.zip"
        with zipfile.ZipFile(
            archive_path, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for file_path in sorted(dataset_dir.rglob("*")):
                if file_path.is_file():
                    archive.write(
                        file_path,
                        Path("dataset") / file_path.relative_to(dataset_dir),
                    )
        (staging_root / "export_manifest.json").write_text(
            json.dumps(
                {
                    "export_id": export_id,
                    "export_kind": export_kind,
                    "sample_count": len(rows),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        staging_root.replace(export_root)
    except Exception as error:
        try:
            shutil.rmtree(staging_root)
        except OSError as cleanup_error:
            raise OSError(
                f"Export failed and incomplete staging data remains at "
                f"{staging_root}; cleanup also failed: {cleanup_error}"
            ) from error
        raise

    dataset_dir = export_root / "dataset"
    metadata_path = dataset_dir / "metadata.csv"
    archive_path = export_root / "dataset.zip"
    return {
        "export_id": export_id,
        "export_kind": export_kind,
        "dataset_dir": str(dataset_dir),
        "metadata_file": str(metadata_path),
        "archive_path": str(archive_path),
        "sample_count": len(rows),
        "skipped_counts": dict(sorted(skipped.items())),
    }


def run_validator(
    dataset_dir: Path,
    metadata_file: Path,
    output_dir: Path,
    *,
    near_duplicates: bool = False,
) -> dict[str, Any]:
    """Run the existing preflight validator; return its real summary unchanged."""
    from ml.validate_navarasa_pilot import validate_dataset

    return validate_dataset(
        Path(dataset_dir),
        Path(metadata_file),
        Path(output_dir),
        near_duplicates=near_duplicates,
    )


def dashboard_summary(workspace_path: Path) -> dict[str, Any]:
    samples = repository.list_samples(
        Path(workspace_path).resolve() / repository.DATABASE_NAME
    )
    active = [sample for sample in samples if sample["withdrawn_at"] is None]
    rasa_counts = Counter(sample["rasa_label"] for sample in active if sample["rasa_label"])
    performer_counts = Counter(
        sample["performer_id"] for sample in active if sample["performer_id"]
    )
    session_counts = Counter(sample["session_id"] for sample in active if sample["session_id"])
    pending_count = sum(
        sample["annotation_status"] in {None, "pending"} for sample in active
    )
    expert_count = sum(
        sample["annotation_status"] == "needs_expert"
        or sample["expert_review_status"] in {"pending", "unresolved"}
        for sample in active
    )
    missing_count = sum(
        any(
            not sample.get(field)
            for field in ("performer_id", "session_id", "capture_date", "camera_conditions")
        )
        or sample.get("consent_status") in {None, "pending"}
        or (
            sample.get("annotation_status") not in {"pending", "unusable"}
            and not sample.get("annotator_id")
        )
        for sample in active
    )
    return {
        "total_samples": len(active),
        "rasa_counts": dict(sorted(rasa_counts.items())),
        "performer_counts": dict(sorted(performer_counts.items())),
        "session_counts": dict(sorted(session_counts.items())),
        "pending_annotations": pending_count,
        "awaiting_expert_review": expert_count,
        "excluded": sum(bool(sample["excluded"]) for sample in active),
        "rejected": sum(
            sample["annotation_status"] == "unusable" for sample in active
        ),
        "withdrawn": sum(sample["withdrawn_at"] is not None for sample in samples),
        "missing_metadata": missing_count,
        "samples": samples,
    }


def storage_health(workspace_path: Path) -> dict[str, list[str]]:
    """Report orphaned and missing app-managed media without deleting anything."""
    workspace_path = Path(workspace_path).resolve()
    database_path = workspace_path / repository.DATABASE_NAME
    samples = repository.list_samples(database_path)
    registered_paths = {
        sample["source_file"]
        for sample in samples
        if sample["source_file"] and sample["withdrawn_at"] is None
    }
    originals_dir = workspace_path / "originals"
    on_disk = {
        str(path.relative_to(workspace_path))
        for path in originals_dir.rglob("*")
        if path.is_file()
    }
    orphaned = sorted(
        relative_path
        for relative_path in on_disk
        if relative_path.endswith(".part") or relative_path not in registered_paths
    )
    missing = sorted(registered_paths.difference(on_disk))
    withdrawal_staging = workspace_path / ".withdrawal-staging"
    staged_withdrawals = sorted(
        str(path.relative_to(workspace_path))
        for path in withdrawal_staging.rglob("*")
        if path.is_file()
    ) if withdrawal_staging.is_dir() else []
    exports_dir = workspace_path / "exports"
    incomplete_exports = sorted(
        path.name
        for path in exports_dir.iterdir()
        if path.is_dir() and path.name.startswith(".") and path.name.endswith(".staging")
    ) if exports_dir.is_dir() else []
    return {
        "orphaned_files": orphaned,
        "missing_files": missing,
        "staged_withdrawals": staged_withdrawals,
        "incomplete_exports": incomplete_exports,
    }


def review_queue(workspace_path: Path) -> list[dict[str, Any]]:
    samples = repository.list_samples(
        Path(workspace_path).resolve() / repository.DATABASE_NAME,
        include_withdrawn=False,
    )
    return [
        sample
        for sample in samples
        if sample["annotation_status"] == "needs_expert"
        or sample["expert_review_status"] in {"pending", "unresolved"}
    ]
