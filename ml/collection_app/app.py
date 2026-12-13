"""Local-only Streamlit interface for Navarasa dataset collection."""

from __future__ import annotations

from datetime import date
import csv
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st

from ml.collection_app import repository, service


ROOT_DIR = Path(__file__).resolve().parents[2]
ANNOTATION_LABELS = {
    "Pending": "pending",
    "Reviewed independently": "independent_annotated",
    "Needs expert review": "needs_expert",
    "Adjudicated": "adjudicated",
    "Insufficient visual evidence": "insufficient_visual_evidence",
    "Rejected / unusable": "unusable",
}
EXPERT_LABELS = {
    "Not requested": "not_requested",
    "Pending": "pending",
    "Confirmed": "confirmed",
    "Revised": "revised",
    "Unresolved": "unresolved",
}
CONSENT_LABELS = {
    "Internal project use only": "approved_internal",
    "Internal use and feature/model work": "approved_internal_and_features",
    "Consent pending": "pending",
    "Restricted": "restricted",
}
UPLOAD_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]


def _show_workspace_creator(
    workspace_root: Path, container: Any, form_key: str
) -> None:
    with container.form(form_key):
        name = st.text_input(
            "Workspace name",
            placeholder="Navarasa pilot — December",
            help="Use a project label, not a performer name.",
        )
        submitted = st.form_submit_button("Create workspace")
    if submitted:
        try:
            workspace = service.create_workspace(workspace_root, name)
        except (OSError, ValueError) as error:
            container.error(str(error))
            return
        st.session_state["collection_workspace_path"] = workspace["path"]
        st.session_state.pop("validation_result", None)
        st.rerun()


def _workspace_sidebar() -> tuple[Path | None, str]:
    workspace_root = Path(
        os.environ.get("NAVARASA_WORKSPACE_ROOT")
        or service.default_workspace_root()
    ).expanduser()
    workspace_root.mkdir(parents=True, exist_ok=True)
    workspaces = repository.list_workspaces(workspace_root)

    st.sidebar.title("Navarasa data")
    st.sidebar.caption("Private local collection workspace")
    if not workspaces:
        st.sidebar.info("Create a workspace to begin.")
        _show_workspace_creator(workspace_root, st.sidebar, "create_workspace_side")
        return None, "Dashboard"

    options = {
        f"{workspace['name']} · {workspace['workspace_id'][:8]}": workspace
        for workspace in workspaces
    }
    labels = list(options)
    current_path = st.session_state.get("collection_workspace_path")
    default_index = next(
        (
            index
            for index, label in enumerate(labels)
            if options[label]["path"] == current_path
        ),
        0,
    )
    selected_label = st.sidebar.selectbox(
        "Dataset workspace", labels, index=default_index
    )
    selected_workspace = options[selected_label]
    st.session_state["collection_workspace_path"] = selected_workspace["path"]

    create_expander = st.sidebar.expander("Create another workspace")
    with create_expander:
        _show_workspace_creator(
            workspace_root, create_expander, "create_workspace_side"
        )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Import samples",
            "Annotate samples",
            "Review queue",
            "Dataset export",
            "Validation results",
        ],
    )
    st.sidebar.caption(
        "No model predictions are used. Do not enter real names or contact details."
    )
    return Path(selected_workspace["path"]), page


def _load_guide() -> str:
    guide_path = ROOT_DIR / "docs" / "navarasa_annotation_guide.md"
    if not guide_path.is_file():
        return "Annotation guide not found in the repository."
    return guide_path.read_text(encoding="utf-8")


def _dashboard(workspace_path: Path) -> None:
    st.title("Dataset dashboard")
    summary = service.dashboard_summary(workspace_path)
    storage_status = service.storage_health(workspace_path)
    if storage_status["orphaned_files"]:
        st.warning(
            "Unregistered files remain in originals after an interrupted import. "
            "They were not deleted; review them before exporting."
        )
        st.dataframe(
            [{"File": path} for path in storage_status["orphaned_files"]],
            hide_index=True,
            width="stretch",
        )
    if storage_status["missing_files"]:
        st.error(
            "Some registered source files are missing. Exports will stop rather "
            "than silently omit them."
        )
        st.dataframe(
            [{"File": path} for path in storage_status["missing_files"]],
            hide_index=True,
            width="stretch",
        )
    if storage_status["staged_withdrawals"]:
        st.error(
            "A withdrawal may have been interrupted. These app-owned files remain "
            "in staging and need manual deletion or recovery."
        )
        st.dataframe(
            [{"File": path} for path in storage_status["staged_withdrawals"]],
            hide_index=True,
            width="stretch",
        )
    if storage_status["incomplete_exports"]:
        st.warning(
            "An export was interrupted. Incomplete staging folders are not offered "
            "to the validator and were not deleted."
        )
        st.dataframe(
            [{"Export staging folder": name} for name in storage_status["incomplete_exports"]],
            hide_index=True,
            width="stretch",
        )
    metrics = st.columns(4)
    metrics[0].metric("Active samples", summary["total_samples"])
    metrics[1].metric("Pending annotation", summary["pending_annotations"])
    metrics[2].metric("Awaiting expert review", summary["awaiting_expert_review"])
    metrics[3].metric("Missing metadata", summary["missing_metadata"])

    secondary = st.columns(4)
    secondary[0].metric("Excluded", summary["excluded"])
    secondary[1].metric("Rejected / unusable", summary["rejected"])
    secondary[2].metric("Withdrawn", summary["withdrawn"])
    secondary[3].metric(
        "Performers with pseudonymous IDs", len(summary["performer_counts"])
    )

    st.subheader("Samples per Rasa")
    st.dataframe(
        [
            {"Rasa": label, "Samples": summary["rasa_counts"].get(label, 0)}
            for label in service.RASA_LABELS
        ],
        hide_index=True,
        width="stretch",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Samples per performer")
        st.dataframe(
            [
                {"Performer ID": key, "Samples": count}
                for key, count in sorted(summary["performer_counts"].items())
            ],
            hide_index=True,
            width="stretch",
        )
    with right:
        st.subheader("Samples per session")
        st.dataframe(
            [
                {"Session ID": key, "Samples": count}
                for key, count in sorted(summary["session_counts"].items())
            ],
            hide_index=True,
            width="stretch",
        )

    with st.expander("Samples needing attention"):
        attention = [
            {
                "Sample ID": sample["sample_id"],
                "Annotation": sample["annotation_status"] or "pending",
                "Consent": sample["consent_status"] or "missing",
                "Excluded": bool(sample["excluded"]),
            }
            for sample in summary["samples"]
            if sample["withdrawn_at"] is None
            and (
                sample["annotation_status"] in {None, "pending", "needs_expert"}
                or sample["consent_status"] in {None, "pending", "restricted"}
                or sample["excluded"]
            )
        ]
        if attention:
            st.dataframe(attention, hide_index=True, width="stretch")
        else:
            st.success("No pending, restricted, or excluded samples.")


def _import_samples(workspace_path: Path) -> None:
    st.title("Import image samples")
    st.info(
        "Images are copied byte-for-byte into this local workspace. The uploaded "
        "filename is not retained. Obtain consent before importing identifiable faces."
    )

    samples = repository.list_samples(
        workspace_path / repository.DATABASE_NAME, include_withdrawn=False
    )
    performer_records: dict[str, bool] = {}
    for sample in samples:
        if sample["performer_id"]:
            performer_records[sample["performer_id"]] = bool(
                sample["performer_id_verified"]
            )

    st.subheader("Sample and capture details")
    performer_options = ["Create new pseudonymous ID"] + sorted(performer_records)
    selected_performer = st.selectbox("Performer ID", performer_options)
    if selected_performer == "Create new pseudonymous ID":
        default_performer_id = st.session_state.setdefault(
            "new_performer_id", service.new_pseudonymous_id("p")
        )
        performer_id = st.text_input(
            "Pseudonymous performer code",
            value=default_performer_id,
            help="Example: p_4f81a2c0. Never use a name, initials, or contact details.",
        )
        performer_verified = st.checkbox(
            "I checked this pseudonymous ID against the separate consent registry",
            value=False,
        )
    else:
        performer_id = selected_performer
        performer_verified = performer_records[selected_performer]
        st.caption(
            "Verification status: "
            + ("verified by project data steward" if performer_verified else "not verified")
        )

    default_session_id = st.session_state.setdefault(
        "new_session_id", service.new_pseudonymous_id("s")
    )
    session_id = st.text_input(
        "Session ID",
        value=default_session_id,
        help="Use the same code for images captured in the same recording session.",
    )
    capture_date = st.date_input("Capture date", value=date.today())

    source_left, source_right = st.columns(2)
    with source_left:
        clip_id = st.text_input(
            "Clip ID (optional)",
            placeholder="clip_74a1c003",
            help="Use when an image came from a particular short video clip.",
        )
        source_group_id = st.text_input(
            "Source group ID (optional)",
            placeholder="src_873ba411",
            help="Keep frames or edits from one source performance linked.",
        )
    with source_right:
        resolution = st.text_input("Resolution", value="1920x1080")
        frame_rate = st.number_input("Frame rate (if known)", min_value=0, value=30)

    camera_left, camera_right = st.columns(2)
    with camera_left:
        camera_angle = st.selectbox(
            "Camera angle", ["eye_level", "slightly_above", "slightly_below", "other"]
        )
    with camera_right:
        lighting_setup = st.text_input(
            "Lighting setup", value="soft_front_light"
        )
    source_note = st.text_input(
        "Source note (technical only; no personal details)",
        help="For example: selected frame from clip_74a1c003. Do not write names or contact details.",
    )

    st.subheader("Consent")
    consent_choice = st.selectbox(
        "Recorded consent scope",
        ["Select a verified consent scope"] + list(CONSENT_LABELS),
    )
    consent_status = CONSENT_LABELS.get(consent_choice, "")
    consent_record_ref = st.text_input(
        "Pseudonymous consent-record reference",
        help="Keep signed consent forms and contact details outside this application.",
    )
    recorded_by = st.text_input(
        "Consent recorded by (annotator code)",
        value=st.session_state.setdefault(
            "annotator_id", service.new_pseudonymous_id("ann")
        ),
    )
    consent_confirmed = st.checkbox(
        "I confirmed this consent scope in the separate consent record."
    )

    uploaded_files = st.file_uploader(
        "Choose image files",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        help="Supported: JPEG, PNG, BMP, TIFF, and WEBP.",
    )
    if st.button("Import selected images", type="primary"):
        if not uploaded_files:
            st.error("Choose at least one image.")
            return
        if not consent_status or not consent_confirmed or not consent_record_ref.strip():
            st.error(
                "Select an approved consent scope, provide its separate record "
                "reference, and confirm that you checked it."
            )
            return
        conditions = {
            "resolution": resolution.strip(),
            "fps": int(frame_rate) if frame_rate else None,
            "camera_angle": camera_angle,
            "lighting_setup": lighting_setup.strip(),
        }
        try:
            result = service.import_images(
                workspace_path,
                [(item.name, item.getvalue()) for item in uploaded_files],
                {
                    "performer_id": performer_id,
                    "performer_id_verified": performer_verified,
                    "session_id": session_id,
                    "clip_id": clip_id,
                    "source_group_id": source_group_id,
                    "capture_date": capture_date.isoformat(),
                    "camera_conditions": conditions,
                    "source_note": source_note,
                    "consent_status": consent_status,
                    "consent_record_ref": consent_record_ref,
                    "consent_recorded_by": recorded_by,
                },
            )
        except (OSError, ValueError) as error:
            st.error(str(error))
            return
        st.success(f"Imported {len(result['imported'])} image(s).")
        if result["imported"]:
            st.dataframe(result["imported"], hide_index=True, width="stretch")
        if result["duplicates"]:
            st.warning("These exact duplicate files were not imported again.")
            st.dataframe(result["duplicates"], hide_index=True, width="stretch")
        if result["rejected"]:
            st.error("Some files could not be imported. Review each reason.")
            st.dataframe(result["rejected"], hide_index=True, width="stretch")


def _annotation_editor(workspace_path: Path, sample: dict[str, Any]) -> None:
    sample_id = sample["sample_id"]
    st.markdown(f"**Sample:** `{sample_id}`")
    st.caption(
        f"Performer `{sample['performer_id'] or 'missing'}` · "
        f"Session `{sample['session_id'] or 'missing'}` · "
        f"Consent `{sample['consent_status'] or 'missing'}`"
    )
    source_path = (
        workspace_path / sample["source_file"]
        if sample.get("source_file")
        else None
    )
    if source_path and source_path.is_file():
        st.image(str(source_path), width="stretch")
    else:
        st.error("Image file is missing. Do not annotate this record.")
        return

    st.markdown("#### Annotation")
    with st.form(f"annotation_{sample_id}"):
        label_options = ["(No label / uncertain)", *service.RASA_LABELS]
        old_label = sample.get("rasa_label")
        label_index = label_options.index(old_label) if old_label in label_options else 0
        selected_label = st.selectbox(
            "Rasa label", label_options, index=label_index, key=f"label_{sample_id}"
        )
        status_by_value = {value: label for label, value in ANNOTATION_LABELS.items()}
        current_status = sample.get("annotation_status") or "pending"
        status_labels = list(ANNOTATION_LABELS)
        current_status_label = status_by_value.get(current_status, "Pending")
        status_index = status_labels.index(current_status_label)
        selected_status_label = st.selectbox(
            "Annotation status",
            status_labels,
            index=status_index,
            key=f"status_{sample_id}",
        )
        expert_by_value = {value: label for label, value in EXPERT_LABELS.items()}
        expert_labels = list(EXPERT_LABELS)
        current_expert_label = expert_by_value.get(
            sample.get("expert_review_status"), "Not requested"
        )
        expert_index = expert_labels.index(current_expert_label)
        selected_expert_label = st.selectbox(
            "Expert review status",
            expert_labels,
            index=expert_index,
            key=f"expert_{sample_id}",
        )
        ambiguous = st.checkbox(
            "Flag as ambiguous / requiring discussion",
            value=bool(sample.get("ambiguous")),
            key=f"ambiguous_{sample_id}",
        )
        annotator_id = st.text_input(
            "Annotator ID (pseudonymous)",
            value=st.session_state.get(
                "annotator_id", service.new_pseudonymous_id("ann")
            ),
            key=f"annotator_{sample_id}",
        )
        notes = st.text_area(
            "Notes (no personal details)",
            value=sample.get("annotation_notes") or "",
            max_chars=4000,
            key=f"notes_{sample_id}",
        )
        rubric_version = st.text_input(
            "Rubric version",
            value=sample.get("rubric_version") or "draft-0.1",
            key=f"rubric_{sample_id}",
        )
        saved = st.form_submit_button("Save annotation")

    if saved:
        try:
            service.annotate_sample(
                workspace_path,
                sample_id,
                annotator_id=annotator_id,
                rasa_label=(
                    None
                    if selected_label == "(No label / uncertain)"
                    else selected_label
                ),
                annotation_status=ANNOTATION_LABELS[selected_status_label],
                expert_review_status=EXPERT_LABELS[selected_expert_label],
                ambiguous=ambiguous,
                notes=notes,
                rubric_version=rubric_version,
            )
        except (KeyError, ValueError, OSError) as error:
            st.error(str(error))
        else:
            st.session_state["annotator_id"] = annotator_id
            st.success("Annotation saved as a new history entry.")
            st.rerun()

    with st.expander("Consent, exclusion, and withdrawal"):
        consent_by_value = {value: label for label, value in CONSENT_LABELS.items()}
        current_consent = sample.get("consent_status")
        consent_options = list(CONSENT_LABELS)
        consent_current_label = consent_by_value.get(
            current_consent, "Consent pending"
        )
        consent_index = consent_options.index(consent_current_label)
        selected_consent_label = st.selectbox(
            "Update consent scope",
            consent_options,
            index=consent_index,
            key=f"consent_{sample_id}",
        )
        consent_ref = st.text_input(
            "Consent reference (separate record)",
            value=sample.get("consent_record_ref") or "",
            key=f"consent_ref_{sample_id}",
        )
        consent_operator = st.text_input(
            "Recorded by (annotator code)",
            value=st.session_state.get(
                "annotator_id", service.new_pseudonymous_id("ann")
            ),
            key=f"consent_by_{sample_id}",
        )
        if st.button("Save consent status", key=f"save_consent_{sample_id}"):
            try:
                service.update_consent(
                    workspace_path,
                    sample_id,
                    CONSENT_LABELS[selected_consent_label],
                    consent_ref,
                    consent_operator,
                )
            except (KeyError, ValueError, OSError) as error:
                st.error(str(error))
            else:
                st.success("Consent status recorded separately from annotations.")
                st.rerun()

        if sample["excluded"]:
            st.warning(
                "This sample is excluded: "
                + (sample.get("exclusion_reason") or "reason not recorded")
            )
            if st.button("Remove exclusion", key=f"include_{sample_id}"):
                service.set_sample_excluded(workspace_path, sample_id, False)
                st.rerun()
        else:
            exclusion_reason = st.text_input(
                "Reason (required to exclude)",
                key=f"exclude_reason_{sample_id}",
            )
            if st.button("Exclude from exports", key=f"exclude_{sample_id}"):
                try:
                    service.set_sample_excluded(
                        workspace_path, sample_id, True, exclusion_reason
                    )
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.success("Sample excluded; its source copy remains unchanged.")
                    st.rerun()

        st.error(
            "Withdrawal deletes this workspace's image copy and annotation details. "
            "It cannot remove your original upload or external backups."
        )
        confirmed = st.checkbox(
            "I have an authorized withdrawal request and want to remove this sample",
            key=f"withdraw_confirm_{sample_id}",
        )
        if st.button(
            "Withdraw sample and delete workspace copy",
            disabled=not confirmed,
            key=f"withdraw_{sample_id}",
        ):
            try:
                service.withdraw_sample(workspace_path, sample_id)
            except (KeyError, OSError, ValueError) as error:
                st.error(str(error))
            else:
                st.success(
                    "Withdrawal recorded. The app-owned image copy and annotation "
                    "history were removed."
                )
                st.rerun()


def _annotate_samples(workspace_path: Path, *, queue_only: bool) -> None:
    st.title("Review queue" if queue_only else "Annotate samples")
    samples = (
        service.review_queue(workspace_path)
        if queue_only
        else repository.list_samples(
            workspace_path / repository.DATABASE_NAME,
            include_withdrawn=False,
        )
    )
    if not samples:
        st.info("No samples are available in this queue.")
        return
    choices = [
        f"{sample['sample_id']} · "
        f"{sample['annotation_status'] or 'pending'} · "
        f"{sample['rasa_label'] or 'unlabelled'}"
        for sample in samples
    ]
    selected = st.selectbox("One image at a time", choices)
    selected_sample = samples[choices.index(selected)]
    _annotation_editor(workspace_path, selected_sample)

    with st.expander("Annotation guide reference"):
        st.markdown(_load_guide())


def _dataset_export(workspace_path: Path) -> None:
    st.title("Dataset export")
    st.warning(
        "Exports contain facial images and are sensitive. Keep them private and "
        "inspect embedded image metadata before any sharing."
    )
    preview = service.export_preview(workspace_path)
    metrics = st.columns(4)
    metrics[0].metric("Active samples", preview["total_samples"])
    metrics[1].metric("Internal-consent QA eligible", preview["qa_eligible"])
    metrics[2].metric("Training eligible", preview["training_eligible"])
    metrics[3].metric("Pending consent", preview["pending_consent"])

    export_choice = st.radio(
        "Export type",
        [
            "QA / review export (approved internal-use consent)",
            "Training-eligible export (feature/model consent + adjudication)",
        ],
    )
    export_kind = "qa" if export_choice.startswith("QA") else "training"
    consent_understood = st.checkbox(
        "I will keep this export in approved private storage."
    )
    if st.button(
        "Create export package",
        type="primary",
        disabled=not consent_understood
        or (
            preview["qa_eligible"] == 0
            if export_kind == "qa"
            else preview["training_eligible"] == 0
        ),
    ):
        try:
            result = service.export_dataset(workspace_path, export_kind)
        except (OSError, ValueError) as error:
            st.error(str(error))
            return
        st.session_state["last_export"] = result
        st.success(
            f"Created {export_kind} export with {result['sample_count']} sample(s)."
        )
        st.code(result["dataset_dir"])
        if result["skipped_counts"]:
            st.caption("Samples not included, grouped by reason:")
            st.dataframe(
                [
                    {"Reason": reason, "Count": count}
                    for reason, count in result["skipped_counts"].items()
                ],
                hide_index=True,
                width="stretch",
            )

    last_export = st.session_state.get("last_export")
    if last_export:
        archive_path = Path(last_export["archive_path"])
        if archive_path.is_file():
            st.download_button(
                "Download ZIP copy",
                data=archive_path.read_bytes(),
                file_name=archive_path.name,
                mime="application/zip",
            )
            st.caption(
                "The ZIP contains byte-identical copies under images/ and a "
                "validator-compatible metadata.csv. Workspace originals are unchanged."
            )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validation_results(workspace_path: Path) -> None:
    st.title("Validation results")
    export_roots = sorted(
        (
            path
            for path in (workspace_path / "exports").glob("*/dataset")
            if (path / "metadata.csv").is_file()
            and not path.parent.name.startswith(".")
            and (path.parent / "export_manifest.json").is_file()
        ),
        reverse=True,
    )
    if not export_roots:
        st.info("Create a QA or training export before running validation.")
        return

    labels = [str(path.relative_to(workspace_path)) for path in export_roots]
    selected_label = st.selectbox("Export to validate", labels)
    dataset_dir = workspace_path / selected_label
    run_near_duplicates = st.checkbox(
        "Run optional perceptual-hash duplicate scan",
        help="This identifies candidates only; it does not merge or relabel samples.",
    )
    if st.button("Run existing dataset validator", type="primary"):
        output_dir = dataset_dir.parent / "validation"
        try:
            summary = service.run_validator(
                dataset_dir,
                dataset_dir / "metadata.csv",
                output_dir,
                near_duplicates=run_near_duplicates,
            )
        except (OSError, ValueError, ImportError) as error:
            st.error(f"Validator could not complete: {error}")
            return
        st.session_state["validation_result"] = {
            "dataset_dir": str(dataset_dir),
            "output_dir": str(output_dir),
            "summary": summary,
        }

    result = st.session_state.get("validation_result")
    if not result or result["dataset_dir"] != str(dataset_dir):
        return
    summary = result["summary"]
    issues = summary["issues"]
    st.caption(f"Validated export: `{result['dataset_dir']}`")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Samples", summary["sample_count"])
    metric_cols[1].metric("Errors", issues["error_count"])
    metric_cols[2].metric("Warnings", issues["warning_count"])
    metric_cols[3].metric(
        "Potential label conflicts", issues["potential_label_conflict_count"]
    )

    st.subheader("Class distribution and split feasibility")
    st.dataframe(
        [
            {
                "Rasa": row["rasa_label"],
                "Samples": row["sample_count"],
                "Verified performers": row["verified_performers_eligible_for_ml"],
                "Train": row["train_verified_performers"],
                "Validation": row["validation_verified_performers"],
                "Test": row["test_verified_performers"],
                "Feasibility": row["split_status"],
            }
            for row in summary["class_split_feasibility"]
        ],
        hide_index=True,
        width="stretch",
    )

    performer_rows = _read_csv(
        Path(result["output_dir"]) / "navarasa_pilot_validation_performers.csv"
    )
    with st.expander("Performer distribution"):
        st.dataframe(performer_rows, hide_index=True, width="stretch")

    duplicate_rows = _read_csv(
        Path(result["output_dir"])
        / "navarasa_pilot_validation_duplicate_groups.csv"
    )
    with st.expander("Exact and near-duplicate groups"):
        if duplicate_rows:
            st.dataframe(duplicate_rows, hide_index=True, width="stretch")
        else:
            st.info("No duplicate groups were reported.")

    for severity, heading in (
        ("ERROR", "Errors — fix or exclude before use"),
        ("WARNING", "Warnings — manual review"),
        ("POTENTIAL_LABEL_CONFLICT", "Potential label conflicts — review manually"),
        ("INFO", "Informational findings"),
    ):
        items = [item for item in issues["items"] if item["severity"] == severity]
        with st.expander(f"{heading} ({len(items)})", expanded=severity == "ERROR" and bool(items)):
            if items:
                st.dataframe(items, hide_index=True, width="stretch")
            else:
                st.caption("None reported.")
    report_file = Path(result["output_dir"]) / "navarasa_pilot_validation_report.md"
    if report_file.is_file():
        st.download_button(
            "Download validator Markdown report",
            data=report_file.read_bytes(),
            file_name=report_file.name,
            mime="text/markdown",
        )


def main() -> None:
    st.set_page_config(
        page_title="Navarasa Collection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    workspace_path, page = _workspace_sidebar()
    st.sidebar.divider()
    st.sidebar.caption("Local research tool · no AI predictions")
    if workspace_path is None:
        st.title("Navarasa collection workspace")
        st.markdown(
            "Create a local workspace to import consented images, annotate them, "
            "and check exports before any later research use."
        )
        st.info(
            "The application stores only pseudonymous IDs and consent status. "
            "Keep signed consent records and identity keys separately."
        )
        return

    if page == "Dashboard":
        _dashboard(workspace_path)
    elif page == "Import samples":
        _import_samples(workspace_path)
    elif page == "Annotate samples":
        _annotate_samples(workspace_path, queue_only=False)
    elif page == "Review queue":
        _annotate_samples(workspace_path, queue_only=True)
    elif page == "Dataset export":
        _dataset_export(workspace_path)
    elif page == "Validation results":
        _validation_results(workspace_path)


if __name__ == "__main__":
    main()
