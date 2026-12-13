# Navarasa Dataset Metadata Schema

## Design goals

The metadata must make it possible to trace a sample to its performer, recording session, and source clip without putting the performer's identity into the ML dataset. It must preserve disagreements and extraction failures rather than silently turning them into a label or zero-valued feature.

The current project manifest contains `source_path`, canonical `label`, filename-inferred `performer_group`, an inference-confidence field, augmentation flag, hashes, image properties, and split. The filename group is not a verified dancer identity. The current MediaPipe extractor produces 1,434 face-landmark values and 52 blendshape scores; missing detections are represented as zeros in feature arrays but excluded from model fitting/scoring. New collection records must explicitly preserve extraction status.

## Recommended files and record keys

Use UTF-8 JSON Lines (`.jsonl`) so camera conditions and annotation history can be structured. Keep two linked source-of-truth record types:

1. **`samples.jsonl`** — one record per clip or derived frame/segment. `sample_id` is unique here.
2. **`annotations.jsonl`** — one record per annotator's decision for a `sample_id`. Multiple rows per sample are expected. The composite key is `annotation_id`; never overwrite an annotator's original label with an adjudicated one.

The validator input is a **sample-level export** in CSV or JSONL: one row/object per `sample_id`, joining sample metadata to the selected current annotation status and label. Keep the two source-of-truth files if desired, but do not pass the multi-row annotation event log directly to the validator; repeated IDs in that export are intentional annotation history, while duplicate IDs in the sample-level export are an error. For a small pilot, the source records may instead be stored in one joined table, provided it has one row per sample and retains the annotation history separately.

## `samples.jsonl` fields

| Field | Type / allowed values | Meaning and handling |
|---|---|---|
| `sample_id` | String, unique | Random non-identifying ID for a clip, frame, or labeled time segment. |
| `performer_id` | String, pseudonymous | Random study code, for example `p_004`; the re-identification key is kept separately and encrypted. |
| `performer_id_verified` | Boolean | True only when the data steward has confirmed that this pseudonymous ID maps consistently to one consenting performer. This is a declared provenance check, not a way to identify a person from an image. |
| `performer_id_source` | `consent_registry_verified`, `filename_inference`, `unknown` | Records how performer linkage was established. Filename-derived prefixes are never considered verified identity. |
| `session_id` | String, pseudonymous | Recording session code; all clips from that session remain traceable. |
| `clip_id` | String | Stable ID for the source clip. Frames from one clip share this value. |
| `source_group_id` | String | Group for files derived from one source video/performance; used to keep derivatives together. |
| `source_file` | Relative path/string | Pseudonymous path to the protected original, not a personal filename or absolute home path. |
| `media_type` | `image`, `video_clip`, `video_segment`, `derived_frame` | Identifies the recorded/derived media unit. |
| `frame_number` | Integer or null | Zero-based frame index when available. |
| `timestamp_ms` | Integer or null | Start/representative timestamp in the source clip. |
| `timestamp_end_ms` | Integer or null | End timestamp for a labeled video segment. |
| `consent_status` | `pending`, `approved_internal`, `approved_internal_and_features`, `restricted`, `withdrawn` | Scope of permission. `withdrawn` records are removed from active media/manifests; retain only a non-identifying deletion log if needed. |
| `consent_record_ref` | Pseudonymous string | Reference to the separately protected consent record; never include name/contact details here. |
| `capture_date` | ISO date `YYYY-MM-DD` | Capture date. Restrict access; use coarser dates in any shared release if exact dates are unnecessary. |
| `camera_conditions` | JSON object | Record resolution, frame rate, camera height/angle, approximate distance, lighting/setup ID, and relevant changes. Do not record GPS or device serial numbers. |
| `face_visibility_status` | `full`, `partly_occluded`, `clipped`, `multiple_faces`, `not_assessed` | Human quality-review status for eyes, brows, nose, and mouth visibility. |
| `feature_extraction_status` | `not_run`, `success`, `face_not_detected`, `blendshapes_missing`, `failed`, `needs_review` | Keep missing detection distinct from a valid neutral face. |
| `duplicate_group_id` | String or null | Exact/perceptual duplicate cluster after review; candidate status should be recorded until confirmed. |
| `split` | `unassigned`, `train`, `validation`, `test` | Assigned only after the group-based split is frozen; include split-manifest version separately. |
| `rubric_version` | String | Version of the teacher-reviewed prompts/rubric used for this sample. |
| `notes` | De-identified text | Only technical/performance-context observations needed for the study. No names, contact details, health details, or speculation about identity. |

Add a `prompt_id` and `prompt_variant` when a teacher-approved prompt is used. Do not encode the rasa in the filename or prompt ID in a way that leaks it to the model.

## `annotations.jsonl` fields

| Field | Type / allowed values | Meaning |
|---|---|---|
| `annotation_id` | String, unique | ID for this annotation event. |
| `sample_id` | String | Foreign key to `samples.jsonl`. |
| `annotator_id` | Pseudonymous string | Separate code for each annotator; do not use names or initials. |
| `annotation_role` | `independent`, `expert_adjudicator` | Distinguishes blind first-pass labels from adjudication. |
| `rasa_label` | One canonical label or null | `Shringara`, `Hasya`, `Karuna`, `Raudra`, `Veera`, `Bhayanaka`, `Bibhatsa`, `Adbhuta`, or `Shanta`; null while pending/insufficient evidence. |
| `annotation_status` | `pending`, `independent_annotated`, `needs_expert`, `adjudicated`, `insufficient_visual_evidence`, `unusable` | Workflow status. |
| `expert_review_status` | `not_requested`, `pending`, `confirmed`, `revised`, `unresolved` | Records whether and how expert review occurred. |
| `confidence` | Optional `low`, `medium`, `high` | Annotator's subjective certainty; not a model score. |
| `rationale_code` | Optional controlled code | Short cue/context category from the approved rubric; avoid unsupported free-form emotion claims. |
| `annotated_at` | ISO datetime | Timestamp of annotation, with timezone. |
| `rubric_version` | String | The exact guide version used. |

When disagreement is resolved, add an adjudication record with the expert's `rasa_label`, `annotation_role=expert_adjudicator`, `annotation_status=adjudicated`, and the appropriate `expert_review_status`. Preserve the independent records. The training manifest should use only the adjudicated/approved label selected by the protocol.

## Example joined annotation record

The example is fictional and contains no performer identity:

```json
{
  "annotation_id": "a_000381",
  "sample_id": "s_000127",
  "performer_id": "p_004",
  "performer_id_verified": true,
  "performer_id_source": "consent_registry_verified",
  "session_id": "sess_004_b",
  "clip_id": "clip_004_017",
  "source_group_id": "source_004_017",
  "source_file": "raw/p_004/sess_004_b/clip_004_017.mp4",
  "media_type": "derived_frame",
  "frame_number": 93,
  "timestamp_ms": 3100,
  "timestamp_end_ms": null,
  "rasa_label": "Raudra",
  "annotator_id": "ann_02",
  "annotation_role": "independent",
  "annotation_status": "independent_annotated",
  "expert_review_status": "pending",
  "consent_status": "approved_internal_and_features",
  "consent_record_ref": "consent_ref_004",
  "capture_date": "2026-12-10",
  "camera_conditions": {
    "resolution": "1920x1080",
    "fps": 30,
    "camera_angle": "eye_level",
    "distance_band": "about_1.5m",
    "lighting_setup": "soft_front_light"
  },
  "face_visibility_status": "full",
  "feature_extraction_status": "not_run",
  "duplicate_group_id": null,
  "split": "unassigned",
  "rubric_version": "draft-0.1",
  "confidence": "medium",
  "rationale_code": "teacher_prompted_performance",
  "annotated_at": "2026-12-11T15:20:00+05:30",
  "notes": ""
}
```

In the normalized two-file design, sample-level fields live in `samples.jsonl` and annotation fields in `annotations.jsonl`; this joined example illustrates the fields available after joining by `sample_id`.

## Leakage-safe split strategy

The pilot should test this procedure, not be treated as a statistically reliable model benchmark.

1. **Freeze the eligible records first.** Include only samples with consent for the intended use and an adjudicated label. Keep rejected, withdrawn, pending, and insufficient-evidence samples out of the training manifest while preserving the appropriate restricted audit trail.
2. **Build indivisible groups.** Join records that share a `performer_id`; keep all of that performer's sessions together. Keep every `session_id` and source clip/video with its derived frames/crops together as well. Group exact-hash duplicates together. Use perceptual-hash matches as candidate links for human review; once confirmed as the same or near-identical source, keep the cluster together. If a clip contains multiple performers, group all of them together or exclude that clip from the core split.
3. **Assign groups, not frames.** A practical target is approximately 70% of performer groups for training, 15% for validation, and 15% for test. Exact image counts can differ because performers and their source groups are indivisible. Use a fixed random seed and a stratified-group assignment procedure that balances the number of distinct performers contributing each class, not just the number of images.
4. **Audit class coverage before freezing.** For every class and split, report both sample counts and distinct performer counts. As a planning floor (not a guarantee of statistical sufficiency), aim for at least 5 distinct performers/class in training, 3 in validation, and 5 in test. A class below a floor must be called out as under-supported; do not duplicate, augment, or move the same performer across splits to fill it.
5. **Handle missing provenance honestly.** Samples with unknown performer identity cannot support a performer-independent claim. Keep them in a separate exploratory pool or exclude them from the independent evaluation; do not assign random pseudonyms after the fact to make them appear independent.
6. **Freeze and version the split manifest.** Record the seed, grouping rules, group IDs, split assignment, rubric version, and manifest version. Inspect near-duplicate candidates across splits before locking it. If a source relationship is discovered later, revise the split and report the change rather than keeping a known leak.
7. **Protect the test set.** Fit scalers and other learned preprocessing only on training data. Use validation for model selection. Evaluate the held-out test set only after the pipeline and decision rules are frozen; do not tune repeatedly against it.

If a class lacks enough independent performers in validation or test, mark its class-specific generalization result as exploratory/not reliably estimable and collect more performers. Even meeting the planning floors does not by itself guarantee a precise estimate. Report the number of distinct test performers and source sessions, per class, alongside image counts and metrics. Report face-detection/feature-extraction coverage separately from classifier metrics. The 6–8 person pilot in the checklist is too small to meet these floors; it should validate consent, capture, and annotation workflows, not support a final train/validation/test claim.

## Why IDs and grouping matter

- **`performer_id`** lets the project hold every sample from one dancer in a single split. Without it, frames of the same person can appear in both training and test data and inflate evaluation.
- **`session_id`** links recordings made under the same conditions and helps trace session-specific lighting, costume, or camera effects.
- **`clip_id`/`source_group_id`** keep extracted frames, crops, and edits tied to their original source. Frames from one video are correlated, not independent performers or performances.
- **`duplicate_group_id`** flags exact/near-duplicate candidates so they cannot cross splits. A perceptual hash is only a review signal; it does not prove a shared performer or incorrect label.

Keep performer identity and consent contact details in a separate encrypted registry. Never add legal names, email addresses, phone numbers, social handles, or face-recognition/identity guesses to the ML dataset. A pseudonymous ID is a linkage key, not proof of anonymity.

