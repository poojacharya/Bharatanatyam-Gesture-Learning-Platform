# Navarasa Pilot Collection Checklist

This checklist is for a small process pilot, not for claiming model performance. Complete the [collection protocol](navarasa_data_collection_protocol.md), [annotation guide](navarasa_annotation_guide.md), and [metadata schema](navarasa_dataset_metadata_schema.md) before recording.

## Practical starting size

- Recruit **6–8 consenting adult Bharatanatyam performers**. Six is a manageable process pilot; aim for eight if recruitment allows.
- Have every performer contribute to all nine labels, with **two short takes per label** (5–10 seconds each). This gives 108–144 source clips for one session, or 12–16 clips per class.
- If feasible, repeat a subset or all performers in a second session on a different day. Record the session IDs and setup changes; a second session is useful variation, not a new independent performer.
- Preserve the original clips. For the existing still-image pipeline, choose at most a few non-adjacent frames per clip and retain their timestamps and source grouping.

This size is a starting point for testing consent, camera setup, annotation agreement, and extraction yield. It is **not statistically sufficient** for a reliable nine-class model or performer-independent performance claim. With six performers, a performer-grouped train/validation/test split would leave very few people in validation and test. Do not use pilot metrics as final evidence.

## Before recording

- [ ] A qualified Bharatanatyam teacher has reviewed the working descriptions, prompts, class boundaries, and ambiguous-case rules for all nine labels.
- [ ] Supervisor/institution approval and any applicable privacy/ethics requirements have been checked.
- [ ] Adult participants received understandable information about identifiable face recordings, feature extraction, access, retention, withdrawal, and any sharing.
- [ ] Consent is recorded before capture. Permission for internal research and permission for public release are separate; public release is off by default.
- [ ] Withdrawal contact and deletion workflow are tested. The consent/contact key is stored separately from ML files.
- [ ] Each participant has a random pseudonymous `performer_id`; each visit has a `session_id`; clips and samples will receive stable IDs.
- [ ] Camera is stable at eye level; planned output is 1080p/30 fps if available; audio, filters, and beauty effects are disabled.
- [ ] Framing test confirms the complete face is visible, in focus, and large enough for later landmark extraction. Lighting and background are acceptable.
- [ ] A teacher-approved prompt sheet covers all nine categories. Recording order is randomized or rotated; each performer will portray all categories.
- [ ] A secure, access-restricted storage location and backup are ready. File naming does not contain real names or contact details.

## During recording

- [ ] Confirm the participant's consent and willingness to continue at the start; remind them they can pause or stop without explanation.
- [ ] Record one short clip per assigned take; log performer, session, clip, prompt variant, date, and camera conditions.
- [ ] Give each performer two takes for each of the nine categories, with neutral resets and rest as needed.
- [ ] Keep setup consistent within a session. If camera, lighting, background, costume, or framing changes, record the change and avoid tying it to only one class.
- [ ] Do not coach an exact facial template unless the teacher's approved prompt explicitly calls for it. Do not ask for genuine distress or personal emotional disclosure.
- [ ] Check that eyebrows, eyes, nose, and mouth remain visible. Pause and correct framing if a hand, hair, jewelry, or movement obscures them.
- [ ] If a take is unclear, preserve it and mark it for review; do not silently change its class.
- [ ] Do not capture bystanders. Keep audio off unless separately justified and consented.

## After recording

- [ ] Verify every expected file exists, opens, and is linked to the right pseudonymous IDs.
- [ ] Copy originals to protected storage and create a restricted backup; do not overwrite originals with crops or converted files.
- [ ] Remove unnecessary GPS/device metadata. Use pseudonymous source paths.
- [ ] Create sample records with source clip/frame relationships, timestamps, capture date, camera conditions, consent status, and rubric version.
- [ ] Log unusable, blurred, clipped, occluded, or missing-face cases; do not silently drop them or assign all-zero features as a valid sample.
- [ ] Calculate exact hashes and near-duplicate candidates. Review candidate clusters and keep all derivatives linked to the same source group.
- [ ] Confirm each performer contributed to all nine classes; summarize counts by **performer and class**, not only total frames.
- [ ] Confirm access is limited to the approved project team and the deletion/withdrawal route still works.

## Annotation

- [ ] Two annotators independently apply the teacher-reviewed rubric without seeing model predictions or one another's first decision.
- [ ] Annotators record the nine canonical spellings only when supported. Use `needs_expert` or `insufficient_visual_evidence` instead of forcing an uncertain label.
- [ ] Record annotator IDs, annotation date, confidence, rubric version, and any allowed rationale code.
- [ ] A qualified teacher reviews disagreements, low-confidence items, and examples where the face alone does not distinguish the intended performance category.
- [ ] Preserve independent annotations and add a separate adjudication record. Never silently overwrite or automatically relabel.
- [ ] Check whether annotators interpret the prompts consistently; discuss rubric wording before expanding the collection.

## Quality and split checks

- [ ] Inspect image sharpness, face size, lighting, clipping, facial visibility, and extraction status by class and performer.
- [ ] Report face-detection/feature-extraction failures separately from expression-classification outcomes.
- [ ] Review exact and perceptual duplicate candidates. Keep frames from one source clip together; do not treat them as independent samples.
- [ ] Verify that each class appears across multiple performers and sessions. A high frame count from one dancer does not provide performer diversity.
- [ ] Before any future evaluation, assign all samples from a performer to one split; keep sessions, source clips, and duplicate groups traceable and on one side of the split.
- [ ] Count independent performers per class in train, validation, and test. Flag missing/low-support classes; do not claim performer-independent evaluation if IDs or grouping are incomplete.
- [ ] Keep the pilot as a process/annotation review set if performer counts are too small for a useful split. Do not tune against a tiny pilot test group.

## Consent and privacy checks

- [ ] No raw image, video, landmark, blendshape, or pseudonymous linkage file is committed to source control or shared publicly by default.
- [ ] The separate consent registry is encrypted and accessible only to the designated data steward.
- [ ] A withdrawal request can be mapped to affected raw clips, derived frames, feature rows, manifests, and backups.
- [ ] The retention/deletion date and process are documented; no new use occurs outside the consent scope.
- [ ] Any public sharing or third-party processing is separately reviewed and explicitly permitted before it happens.

## Go/no-go decision after the pilot

Proceed to a larger collection only after the teacher approves the rubric, consent workflow works, metadata links are complete, the team can find/delete a participant's records, and annotators can consistently identify when a sample needs expert review. The next step is a short rubric-and-camera rehearsal with one or two consenting adults before scheduling the full six-to-eight-person pilot.

