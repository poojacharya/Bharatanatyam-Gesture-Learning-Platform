# Bharatanatyam Navarasa Data Collection Protocol

## Purpose and limits

This protocol is a practical starting point for collecting consented Bharatanatyam performance images and short clips for research on facial-expression classification. It does **not** define the nine rasas, establish artistic correctness, or imply that a face alone expresses a complete rasa. A qualified Bharatanatyam teacher must review the annotation rubric and prompts before collection.

The current project's Navarasa pipeline expects MediaPipe face landmarks (478 points × 3 values = 1,434 values) and 52 blendshape scores. The selected combined model expects landmarks first, then blendshapes. A missing face is a failed observation, not a neutral expression or a row of valid zero features.

The existing dataset has 46,561 image records across the nine labels, but its manifest includes filename-inferred performer groups, and the audit reports many exact and near-duplicate candidates. The current groups do not verify performer identity. The recent Kathak evaluation (26.59% accuracy, 26.46% macro-F1 over eight represented classes) is an exploratory cross-dataset result, not a Bharatanatyam-specific benchmark. See the [dataset analysis](../ml/dataset_output/analysis_report.md), [diagnostics](../ml/reports/model_improvement_diagnostics.md), and [Kathak error analysis](../ml/reports/navarasa_error_analysis.md).

The existing preparation script also normalizes several legacy folder spellings (for example `Adbhutha`, `Bhayaanaka`, `Bheebhatsya`, `Roudra`, `Shaanta`, and `Shringaara`) to the canonical labels. New annotations should use the canonical spellings in the project mapping. Do not silently rewrite an existing label; preserve its original source value and record any reviewed correction separately.

## 1. Prepare the collection

1. **Agree on the target with a teacher.** Decide whether each label refers to a teacher-directed portrayal, a particular moment in a performance, or another clearly defined annotation target. Keep the nine canonical project labels unchanged: Shringara, Hasya, Karuna, Raudra, Veera, Bhayanaka, Bibhatsa, Adbhuta, and Shanta.
2. **Use safe, consistent prompts.** Have the teacher prepare a short, consistent prompt or performance context for each label. Ask for acted performance, not a personal memory or a genuinely distressing experience. A performer may pause, decline a prompt, or stop at any time.
3. **Recruit consenting adults for the initial pilot.** Do not include minors unless the supervisor/institution has approved the required safeguarding process and guardian consent/assent arrangements.
4. **Create pseudonymous IDs before recording.** Assign a random `performer_id`, `session_id`, and `clip_id`. Do not derive them from a name, phone number, social-media handle, or filename from a personal device.
5. **Prepare the consent and storage plan first.** Explain what will be recorded, who can access it, what processing will occur, how long data will be kept, whether any sharing is planned, and how to withdraw. Do not record until consent and the approved project plan are in place.

## 2. Recording setup

### Framing and visibility

- Use a stable camera at approximately eye level, facing the performer. Avoid handheld motion and digital zoom.
- Record a head-and-shoulders view with the whole head in frame. Keep both eyebrows, both eyes, nose, cheeks, and mouth visible; leave margin around the head so movements are not clipped.
- Prefer a face height of at least about 300 pixels in the recorded frame. A 1080p camera at 30 frames per second is a practical target; use the highest stable setting available and record the actual resolution and frame rate.
- The performer should face mostly toward the camera. Mild, natural head turns are useful variation, but do not make a class depend on a single extreme angle. Record the angle/pose variation in metadata.
- Remove avoidable obstructions such as sunglasses, hands covering the face, hair over the eyes, or masks. Do not ask performers to remove culturally meaningful attire; instead, arrange it so the face remains visible.
- Do not crop or retouch the source recording. If a derived crop is needed later, preserve the original and record the crop procedure separately.

### Lighting, background, and image quality

- Use even, soft light on the face. Avoid strong backlight, harsh shadows across the eyes or mouth, flicker, and blown highlights.
- Use a plain, non-distracting background where practical. Do not make a particular background or room appear only with one rasa.
- Lock focus and exposure if the device allows it. Check that the eyes and mouth are sharp, skin tones are not washed out, and compression artifacts are not obscuring expression cues.
- Disable beauty filters, face reshaping, automatic expression effects, and audio recording. Do not use face-smoothing or synthetic enhancement.
- Keep camera position, lighting, and recording settings reasonably consistent within a session. If they change, log the change rather than silently mixing conditions.

## 3. Capture each performance sample

- Ask each performer to portray **all nine** categories in each planned session. Randomize or rotate the order so one class is not always recorded when the performer is tired or warming up.
- Record short clips, typically 5–10 seconds: a brief neutral setup, the teacher-directed expression, and a short held moment. The teacher decides whether this format is appropriate for the performance cue.
- Allow a reset between takes. A practical starting target is two takes per class per performer. If a take is unclear, record another and mark the earlier take for review; do not silently relabel it.
- If different prompts or performance variants are used, keep them within the teacher-approved category and record a `prompt_id`/variant. Vary one condition at a time where feasible.
- Collect planned variation across performers, sessions, mild head poses, and lighting setups without tying one category exclusively to one person or one setup. Every performer should contribute examples to every class.
- For the current still-image pipeline, retain the original clip and select only a small number of useful frames from it (for example, one to three frames spaced at least one second apart). Record frame numbers or timestamps. These are correlated observations from one clip, not independent samples.
- Do not treat adjacent frames, resized copies, crops, or augmented versions as new independent performances. Keep all derivatives linked to their source clip and performer.
- If a clip contains more than one intended rasa or a transition, record the relevant time ranges as separate sample records. If the intended label is unclear, mark it for review instead of assigning a forced class.

## 4. Consent, privacy, and withdrawal

Obtain informed, voluntary consent in language the performer understands. The consent information should cover:

- The project purpose and that the images/videos contain identifiable faces.
- Recording, storage, human annotation, MediaPipe landmark/blendshape extraction, and possible model training/evaluation.
- Who can access the raw media and derived data, where it will be stored, and the planned retention/deletion date.
- Whether data will remain private to the project or might be shared. Internal research use and public release must be separate choices; public release should be off by default.
- That participation is voluntary, has no effect on a student's/performer's standing, and can be stopped without explanation.
- How to contact the project lead and request withdrawal or deletion, and any limits that apply after results have been irreversibly aggregated or shared.

Keep the signed consent form and contact details in a separate, access-restricted, encrypted location. Store only a pseudonymous `consent_record_ref` and consent status in the ML metadata. Facial images, videos, landmarks, and blendshapes remain sensitive even when names are removed. Do not put them in a public repository, public cloud folder, or third-party service unless the consent and institutional approval explicitly cover that use.

For a withdrawal request, use the separate consent key to find the performer's records. Stop future use and remove the source clips, extracted frames, feature rows, manifests, and project-held copies/backups that can be identified. Keep only a minimal deletion log that does not retain the media or directly identifying details. If data have already been used in a model, tell the performer what has happened; do not promise selective removal from a trained model. Define before collection whether the project will retrain or discard such a model. Follow the supervisor/institution's retention and deletion requirements.

## 5. File handling and quality control

- Store files under pseudonymous paths, for example `raw/p_004/s_002/clip_014.mp4`. Remove location/device metadata that is not needed. Keep a separate encrypted consent-to-ID key.
- Use checksums to detect accidental file changes. Keep an access-controlled backup; do not overwrite originals when creating frames or crops.
- Give each clip and each derived sample a stable, non-identifying ID. Preserve source-video, session, and performer relationships in metadata.
- Review every clip for focus, framing, face visibility, consent status, and correct source linkage. Record failures rather than silently deleting them.
- Run the existing MediaPipe pipeline only in the approved project environment. Record whether face detection, landmarks, and blendshapes succeeded. Never treat an all-zero missing-detection vector as a valid facial expression.
- Review exact duplicates and perceptual-hash near-duplicate candidates. Use them to flag samples for checking, not to automatically change labels.
- Keep label adjudication and data-quality decisions versioned. Do not overwrite the original annotation; store the reviewer, date, reason, and rubric version.

## 6. Stop/go rule

Do not prepare a training manifest until the supervisor-approved consent process, teacher-reviewed label rubric, pseudonymous metadata, withdrawal process, and duplicate/source grouping are in place. A large image count alone is not evidence of reliable labels, independent performers, or a valid evaluation set.

