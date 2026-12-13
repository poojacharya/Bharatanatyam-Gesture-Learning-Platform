# Draft Navarasa Annotation Guide

## Status and intended use

This is a **proposed operational guide for review**, not an authoritative definition of Bharatanatyam or a substitute for a qualified teacher's guidance. The project already uses these nine canonical label spellings in its [label mapping](../ml/models/navarasa/label_mapping.json). Familiar English glosses below are shorthand only; a qualified Bharatanatyam teacher must validate the terminology, prompts, facial cues, and class boundaries before annotation begins.

Rasa is not reducible to a facial expression in one still image. A face-only dataset can record visible cues in a teacher-directed performance, but cannot by itself establish the full artistic rasa, context, bhava, or correctness of an enactment. Annotators must label the **approved performance target**, not guess a performer's internal emotional state.

The cue lists are possibilities to notice, not required checkboxes. They may vary with performer, style, scene, camera angle, costume, and teaching lineage. Do not assign a class solely because one cue (such as open eyes or a smile) appears.

## Annotation procedure

1. The teacher prepares a versioned rubric and short approved prompts for all nine categories. A prompt should specify the intended performance label without coaching one rigid facial template.
2. Two annotators independently review each clip/frame using the assigned prompt/context. They should not see the model prediction or one another's first label.
3. Each annotator records a canonical label only when the evidence and prompt support it. Record uncertainty, insufficient visibility, or ambiguity as a review status rather than forcing one of the nine labels.
4. Disagreements, low-confidence samples, and the boundary examples below go to a qualified teacher for adjudication. Preserve both original annotations and the adjudicated result.
5. The final dataset label represents the teacher-approved performance category for the sample; it is not a claim about a person's actual feelings or a universal reading of the face.

## Category guidance

### Shringara

- **Working gloss to validate:** love/beauty or an affectionate/attractive mode; not a full rasa definition.
- **Possible visible cues:** a soft or deliberate gaze; subtle eye or brow movement; a gentle smile or relaxed mouth. None is mandatory or unique to Shringara.
- **Potential confusions:** Hasya (smile), Shanta (softness/composure), Karuna (tenderness).
- **Send for expert review when:** a smile is the only cue; the face could equally be affectionate, amused, calm, or sorrowful; the scene/context is not available.

### Hasya

- **Working gloss to validate:** humor, amusement, or laughter; not a definition of every Hasya performance.
- **Possible visible cues:** lifted mouth corners, raised cheeks, narrowed eyes while smiling, or a visibly open laughing mouth.
- **Potential confusions:** Shringara (smile), Adbhuta (open eyes/mouth), Bibhatsa (mouth shape can be misleading).
- **Send for expert review when:** the performer smiles without clear amusement in the approved context, the expression could be ironic or another category, or a still frame captures only an open mouth.

### Karuna

- **Working gloss to validate:** compassion/pathos or sorrow; the intended distinction needs teacher guidance.
- **Possible visible cues:** a softened or lowered gaze; inner brows raised or drawn together; downturned or pressed lips. These cues overlap with other expressions.
- **Potential confusions:** Shanta (quiet face), Bhayanaka (brow/eye tension), Raudra (brow tension), Shringara (tenderness).
- **Send for expert review when:** the face looks calm, worried, or distressed but the performance context is missing; the brow and mouth cues point in different directions.

### Raudra

- **Working gloss to validate:** anger/wrath in a performance context; do not equate any forceful face with Raudra.
- **Possible visible cues:** brows drawn down or inward; focused or widened gaze; tense lips/jaw or an open mouth. Record pose and context because these can overlap.
- **Potential confusions:** Bhayanaka (wide eyes/tension), Veera (firm gaze), Bibhatsa (upper-lip or nose tension).
- **Send for expert review when:** a still cannot distinguish anger from fear or heroic intensity; a series changes expression over time; the face appears tense due to exertion rather than the intended portrayal.

### Veera

- **Working gloss to validate:** courage/heroism or a confident, resolute mode; facial evidence alone may be insufficient.
- **Possible visible cues:** a steady, purposeful gaze; composed brows; controlled or firm mouth. These are tentative observation prompts, not defining rules.
- **Potential confusions:** Raudra (intensity), Shanta (composure), Bhayanaka (alert wide gaze).
- **Send for expert review when:** confidence is inferred only from costume, posture, or a prop; the face is neutral; a firm expression could equally be anger or calmness. Record non-facial context separately if the study includes it.

### Bhayanaka

- **Working gloss to validate:** fear/terror as a performance category; validate the intended distinction with the teacher.
- **Possible visible cues:** widened eyes, raised brows, a tense or open mouth, or a gaze that shifts/avoids. These cues can also communicate surprise.
- **Potential confusions:** Adbhuta (wide eyes/open mouth), Raudra (tension), Karuna (distress).
- **Send for expert review when:** surprise and fear cannot be separated from the face alone; the prompt/context is absent; the expression may be a transition between categories.

### Bibhatsa

- **Working gloss to validate:** aversion/disgust; a teacher should confirm how the project uses this term for performance annotation.
- **Possible visible cues:** nose wrinkling, upper lip raised, asymmetrical mouth, or an avoiding gaze. Do not infer the category from a grimace alone.
- **Potential confusions:** Raudra (facial tension), Hasya (mouth shape), Karuna (downturned mouth).
- **Send for expert review when:** the face appears to show pain, effort, comic exaggeration, or disgust with no prompt/context to distinguish them.

### Adbhuta

- **Working gloss to validate:** wonder/astonishment; not interchangeable with generic surprise.
- **Possible visible cues:** raised brows, widened eyes, a parted mouth, or a lifted/attentive gaze. These are shared with other categories.
- **Potential confusions:** Bhayanaka (wide eyes/open mouth), Hasya (surprised amusement), Shringara (soft gaze).
- **Send for expert review when:** the only evidence is wide eyes or an open mouth; the sample could be fear, surprise, or joy; context is missing.

### Shanta

- **Working gloss to validate:** tranquility/serenity; not simply a neutral or low-energy face.
- **Possible visible cues:** relaxed brows and mouth, a steady or lowered gaze, and an absence of obvious facial tension. A still face alone is not sufficient evidence.
- **Potential confusions:** Karuna (quiet/sad), Shringara (soft), Veera (composed), or a neutral transition.
- **Send for expert review when:** the image is expressionless, the performer is between takes, the face is blurred/occluded, or stillness is being mistaken for Shanta.

## Review labels and disagreement

Use the following workflow statuses rather than adding an unofficial tenth rasa:

- `pending`: not yet reviewed.
- `independent_annotated`: an annotator recorded a first label.
- `needs_expert`: ambiguous, disagreement, or rubric question.
- `adjudicated`: a qualified reviewer recorded the final decision.
- `insufficient_visual_evidence`: the face/sample cannot support a reliable face-only label.
- `unusable`: technical or consent issue; exclude from the active dataset.

An annotation may have a blank `rasa_label` while it is pending or marked insufficient. Do not convert uncertainty to a majority label without review. If the teacher decides the class cannot be determined from the face crop without context, preserve that limitation in the dataset rather than pretending the image provides the missing evidence.

## Questions for the Bharatanatyam teacher

Before collecting labels, ask the teacher to:

1. Confirm or revise each working gloss and the project's intended meaning for all nine labels.
2. Define what evidence is allowed: face alone, approved scene/prompt, or wider performance context.
3. Review the proposed cue lists and identify misleading or missing cues for the school's style/lineage.
4. Give examples of boundary cases, especially Raudra–Bhayanaka–Veera, Shringara–Hasya, Karuna–Shanta, and Adbhuta–Bhayanaka.
5. Decide when a sample is `insufficient_visual_evidence`, when a transition is a separate segment, and who can adjudicate disagreements.

