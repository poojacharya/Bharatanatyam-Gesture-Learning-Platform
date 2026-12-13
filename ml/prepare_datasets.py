import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
NAVARASA_LABELS = {
    "Adbhutha": "Adbhuta",
    "Bhayaanaka": "Bhayanaka",
    "Bheebhatsya": "Bibhatsa",
    "Bheebhatsa": "Bibhatsa",
    "Hasya": "Hasya",
    "Karuna": "Karuna",
    "Roudra": "Raudra",
    "Shaanta": "Shanta",
    "Shringaara": "Shringara",
    "Veera": "Veera",
}


def dhash(image_bytes, size=8):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = np.asarray(image, dtype=np.uint8)
        bits = pixels[:, 1:] > pixels[:, :-1]
        return "".join("1" if bit else "0" for bit in bits.ravel())
    except Exception:
        return None


def hamming_distance(left, right):
    return sum(a != b for a, b in zip(left, right))


def candidate_performer_id(path):
    stem = Path(path).stem
    match = re.match(r"^(.+?)_\d+$", stem)
    if match:
        return f"filename-prefix:{match.group(1)}"
    match = re.match(r"^(.+?)[_-]?frame[_-]?(\d+)$", stem, re.I)
    if match:
        return f"filename-prefix:{match.group(1)}"
    return "unknown"


def decode_image(image_bytes):
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


def split_grouped(labels, groups, seed=42):
    frame = pd.DataFrame({"label": labels, "group": groups})
    unique_groups = frame["group"].nunique()
    if unique_groups < 3:
        raise ValueError(f"Cannot create train/validation/test splits with only {unique_groups} groups.")

    test_split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    trainval_index, test_index = next(test_split.split(frame, frame["label"], frame["group"]))
    trainval = frame.iloc[trainval_index]
    remaining = trainval_index
    val_split = GroupShuffleSplit(n_splits=1, test_size=0.17647, random_state=seed)
    train_index_relative, val_index_relative = next(
        val_split.split(trainval, trainval["label"], trainval["group"])
    )
    train_index = trainval.iloc[train_index_relative].index.to_numpy()
    val_index = trainval.iloc[val_index_relative].index.to_numpy()
    test_index = frame.iloc[test_index].index.to_numpy()
    return train_index, val_index, test_index


def split_stratified(labels, seed=42):
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    trainval, test = train_test_split(
        indices, test_size=0.15, random_state=seed, stratify=np.asarray(labels)
    )
    train, val = train_test_split(
        trainval, test_size=0.17647, random_state=seed,
        stratify=np.asarray(labels)[trainval]
    )
    return train, val, test


def split_exact_duplicate_grouped(records, seed=42):
    frame = pd.DataFrame([
        {
            "label": record["label"],
            "group": record["sha256"],
        }
        for record in records
    ])
    train, val, test = split_grouped(
        frame["label"].tolist(),
        frame["group"].tolist(),
        seed,
    )
    return train, val, test


def audit_records(records):
    exact_groups = defaultdict(list)
    dhashes = defaultdict(list)
    format_counts = Counter()
    size_counts = Counter()
    corrupt = []
    width_height = Counter()

    for record in records:
        image_bytes = record["image_bytes"]
        sha = hashlib.sha256(image_bytes).hexdigest()
        exact_groups[sha].append(record["source_path"])
        record["sha256"] = sha

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                record["image_format"] = image.format or "UNKNOWN"
                record["width"], record["height"] = image.size
                format_counts[record["image_format"]] += 1
                size_counts[f"{record['width']}x{record['height']}"] += 1
                width_height[(record["width"], record["height"])] += 1
                image.verify()
        except Exception as exc:
            corrupt.append({"source_path": record["source_path"], "error": str(exc)})
            record["corrupted"] = True
            record["image_format"] = "CORRUPTED"
            record["width"], record["height"] = None, None
            continue

        record["corrupted"] = False
        digest = dhash(image_bytes)
        record["dhash"] = digest
        if digest:
            dhashes[digest].append((record["source_path"], record["label"]))

    exact_duplicates = [
        {"sha256": sha, "count": len(paths), "paths": paths}
        for sha, paths in exact_groups.items() if len(paths) > 1
    ]

    near_duplicates = []
    digests = [(digest, paths) for digest, paths in dhashes.items() if digest]
    by_label = defaultdict(list)
    for digest, entries in digests:
        for path, label in entries:
            by_label[label].append((digest, path))

    for label_entries in by_label.values():
        for index, (digest, left) in enumerate(label_entries):
            for other_digest, right in label_entries[index + 1:]:
                if left == right:
                    continue
                distance = hamming_distance(digest, other_digest)
                if distance <= 5:
                    near_duplicates.append({
                        "left": left,
                        "right": right,
                        "hamming_distance": distance,
                        "label": next((record["label"] for record in records if record["source_path"] == left), None),
                    })
                    if len(near_duplicates) >= 10000:
                        break
            if len(near_duplicates) >= 10000:
                break

    return {
        "format_counts": dict(format_counts),
        "corrupt": corrupt,
        "exact_duplicates": exact_duplicates,
        "near_duplicate_pairs": near_duplicates[:10000],
        "near_duplicate_pair_count": len(near_duplicates),
        "size_counts": dict(size_counts),
        "top_sizes": dict(Counter(size_counts).most_common(20)),
    }


def mudra_records_from_archive(archive_path):
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            path = Path(member)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = [part for part in path.parts if part not in ("", ".", "..")]
            if len(parts) < 3:
                continue
            class_name = parts[1]
            with archive.open(member) as handle:
                image_bytes = handle.read()
            records.append({
                "dataset": "mudra",
                "source_path": member,
                "label": class_name,
                "performer_group": "unknown",
                "performer_group_confidence": "not_available",
                "image_bytes": image_bytes,
            })
    return records


def navarasa_records_from_directory(root):
    records = []
    for image_path in sorted(root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = image_path.relative_to(root)
        parts = relative.parts
        if len(parts) < 2:
            continue
        folder_label = next(
            (part for part in parts if part in NAVARASA_LABELS),
            "unknown",
        )
        label = NAVARASA_LABELS.get(folder_label, folder_label)
        augmented = "augmented" in str(relative).lower()
        performer = candidate_performer_id(image_path.name)
        records.append({
            "dataset": "navarasa",
            "source_path": str(image_path),
            "label": label,
            "performer_group": performer,
            "performer_group_confidence": "filename_inference" if performer != "unknown" else "not_available",
            "augmented": augmented,
            "image_bytes": image_path.read_bytes(),
        })
    return records


def extract_mudra_features(records, model_path=None):
    model_path = model_path or Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe hand model not found: {model_path}")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hands = vision.HandLandmarker.create_from_options(options)
    rows = []
    features = []
    try:
        for record in records:
            if record.get("corrupted"):
                continue
            image = decode_image(record["image_bytes"])
            if image is None:
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            landmarks = np.zeros((63,), dtype=np.float32)
            detected = False
            handedness = ""
            if result.hand_landmarks:
                detected = True
                hand = result.hand_landmarks[0]
                values = []
                for point in hand:
                    values.extend([point.x, point.y, point.z])
                landmarks = np.asarray(values, dtype=np.float32)
                if result.handedness:
                    handedness = result.handedness[0][0].category_name
            row = dict(record)
            row.pop("image_bytes")
            row.update({
                "mediapipe_detected": detected,
                "handedness": handedness,
                "feature_dimensions": len(landmarks),
            })
            rows.append(row)
            features.append(landmarks)
    finally:
        hands.close()
    return np.asarray(features, dtype=np.float32), pd.DataFrame(rows)


def extract_face_features(records, model_path=None):
    model_path = model_path or Path(__file__).resolve().parent / "models" / "face_landmarker.task"
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe face model not found: {model_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_face = vision.FaceLandmarker.create_from_options(options)
    rows = []
    features = []
    blendshape_features = []
    try:
        for record in records:
            if record.get("corrupted"):
                continue
            image = decode_image(record["image_bytes"])
            if image is None:
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = mp_face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            landmarks = np.zeros((478 * 3,), dtype=np.float32)
            blendshapes = np.zeros((52,), dtype=np.float32)
            detected = False
            if result.face_landmarks:
                detected = True
                face = result.face_landmarks[0]
                values = []
                for point in face:
                    values.extend([point.x, point.y, point.z])
                landmarks = np.asarray(values, dtype=np.float32)
            if result.face_blendshapes:
                blend_values = np.asarray(
                    [category.score for category in result.face_blendshapes[0]],
                    dtype=np.float32,
                )
                blendshapes = blend_values
            blendshape_names = []
            if result.face_blendshapes:
                blendshape_names = [category.category_name for category in result.face_blendshapes[0]]
            row = dict(record)
            row.pop("image_bytes")
            row.update({
                "mediapipe_face_detected": detected,
                "face_landmark_dimensions": len(landmarks),
                "blendshape_dimensions": len(blendshapes),
                "blendshape_status": "extracted" if len(blendshape_names) else "no_face_detected",
                "blendshape_names": "|".join(blendshape_names),
            })
            rows.append(row)
            features.append(landmarks)
            blendshape_features.append(blendshapes)
    finally:
        mp_face.close()
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(blendshape_features, dtype=np.float32),
        pd.DataFrame(rows),
    )


def add_split(frame, split_name):
    frame["split"] = split_name


def write_report(output_dir, dataset_name, records, audit, split_frame=None, feature_frame=None, extra=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(record["label"] for record in records)
    lines = [
        f"# {dataset_name} Dataset Analysis",
        "",
        "## Summary",
        f"- Total image records: {len(records)}",
        f"- Corrupted images: {len(audit['corrupt'])}",
        f"- Exact duplicate groups: {len(audit['exact_duplicates'])}",
        f"- Near-duplicate pairs: {audit['near_duplicate_pair_count']}",
        f"- Image formats: {json.dumps(audit['format_counts'], sort_keys=True)}",
        "",
        "## Class Distribution",
        "",
        "| Label | Count |",
        "|---|---:|",
    ]
    for label, count in sorted(counts.items()):
        lines.append(f"| {label} | {count} |")

    lines.extend(["", "## Corruption", ""])
    if audit["corrupt"]:
        for item in audit["corrupt"][:100]:
            lines.append(f"- `{item['source_path']}`: {item['error']}")
    else:
        lines.append("- No corrupted images detected.")

    lines.extend(["", "## Duplicate Findings", ""])
    if audit["exact_duplicates"]:
        lines.append(f"- Found {len(audit['exact_duplicates'])} exact duplicate SHA-256 groups.")
    else:
        lines.append("- No exact duplicates detected.")
    lines.append("- Near duplicates use a 64-bit difference hash (dHash) threshold of Hamming distance <= 5.")

    if split_frame is not None:
        lines.extend(["", "## Split Distribution", "", "| Split | Records |", "|---|---:|"])
        for split, count in split_frame["split"].value_counts().sort_index().items():
            lines.append(f"| {split} | {count} |")

    if feature_frame is not None:
        lines.extend(["", "## MediaPipe Extraction", ""])
        if "mediapipe_detected" in feature_frame:
            lines.append(f"- Hand detections: {int(feature_frame['mediapipe_detected'].sum())}/{len(feature_frame)}")
        if "mediapipe_face_detected" in feature_frame:
            lines.append(f"- Face detections: {int(feature_frame['mediapipe_face_detected'].sum())}/{len(feature_frame)}")

    if extra:
        lines.extend(["", "## Limitations and Leakage Notes", ""])
        for note in extra:
            lines.append(f"- {note}")

    (output_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mudra-archive", type=Path, default=Path(r"C:\Users\Pooja\Downloads\Bharatanatyam-Mudra-Dataset-master.zip"))
    parser.add_argument("--navarasa-root", type=Path, default=Path(r"C:\Users\Pooja\Downloads\NAVARASA\NAVARASA"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "dataset_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-extraction", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    mudra_records = mudra_records_from_archive(args.mudra_archive)
    navarasa_records = navarasa_records_from_directory(args.navarasa_root)

    mudra_audit = audit_records(mudra_records)
    navarasa_audit = audit_records(navarasa_records)

    valid_mudra = [record for record in mudra_records if not record.get("corrupted")]
    mudra_train, mudra_val, mudra_test = split_exact_duplicate_grouped(valid_mudra, args.seed)
    mudra_split = np.full(len(valid_mudra), "unassigned", dtype=object)
    mudra_split[mudra_train] = "train"
    mudra_split[mudra_val] = "validation"
    mudra_split[mudra_test] = "test"

    nav_valid = [record for record in navarasa_records if not record.get("corrupted")]
    nav_labels = [record["label"] for record in nav_valid]
    nav_groups = [record["performer_group"] for record in nav_valid]
    if len(set(nav_groups)) >= 3 and "unknown" not in nav_groups:
        nav_train, nav_val, nav_test = split_grouped(nav_labels, nav_groups, args.seed)
    else:
        nav_train, nav_val, nav_test = split_stratified(nav_labels, args.seed)
    nav_split = np.full(len(nav_valid), "unassigned", dtype=object)
    nav_split[nav_train] = "train"
    nav_split[nav_val] = "validation"
    nav_split[nav_test] = "test"

    mudra_manifest = pd.DataFrame(valid_mudra).drop(columns=["image_bytes"], errors="ignore")
    mudra_manifest["split"] = mudra_split
    mudra_manifest.to_csv(args.output / "mudra_manifest.csv", index=False)

    navarasa_manifest = pd.DataFrame(nav_valid).drop(columns=["image_bytes"], errors="ignore")
    navarasa_manifest["split"] = nav_split
    navarasa_manifest.to_csv(args.output / "navarasa_manifest.csv", index=False)

    nav_notes = [
        "No original performer names or identities were provided; filename prefixes are candidate grouping keys only.",
        "Augmented images were included with original frames. Splitting used inferred filename prefixes to reduce performer leakage.",
        "Exact duplicate and near-duplicate checks should be reviewed before training.",
    ]
    mudra_notes = [
        "No performer identity or source-video information was observed in the archive, so performer-grouped splitting was not possible.",
        "Mudra filenames and directory names appear to encode class and image index rather than verified performer identity.",
    ]

    mudra_report_dir = args.output / "mudra"
    navarasa_report_dir = args.output / "navarasa"
    write_report(
        mudra_report_dir, "Mudra", valid_mudra, mudra_audit,
        mudra_manifest, extra=mudra_notes
    )
    write_report(
        navarasa_report_dir, "Navarasa", nav_valid, navarasa_audit,
        navarasa_manifest, extra=nav_notes
    )

    if not args.skip_extraction:
        mudra_features, mudra_feature_frame = extract_mudra_features(valid_mudra)
        np.save(args.output / "mudra_hand_landmarks.npy", mudra_features)
        mudra_feature_frame["split"] = mudra_feature_frame["source_path"].map(
            dict(zip(mudra_manifest["source_path"], mudra_manifest["split"]))
        )
        mudra_feature_frame.to_csv(args.output / "mudra_features.csv", index=False)

        face_features, face_blendshapes, face_feature_frame = extract_face_features(nav_valid)
        np.save(args.output / "navarasa_face_landmarks.npy", face_features)
        np.save(args.output / "navarasa_face_blendshapes.npy", face_blendshapes)
        face_feature_frame["split"] = face_feature_frame["source_path"].map(
            dict(zip(navarasa_manifest["source_path"], navarasa_manifest["split"]))
        )
        face_feature_frame.to_csv(args.output / "navarasa_features.csv", index=False)

    summary = {
        "mudra": {
            "record_count": len(mudra_records),
            "class_count": len(set(record["label"] for record in mudra_records)),
            "formats": mudra_audit["format_counts"],
            "corrupted": len(mudra_audit["corrupt"]),
            "exact_duplicate_groups": len(mudra_audit["exact_duplicates"]),
            "near_duplicate_pairs": mudra_audit["near_duplicate_pair_count"],
        },
        "navarasa": {
            "record_count": len(navarasa_records),
            "class_count": len(set(record["label"] for record in navarasa_records)),
            "formats": navarasa_audit["format_counts"],
            "corrupted": len(navarasa_audit["corrupt"]),
            "exact_duplicate_groups": len(navarasa_audit["exact_duplicates"]),
            "near_duplicate_pairs": navarasa_audit["near_duplicate_pair_count"],
            "observed_filename_performer_prefix_count": len(set(record["performer_group"] for record in nav_valid)),
        },
    }
    (args.output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
