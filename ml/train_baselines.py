"""Validate prepared landmark features and train compact scikit-learn baselines."""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset_output"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"
SEED = 42

DATASETS = {
    "mudra": {
        "manifest": "mudra_manifest.csv",
        "feature_metadata": "mudra_features.csv",
        "arrays": {"hand_landmarks": "mudra_hand_landmarks.npy"},
        "detection_column": "mediapipe_detected",
        "expected_dimensions": {"hand_landmarks": 63},
        "report_name": "mudra_baseline_report.md",
    },
    "navarasa": {
        "manifest": "navarasa_manifest.csv",
        "feature_metadata": "navarasa_features.csv",
        "arrays": {
            "face_landmarks": "navarasa_face_landmarks.npy",
            "blendshapes": "navarasa_face_blendshapes.npy",
        },
        "detection_column": "mediapipe_face_detected",
        "expected_dimensions": {"face_landmarks": 1434, "blendshapes": 52},
        "report_name": "navarasa_baseline_report.md",
    },
}


def read_bool_column(series):
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.strip().str.lower()
    invalid = ~values.isin({"true", "false"})
    if invalid.any():
        raise ValueError(f"Unexpected boolean values: {values[invalid].unique().tolist()}")
    return values.eq("true").to_numpy()


def load_dataset(dataset_name):
    spec = DATASETS[dataset_name]
    manifest = pd.read_csv(DATA_DIR / spec["manifest"])
    metadata = pd.read_csv(DATA_DIR / spec["feature_metadata"])

    required = ["source_path", "label", "split", "sha256"]
    for column in required:
        if column not in manifest or column not in metadata:
            raise ValueError(f"{dataset_name}: required metadata column missing: {column}")
        if not manifest[column].astype(str).equals(metadata[column].astype(str)):
            mismatch = np.flatnonzero(
                manifest[column].astype(str).to_numpy()
                != metadata[column].astype(str).to_numpy()
            )
            sample = int(mismatch[0]) if len(mismatch) else None
            raise ValueError(
                f"{dataset_name}: manifest/feature metadata mismatch in {column}; "
                f"first row {sample}"
            )
    if spec["detection_column"] not in metadata:
        raise ValueError(
            f"{dataset_name}: required detection metadata column missing: "
            f"{spec['detection_column']}"
        )
    if len(manifest) != len(metadata):
        raise ValueError(f"{dataset_name}: manifest and metadata row counts differ.")

    arrays = {}
    for feature_name, filename in spec["arrays"].items():
        array = np.load(DATA_DIR / filename, mmap_mode="r")
        expected_width = spec["expected_dimensions"][feature_name]
        if array.ndim != 2 or array.shape != (len(manifest), expected_width):
            raise ValueError(
                f"{dataset_name}/{feature_name}: expected "
                f"({len(manifest)}, {expected_width}), got {array.shape}"
            )
        if array.dtype != np.float32:
            raise ValueError(f"{dataset_name}/{feature_name}: expected float32, got {array.dtype}")
        arrays[feature_name] = np.asarray(array)

    detected = read_bool_column(metadata[spec["detection_column"]])
    return manifest, metadata, arrays, detected


def validate_dataset(dataset_name, manifest, metadata, arrays, detected):
    spec = DATASETS[dataset_name]
    failed = ~detected
    result = {
        "records": int(len(manifest)),
        "classes": int(manifest["label"].nunique()),
        "label_dtype": str(manifest["label"].dtype),
        "split_dtype": str(manifest["split"].dtype),
        "path_label_split_alignment": "passed",
        "duplicate_groups_crossing_splits": int(
            (manifest.groupby("sha256")["split"].nunique() > 1).sum()
        ),
        "failed_detection_count": int(failed.sum()),
        "failed_detection_rate": float(failed.mean()),
        "array_checks": {},
        "class_distribution": {},
        "failed_paths": manifest.loc[failed, ["source_path", "label", "split"]].copy(),
    }

    if set(manifest["split"]) != {"train", "validation", "test"}:
        raise ValueError(f"{dataset_name}: expected train, validation, and test splits.")

    for feature_name, array in arrays.items():
        finite_mask = np.isfinite(array)
        if not finite_mask.all():
            raise ValueError(
                f"{dataset_name}/{feature_name}: found "
                f"{int((~finite_mask).sum())} NaN/infinite values."
            )
        row_is_zero = np.all(array == 0, axis=1)
        false_zero_count = int(np.count_nonzero(row_is_zero & detected))
        false_nonzero_count = int(np.count_nonzero(~row_is_zero & failed))
        result["array_checks"][feature_name] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "finite": bool(finite_mask.all()),
            "nan_count": int(np.isnan(array).sum()),
            "infinity_count": int(np.isinf(array).sum()),
            "zero_rows": int(row_is_zero.sum()),
            "failed_rows_not_zero": false_nonzero_count,
            "detected_rows_all_zero": false_zero_count,
            "detected_min": float(array[detected].min()) if detected.any() else None,
            "detected_max": float(array[detected].max()) if detected.any() else None,
            "detected_std": float(array[detected].std()) if detected.any() else None,
        }
        if false_zero_count or false_nonzero_count:
            raise ValueError(
                f"{dataset_name}/{feature_name}: zero sentinel and detection metadata disagree "
                f"(detected all-zero={false_zero_count}, failed non-zero={false_nonzero_count})."
            )

    for split in ("train", "validation", "test"):
        split_mask = manifest["split"].eq(split).to_numpy()
        detected_split = split_mask & detected
        labels_in_split = manifest.loc[split_mask, "label"].value_counts()
        labels_detected = manifest.loc[detected_split, "label"].value_counts()
        classes = sorted(manifest["label"].unique().tolist())
        result["class_distribution"][split] = {
            label: {
                "all": int(labels_in_split.get(label, 0)),
                "detected": int(labels_detected.get(label, 0)),
            }
            for label in classes
        }

    result["detected_class_coverage"] = {
        split: int(
            manifest.loc[
                manifest["split"].eq(split).to_numpy() & detected, "label"
            ].nunique()
        )
        for split in ("train", "validation", "test")
    }
    return result


def make_candidates():
    return [
        (
            "random_forest_depth_unlimited",
            Pipeline([("classifier", RandomForestClassifier(
                n_estimators=150,
                max_depth=None,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ))]),
            {"model": "RandomForestClassifier", "n_estimators": 150,
             "max_depth": None, "class_weight": "balanced_subsample"},
        ),
        (
            "random_forest_depth_24",
            Pipeline([("classifier", RandomForestClassifier(
                n_estimators=150,
                max_depth=24,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ))]),
            {"model": "RandomForestClassifier", "n_estimators": 150,
             "max_depth": 24, "class_weight": "balanced_subsample"},
        ),
        (
            "linear_svm_c_0.1",
            Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LinearSVC(C=0.1, class_weight="balanced",
                                         random_state=SEED, max_iter=5000)),
            ]),
            {"model": "LinearSVC", "C": 0.1, "class_weight": "balanced",
             "scaler": "StandardScaler"},
        ),
        (
            "linear_svm_c_1.0",
            Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LinearSVC(C=1.0, class_weight="balanced",
                                         random_state=SEED, max_iter=5000)),
            ]),
            {"model": "LinearSVC", "C": 1.0, "class_weight": "balanced",
             "scaler": "StandardScaler"},
        ),
        (
            "mlp_hidden_64",
            Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", MLPClassifier(
                    hidden_layer_sizes=(64,), alpha=0.001, max_iter=150,
                    early_stopping=True, random_state=SEED,
                )),
            ]),
            {"model": "MLPClassifier", "hidden_layer_sizes": [64], "alpha": 0.001,
             "max_iter": 150, "early_stopping": True, "scaler": "StandardScaler"},
        ),
        (
            "mlp_hidden_128",
            Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", MLPClassifier(
                    hidden_layer_sizes=(128,), alpha=0.001, max_iter=150,
                    early_stopping=True, random_state=SEED,
                )),
            ]),
            {"model": "MLPClassifier", "hidden_layer_sizes": [128], "alpha": 0.001,
             "max_iter": 150, "early_stopping": True, "scaler": "StandardScaler"},
        ),
    ]


def score_predictions(y_true, y_pred, classes):
    report = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "precision_weighted": float(precision_score(
            y_true, y_pred, labels=classes, average="weighted", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "recall_weighted": float(recall_score(
            y_true, y_pred, labels=classes, average="weighted", zero_division=0
        )),
        "f1_macro": float(f1_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            y_true, y_pred, labels=classes, average="weighted", zero_division=0
        )),
        "classification_report": report,
    }


def confusion_plot(matrix, classes, output_path, title):
    figure_width = max(8, min(18, len(classes) * 0.34))
    fig, ax = plt.subplots(figsize=(figure_width, figure_width * 0.82))
    image = ax.imshow(matrix, interpolation="nearest", cmap="YlOrRd")
    ax.set(
        title=title,
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def top_confusions(matrix, classes, limit=8):
    pairs = []
    for actual_index, predicted_index in zip(*np.where(~np.eye(len(classes), dtype=bool))):
        count = int(matrix[actual_index, predicted_index])
        if count:
            pairs.append((count, classes[actual_index], classes[predicted_index]))
    return [
        {"actual": actual, "predicted": predicted, "count": count}
        for count, actual, predicted in sorted(pairs, reverse=True)[:limit]
    ]


def train_feature_set(dataset_name, feature_name, x, manifest, detected, classes):
    output_folder = MODEL_DIR / dataset_name / feature_name
    evaluation_folder = REPORT_DIR / "evaluations" / dataset_name / feature_name
    output_folder.mkdir(parents=True, exist_ok=True)
    evaluation_folder.mkdir(parents=True, exist_ok=True)

    split = manifest["split"].to_numpy()
    train_mask = (split == "train") & detected
    validation_mask = (split == "validation") & detected
    test_mask = (split == "test") & detected
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError(f"{dataset_name}/{feature_name}: empty detected split.")

    x_train, y_train = x[train_mask], manifest.loc[train_mask, "label"].to_numpy()
    x_val, y_val = x[validation_mask], manifest.loc[validation_mask, "label"].to_numpy()
    x_test, y_test = x[test_mask], manifest.loc[test_mask, "label"].to_numpy()

    validation_results = []
    fitted_candidates = {}
    for candidate_name, estimator, configuration in make_candidates():
        candidate_start = perf_counter()
        caught_warnings = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(x_train, y_train)
            y_val_pred = estimator.predict(x_val)
        caught_warnings = [
            f"{type(item.message).__name__}: {item.message}" for item in caught
        ]
        scores = score_predictions(y_val, y_val_pred, classes)
        validation_results.append({
            "candidate": candidate_name,
            "configuration": configuration,
            "validation_accuracy": scores["accuracy"],
            "validation_precision_macro": scores["precision_macro"],
            "validation_recall_macro": scores["recall_macro"],
            "validation_f1_macro": scores["f1_macro"],
            "validation_f1_weighted": scores["f1_weighted"],
            "fit_and_validation_seconds": round(perf_counter() - candidate_start, 2),
            "warnings": caught_warnings,
        })
        fitted_candidates[candidate_name] = estimator

    # Validation macro-F1 selects the model; the test set is not consulted here.
    selected = max(
        validation_results,
        key=lambda item: (
            item["validation_f1_macro"],
            item["validation_f1_weighted"],
            item["validation_accuracy"],
        ),
    )
    selected_model = fitted_candidates[selected["candidate"]]

    # This is the only test prediction/evaluation for this selected feature set.
    y_test_pred = selected_model.predict(x_test)
    test_scores = score_predictions(y_test, y_test_pred, classes)
    matrix = confusion_matrix(y_test, y_test_pred, labels=classes)
    class_report = pd.DataFrame(
        test_scores["classification_report"]
    ).transpose()
    class_report.to_csv(evaluation_folder / "classification_report.csv", index=True)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        evaluation_folder / "confusion_matrix.csv", index=True
    )
    confusion_plot(
        matrix, classes,
        evaluation_folder / "confusion_matrix.png",
        f"{dataset_name.title()} / {feature_name} test confusion matrix",
    )

    test_manifest = manifest.loc[test_mask, ["source_path", "label"]].copy()
    test_manifest["predicted_label"] = y_test_pred
    test_manifest.to_csv(evaluation_folder / "test_predictions.csv", index=False)

    label_mapping = {
        "classes": classes,
        "label_to_index": {label: index for index, label in enumerate(classes)},
    }
    (output_folder / "class_labels.json").write_text(
        json.dumps(label_mapping, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    model_metadata = {
        "dataset": dataset_name,
        "feature_set": feature_name,
        "feature_dimensions": int(x.shape[1]),
        "selected_candidate": selected,
        "class_labels": classes,
        "seed": SEED,
        "detection_policy": (
            "All samples remain in manifests and failed-detection CSVs. Failed "
            "detections are excluded from supervised fitting and metrics; no "
            "imputation or zero-sentinel feature use."
        ),
        "scaling_policy": (
            "StandardScaler is fitted only on training rows inside SVM/MLP "
            "pipelines; Random Forest uses raw MediaPipe features."
        ),
        "train_detected_count": int(train_mask.sum()),
        "validation_detected_count": int(validation_mask.sum()),
        "test_detected_count": int(test_mask.sum()),
        "test_total_count": int((split == "test").sum()),
        "test_detection_coverage": float(test_mask.sum() / (split == "test").sum()),
        "test_metrics": {
            key: value for key, value in test_scores.items()
            if key != "classification_report"
        },
        "classification_report": test_scores["classification_report"],
        "top_confusions": top_confusions(matrix, classes),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "test_evaluation_count": 1,
    }
    (output_folder / "model_config.json").write_text(
        json.dumps(model_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump(selected_model, output_folder / "selected_model.joblib")
    (evaluation_folder / "evaluation_metrics.json").write_text(
        json.dumps(model_metadata["test_metrics"], indent=2), encoding="utf-8"
    )

    return {
        "feature_set": feature_name,
        "feature_dimensions": int(x.shape[1]),
        "train_detected_count": int(train_mask.sum()),
        "validation_detected_count": int(validation_mask.sum()),
        "test_detected_count": int(test_mask.sum()),
        "test_total_count": int((split == "test").sum()),
        "validation_candidates": validation_results,
        "selected": selected,
        "test_metrics": model_metadata["test_metrics"],
        "classification_report": test_scores["classification_report"],
        "top_confusions": model_metadata["top_confusions"],
        "model_path": str(output_folder / "selected_model.joblib"),
        "evaluation_path": str(evaluation_folder),
    }


def report_feature_validation(validation, output_path):
    lines = [
        "# Feature Validation Report",
        "",
        "Validation reads existing manifests and saved arrays; dataset preparation was not rerun.",
        "No samples are removed from manifests, arrays, or failure lists.",
        "",
        "## Validation decisions",
        "",
        "- Row order was checked across each manifest, feature metadata CSV, and feature array.",
        "- Failed detection is valid only when metadata marks it false and the corresponding feature row is all-zero.",
        "- Failed detections remain recorded, but are excluded from supervised fitting and scoring; no imputation is performed.",
        "- MediaPipe coordinates are already image-relative; no global feature normalization is applied.",
        "- StandardScaler is used only within SVM/MLP pipelines and is fitted on their training rows.",
        "",
    ]
    for dataset_name, result in validation.items():
        lines += [
            f"## {dataset_name.title()}",
            "",
            f"- Records: {result['records']}; classes: {result['classes']}.",
            f"- Label dtype: `{result['label_dtype']}`; split dtype: `{result['split_dtype']}`.",
            f"- Manifest/metadata row alignment: {result['path_label_split_alignment']}.",
            f"- Exact duplicate groups crossing splits: {result['duplicate_groups_crossing_splits']}.",
            f"- Failed MediaPipe detections: {result['failed_detection_count']} "
            f"({result['failed_detection_rate']:.2%}).",
            f"- Detected class coverage (train/validation/test): "
            f"{result['detected_class_coverage']['train']}/"
            f"{result['detected_class_coverage']['validation']}/"
            f"{result['detected_class_coverage']['test']}.",
            "",
            "| Feature | Shape | dtype | NaN | Infinity | Failed rows not zero | Detected rows all zero | Detected min | Detected max |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for feature_name, check in result["array_checks"].items():
            lines.append(
                f"| {feature_name} | {check['shape']} | {check['dtype']} | "
                f"{check['nan_count']} | {check['infinity_count']} | "
                f"{check['failed_rows_not_zero']} | {check['detected_rows_all_zero']} | "
                f"{check['detected_min']:.6g} | {check['detected_max']:.6g} |"
            )
        lines += [
            "",
            "### Class counts by split (all / detected)",
            "",
            "| Label | Train | Validation | Test |",
            "|---|---:|---:|---:|",
        ]
        for label in sorted(result["class_distribution"]["train"]):
            values = [
                result["class_distribution"][split][label]
                for split in ("train", "validation", "test")
            ]
            lines.append(
                f"| {label} | {values[0]['all']} / {values[0]['detected']} | "
                f"{values[1]['all']} / {values[1]['detected']} | "
                f"{values[2]['all']} / {values[2]['detected']} |"
            )
        lines += ["", "### Failed detections", ""]
        if len(result["failed_paths"]):
            failure_path = REPORT_DIR / "failed_detections" / f"{dataset_name}_failed_detections.csv"
            failure_path.parent.mkdir(parents=True, exist_ok=True)
            result["failed_paths"].to_csv(failure_path, index=False)
            lines.append(
                f"- All {len(result['failed_paths'])} failed samples are listed in "
                f"`failed_detections/{dataset_name}_failed_detections.csv`."
            )
        else:
            lines.append("- No failed detections.")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def report_training(dataset_name, result, output_path):
    lines = [
        f"# {dataset_name.title()} Baseline Classification Report",
        "",
        "## Method",
        "",
        "- Used only the existing prepared arrays and split manifests; no preparation or landmark extraction was rerun.",
        "- Candidate estimators were fitted on detected training rows only.",
        "- Failed detection rows were retained in data artifacts and excluded from supervised fitting and scoring; no imputation.",
        "- Validation macro-F1 selected the candidate (weighted-F1 and accuracy break ties). Test data was not used for model selection.",
        "- The selected validation-fitted candidate was evaluated on the test split once for each feature representation.",
        "- StandardScaler is inside SVM and MLP pipelines; Random Forest uses unscaled features.",
        f"- Random seed: {SEED}; scikit-learn: {sklearn.__version__}.",
        "",
    ]
    for feature_result in result["feature_results"]:
        lines += [
            f"## {feature_result['feature_set'].replace('_', ' ').title()}",
            "",
            f"- Dimensions: {feature_result['feature_dimensions']}.",
            f"- Detected train/validation/test rows: "
            f"{feature_result['train_detected_count']}/"
            f"{feature_result['validation_detected_count']}/"
            f"{feature_result['test_detected_count']} of "
            f"{feature_result['test_total_count']} test rows.",
            "",
            "### Validation model comparison",
            "",
            "| Candidate | Macro F1 | Weighted F1 | Accuracy | Fit + validation seconds |",
            "|---|---:|---:|---:|---:|",
        ]
        for candidate in sorted(
            feature_result["validation_candidates"],
            key=lambda item: item["validation_f1_macro"],
            reverse=True,
        ):
            lines.append(
                f"| {candidate['candidate']} | {candidate['validation_f1_macro']:.4f} | "
                f"{candidate['validation_f1_weighted']:.4f} | "
                f"{candidate['validation_accuracy']:.4f} | "
                f"{candidate['fit_and_validation_seconds']:.2f} |"
            )
        chosen = feature_result["selected"]
        lines += [
            "",
            f"Selected using validation only: **{chosen['candidate']}** "
            f"(macro-F1 {chosen['validation_f1_macro']:.4f}).",
            "",
            "### One-time test evaluation",
            "",
            "| Metric | Score |",
            "|---|---:|",
        ]
        for metric, value in feature_result["test_metrics"].items():
            lines.append(f"| {metric.replace('_', ' ').title()} | {value:.4f} |")

        per_class = feature_result["classification_report"]
        supports = [
            int(per_class[label]["support"])
            for label in per_class if isinstance(per_class[label], dict)
            and label not in {"macro avg", "weighted avg"}
        ]
        if supports:
            ratio = max(supports) / max(min(supports), 1)
            lines += [
                "",
                f"- Detected test-class support max/min ratio: {ratio:.2f}:1 "
                f"({min(supports)}–{max(supports)}).",
                "- Confusion matrix and per-class report are saved under "
                f"`evaluations/{dataset_name}/{feature_result['feature_set']}/`.",
                "- Most frequent confusions:",
            ]
            for confusion in feature_result["top_confusions"][:5]:
                lines.append(
                    f"  - True **{confusion['actual']}** → predicted "
                    f"**{confusion['predicted']}** {confusion['count']} times."
                )
        lines += ["", "## Saved artifacts", ""]
        lines.append(f"- Model: `{feature_result['model_path']}`")
        lines.append(f"- Evaluation outputs: `{feature_result['evaluation_path']}`")
        lines.append("")

    lines += [
        "## Limitations and next steps",
        "",
        "- Metrics are conditional on MediaPipe detection, not end-to-end camera recognition.",
        "- Exact-duplicate grouping does not prove performer-independent evaluation.",
        "- Navarasa performer groups are filename-derived candidates, not verified performer identities.",
        "- Review near-duplicate frames and original/augmented lineage before interpreting generalization.",
        "- Landmark coordinates may encode framing, camera distance, and acquisition-specific signals.",
        "- Before product claims, establish verified performer/video provenance and evaluate on genuinely unseen performers.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate existing arrays and reports without training.")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    loaded = {}
    validation_results = {}
    for dataset_name in DATASETS:
        manifest, metadata, arrays, detected = load_dataset(dataset_name)
        validation_results[dataset_name] = validate_dataset(
            dataset_name, manifest, metadata, arrays, detected
        )
        loaded[dataset_name] = (manifest, metadata, arrays, detected)

    report_feature_validation(
        validation_results, REPORT_DIR / "feature_validation_report.md"
    )
    (REPORT_DIR / "feature_validation_summary.json").write_text(
        json.dumps({
            dataset: {
                key: value for key, value in result.items()
                if key != "failed_paths"
            }
            for dataset, result in validation_results.items()
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.validate_only:
        print("Feature validation complete; training was not run.")
        return

    summary = {"seed": SEED, "sklearn_version": sklearn.__version__, "datasets": {}}
    for dataset_name, (manifest, _metadata, arrays, detected) in loaded.items():
        classes = sorted(manifest["label"].unique().tolist())
        feature_sets = dict(arrays)
        if dataset_name == "navarasa":
            feature_sets["combined"] = np.concatenate(
                [arrays["face_landmarks"], arrays["blendshapes"]], axis=1
            ).astype(np.float32, copy=False)

        feature_results = []
        for feature_name, feature_array in feature_sets.items():
            feature_results.append(train_feature_set(
                dataset_name, feature_name, feature_array, manifest, detected, classes
            ))
        dataset_result = {"feature_results": feature_results}
        summary["datasets"][dataset_name] = dataset_result
        report_training(
            dataset_name, dataset_result,
            REPORT_DIR / DATASETS[dataset_name]["report_name"],
        )

    (REPORT_DIR / "baseline_training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        dataset: [
            {
                "feature_set": item["feature_set"],
                "selected": item["selected"]["candidate"],
                "test_metrics": item["test_metrics"],
            }
            for item in result["feature_results"]
        ]
        for dataset, result in summary["datasets"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
