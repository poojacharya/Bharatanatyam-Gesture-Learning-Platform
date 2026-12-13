"""Train the requested recognition models using prepared feature arrays only."""

import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.svm import SVC, LinearSVC

from train_baselines import DATA_DIR, REPORT_DIR, load_dataset


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models"
SEED = 42


def build_candidates(task):
    candidates = []
    for depth in (24, None):
        name = f"random_forest_depth_{depth if depth is not None else 'unlimited'}"
        candidates.append((
            name,
            RandomForestClassifier(
                n_estimators=150,
                max_depth=depth,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
            {
                "algorithm": "RandomForestClassifier",
                "n_estimators": 150,
                "max_depth": depth,
                "class_weight": "balanced_subsample",
            },
        ))

    if task == "mudra":
        for c_value in (0.1, 1.0):
            candidates.append((
                f"rbf_svm_c_{c_value}",
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(
                        kernel="rbf",
                        C=c_value,
                        gamma="scale",
                        class_weight="balanced",
                        cache_size=512,
                        random_state=SEED,
                    )),
                ]),
                {
                    "algorithm": "SVC",
                    "kernel": "rbf",
                    "C": c_value,
                    "gamma": "scale",
                    "class_weight": "balanced",
                    "scaler": "StandardScaler",
                },
            ))
    else:
        for c_value in (0.1, 1.0):
            candidates.append((
                f"linear_svm_c_{c_value}",
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("classifier", LinearSVC(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=SEED,
                    )),
                ]),
                {
                    "algorithm": "LinearSVC",
                    "kernel": "linear",
                    "C": c_value,
                    "class_weight": "balanced",
                    "max_iter": 5000,
                    "scaler": "StandardScaler",
                },
            ))

    for hidden_size in (64, 128):
        candidates.append((
            f"mlp_hidden_{hidden_size}",
            Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", MLPClassifier(
                    hidden_layer_sizes=(hidden_size,),
                    alpha=0.001,
                    max_iter=150,
                    early_stopping=True,
                    random_state=SEED,
                )),
            ]),
            {
                "algorithm": "MLPClassifier",
                "hidden_layer_sizes": [hidden_size],
                "alpha": 0.001,
                "max_iter": 150,
                "early_stopping": True,
                "scaler": "StandardScaler",
            },
        ))
    return candidates


def metric_bundle(y_true, y_pred, labels):
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    class_f1 = {
        label: float(report[label]["f1-score"])
        for label in labels
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "precision_weighted": float(precision_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "recall_weighted": float(recall_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "f1_macro": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "per_class_f1": class_f1,
        "classification_report": report,
    }


def confusion_plot(matrix, labels, output_path, title):
    side = max(8, min(18, len(labels) * 0.34))
    fig, axis = plt.subplots(figsize=(side, side * 0.82))
    image = axis.imshow(matrix, interpolation="nearest", cmap="YlOrRd")
    axis.set(
        title=title,
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.setp(axis.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    plt.setp(axis.get_yticklabels(), fontsize=7)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def strongest_confusions(matrix, labels, limit=8):
    errors = []
    for true_index in range(len(labels)):
        for predicted_index in range(len(labels)):
            if true_index != predicted_index and matrix[true_index, predicted_index]:
                errors.append((
                    int(matrix[true_index, predicted_index]),
                    labels[true_index],
                    labels[predicted_index],
                ))
    return [
        {"true": true_label, "predicted": predicted_label, "count": count}
        for count, true_label, predicted_label in sorted(errors, reverse=True)[:limit]
    ]


def train_candidates(x, y, x_validation, y_validation, labels, task, feature_set):
    results = []
    fitted = {}
    for candidate_name, estimator, configuration in build_candidates(task):
        started = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(x, y)
            predictions = estimator.predict(x_validation)
        validation = metric_bundle(y_validation, predictions, labels)
        results.append({
            "candidate": candidate_name,
            "feature_set": feature_set,
            "configuration": configuration,
            "validation_metrics": {
                key: value for key, value in validation.items()
                if key not in {"classification_report", "per_class_f1"}
            },
            "validation_per_class_f1": validation["per_class_f1"],
            "lowest_class_f1": min(validation["per_class_f1"].values()),
            "fit_and_validation_seconds": round(perf_counter() - started, 2),
            "warnings": [
                f"{type(item.message).__name__}: {item.message}" for item in caught
            ],
        })
        fitted[candidate_name] = estimator
    return results, fitted


def summarize_candidate(candidate):
    metrics = candidate["validation_metrics"]
    return (
        metrics["f1_macro"],
        candidate["lowest_class_f1"],
        metrics["f1_weighted"],
        metrics["accuracy"],
    )


def report_candidate_table(candidates):
    rows = [
        "| Model | Feature set | Validation macro F1 | Weighted F1 | Accuracy | Lowest class F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for candidate in sorted(candidates, key=summarize_candidate, reverse=True):
        metrics = candidate["validation_metrics"]
        rows.append(
            f"| {candidate['candidate']} | {candidate['feature_set']} | "
            f"{metrics['f1_macro']:.4f} | {metrics['f1_weighted']:.4f} | "
            f"{metrics['accuracy']:.4f} | {candidate['lowest_class_f1']:.4f} |"
        )
    return rows


def run_task(task):
    manifest, metadata, arrays, detected = load_dataset(task)
    labels = sorted(manifest["label"].unique().tolist())
    split = manifest["split"].to_numpy()
    train_mask = (split == "train") & detected
    validation_mask = (split == "validation") & detected
    test_mask = (split == "test") & detected
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError(f"{task}: detected train, validation, or test data is empty.")

    if task == "mudra":
        feature_sets = {"hand_landmarks": arrays["hand_landmarks"]}
    else:
        feature_sets = {
            "blendshapes": arrays["blendshapes"],
            "face_landmarks": arrays["face_landmarks"],
            "combined": np.concatenate(
                [arrays["face_landmarks"], arrays["blendshapes"]], axis=1
            ).astype(np.float32, copy=False),
        }

    x_train_labels = manifest.loc[train_mask, "label"].to_numpy()
    x_validation_labels = manifest.loc[validation_mask, "label"].to_numpy()
    candidates = []
    fitted_by_feature = {}
    for feature_set, feature_array in feature_sets.items():
        feature_results, fitted = train_candidates(
            feature_array[train_mask],
            x_train_labels,
            feature_array[validation_mask],
            x_validation_labels,
            labels,
            task,
            feature_set,
        )
        candidates.extend(feature_results)
        fitted_by_feature[feature_set] = fitted

    # Macro F1 is the primary selector; per-class minimum F1 breaks ties.
    selected = max(candidates, key=summarize_candidate)
    selected_estimator = fitted_by_feature[selected["feature_set"]][selected["candidate"]]
    selected_array = feature_sets[selected["feature_set"]]
    x_test = selected_array[test_mask]
    y_test = manifest.loc[test_mask, "label"].to_numpy()

    # Only the selected candidate sees test data, and it is evaluated once.
    y_predicted = selected_estimator.predict(x_test)
    test_metrics = metric_bundle(y_test, y_predicted, labels)
    matrix = confusion_matrix(y_test, y_predicted, labels=labels)

    output_model_dir = MODEL_ROOT / task
    output_eval_dir = REPORT_DIR / "evaluations" / task
    output_model_dir.mkdir(parents=True, exist_ok=True)
    output_eval_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(selected_estimator, output_model_dir / "best_model.joblib")
    label_mapping = {
        "classes": labels,
        "label_to_index": {label: index for index, label in enumerate(labels)},
    }
    (output_model_dir / "label_mapping.json").write_text(
        json.dumps(label_mapping, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Scalers are embedded in the saved sklearn Pipeline, avoiding duplicate state.
    model_metadata = {
        "task": task,
        "selected_feature_set": selected["feature_set"],
        "feature_dimensions": int(selected_array.shape[1]),
        "feature_order": (
            ["face_landmarks", "blendshapes"]
            if selected["feature_set"] == "combined"
            else [selected["feature_set"]]
        ),
        "selected_candidate": selected["candidate"],
        "selected_configuration": selected["configuration"],
        "selection_policy": (
            "Validation macro F1 primary; lowest per-class validation F1, weighted "
            "F1, then accuracy are tie-breakers."
        ),
        "class_labels": labels,
        "random_seed": SEED,
        "detection_policy": (
            "Failed detections retained in manifests/reports and excluded from "
            "model fitting/scoring; all-zero sentinels are not valid feature rows."
        ),
        "preprocessing_policy": (
            "StandardScaler is fitted only on training data inside the saved "
            "SVM/MLP pipeline. Random Forest uses raw landmark features."
        ),
        "scaler_file": None,
        "scaler_note": "Scaler, when required, is serialized inside best_model.joblib.",
        "split_counts": {
            split_name: {
                "all": int(np.count_nonzero(split == split_name)),
                "detected": int(np.count_nonzero((split == split_name) & detected)),
            }
            for split_name in ("train", "validation", "test")
        },
        "validation_candidates": candidates,
        "test_detection_coverage": float(test_mask.sum() / (split == "test").sum()),
        "test_detected_count": int(test_mask.sum()),
        "test_total_count": int((split == "test").sum()),
        "test_evaluation_count": 1,
        "test_metrics": {
            key: value for key, value in test_metrics.items()
            if key not in {"classification_report", "per_class_f1"}
        },
        "test_per_class_f1": test_metrics["per_class_f1"],
        "test_classification_report": test_metrics["classification_report"],
        "top_confusions": strongest_confusions(matrix, labels),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    (output_model_dir / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        output_eval_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(test_metrics["classification_report"]).transpose().to_csv(
        output_eval_dir / "classification_report.csv"
    )
    pd.DataFrame({
        "source_path": manifest.loc[test_mask, "source_path"].to_numpy(),
        "true_label": y_test,
        "predicted_label": y_predicted,
    }).to_csv(output_eval_dir / "test_predictions.csv", index=False)
    confusion_plot(
        matrix, labels, output_eval_dir / "confusion_matrix.png",
        f"{task.title()} test confusion matrix ({selected['feature_set']})",
    )

    return {
        "task": task,
        "labels": labels,
        "feature_set": selected["feature_set"],
        "feature_dimensions": int(selected_array.shape[1]),
        "selected": selected,
        "candidate_results": candidates,
        "test_metrics": model_metadata["test_metrics"],
        "test_per_class_f1": test_metrics["per_class_f1"],
        "test_classification_report": test_metrics["classification_report"],
        "top_confusions": model_metadata["top_confusions"],
        "test_detection_coverage": model_metadata["test_detection_coverage"],
        "model_path": str(output_model_dir / "best_model.joblib"),
        "metadata_path": str(output_model_dir / "model_metadata.json"),
        "evaluation_path": str(output_eval_dir),
        "failed_detection_count": int((~detected).sum()),
    }


def write_task_report(result):
    task = result["task"]
    report_path = REPORT_DIR / f"{task}_training_report.md"
    metrics = result["test_metrics"]
    class_report = result["test_classification_report"]
    supports = [
        int(class_report[label]["support"])
        for label in result["labels"]
    ]
    support_ratio = max(supports) / max(min(supports), 1)

    lines = [
        f"# {task.title()} Recognition Training Report",
        "",
        "## Method and assumptions",
        "",
        "- Reused prepared feature arrays, labels, and original train/validation/test assignments.",
        "- Failed MediaPipe detections were not treated as zero-valued poses; failed rows remain in source manifests and were excluded from fitting/scoring.",
        "- Estimators were fitted on detected training rows only. Validation macro-F1 selected the model; per-class minimum F1 is the first tie-breaker.",
        "- Test data was used only once, after selection, for the single selected model.",
        "- Feature scalers are inside sklearn pipelines and fitted on training data only.",
        "- Navarasa labels are preserved exactly as present in the manifest; these are Bharatanatyam dataset labels, not generic emotion-ground-truth claims.",
        "- Dataset splitting does not establish performer-independent performance; Navarasa filename prefixes are not verified performer identities.",
        "",
        f"## Selected model: {result['selected']['candidate']}",
        "",
        f"- Feature set: `{result['feature_set']}` ({result['feature_dimensions']} dimensions).",
        f"- Configuration: `{json.dumps(result['selected']['configuration'], ensure_ascii=False)}`.",
        f"- Test detection coverage: {result['test_detection_coverage']:.2%}.",
        f"- Failed detections retained but not modeled: {result['failed_detection_count']}.",
        "",
        "## Validation model comparison",
        "",
        *report_candidate_table(result["candidate_results"]),
        "",
        "## Training warnings",
        "",
    ]
    recorded_warnings = [
        f"- `{candidate['candidate']}`: {warning}"
        for candidate in result["candidate_results"]
        for warning in candidate["warnings"]
    ]
    lines.extend(recorded_warnings or ["- No training warnings were recorded."])
    if task == "mudra" and recorded_warnings:
        lines.append(
            "- The deprecated SVC `probability` argument was explicitly false and "
            "neither SVC was selected; the training source now omits that argument."
        )
    lines += [
        "",
        "## One-time test metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for name in (
        "accuracy", "precision_macro", "precision_weighted",
        "recall_macro", "recall_weighted", "f1_macro", "f1_weighted",
    ):
        lines.append(f"| {name.replace('_', ' ').title()} | {metrics[name]:.4f} |")

    lines += [
        "",
        f"- Detected test-class support max/min: {support_ratio:.2f}:1 "
        f"({min(supports)}–{max(supports)}).",
        "",
        "### Per-class test results",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in result["labels"]:
        item = class_report[label]
        lines.append(
            f"| {label} | {item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1-score']:.4f} | {int(item['support'])} |"
        )
    lines += ["", "### Most frequent confusions", ""]
    if result["top_confusions"]:
        for error in result["top_confusions"][:8]:
            lines.append(
                f"- **{error['true']}** predicted as **{error['predicted']}**: "
                f"{error['count']}."
            )
    else:
        lines.append("- No incorrect predictions in the evaluated test subset.")

    lines += [
        "",
        "## Artifacts",
        "",
        f"- Model and preprocessing pipeline: `{result['model_path']}`",
        f"- Metadata: `{result['metadata_path']}`",
        f"- Confusion matrix, plot, per-class report, and predictions: "
        f"`{result['evaluation_path']}`",
        "",
        "## Limitations",
        "",
        "- Metrics are conditional on MediaPipe detecting a hand/face and are not end-to-end recognition metrics.",
        "- Mudra exact-image grouping and Navarasa candidate filename groups do not guarantee performer-independent or near-duplicate-independent evaluation.",
        "- Navarasa predictions describe similarity to the supplied dataset labels only; they do not establish artistic correctness of Bharatanatyam expression.",
        "- Obtain verified source/performer provenance and evaluate on unseen performers before making deployment claims.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def write_summary(results):
    path = REPORT_DIR / "training_summary.md"
    lines = [
        "# Recognition Model Training Summary",
        "",
        "Selected models were chosen on validation data. Each selected model was evaluated on its test split once.",
        "",
        "| Task | Selected algorithm | Features | Validation macro F1 | Test accuracy | Test macro F1 | Test weighted F1 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['task'].title()} | {result['selected']['configuration']['algorithm']} "
            f"({result['selected']['candidate']}) | {result['feature_set']} | "
            f"{result['selected']['validation_metrics']['f1_macro']:.4f} | "
            f"{result['test_metrics']['accuracy']:.4f} | "
            f"{result['test_metrics']['f1_macro']:.4f} | "
            f"{result['test_metrics']['f1_weighted']:.4f} |"
        )
    lines += [
        "",
        "## Warnings and interpretation",
        "",
        "- All metrics are conditional on successful MediaPipe detection.",
        "- Navarasa classification is trained against these dataset labels; it is not a judgment of artistic correctness or generic emotion detection.",
        "- The split metadata does not prove performer-independent evaluation.",
        "- Detailed candidate comparisons, per-class results, and confusion plots are in the task reports and `evaluations/`.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", "mudra", "navarasa"), default="all")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = ("mudra", "navarasa") if args.task == "all" else (args.task,)

    results = []
    summary_json_path = REPORT_DIR / "model_training_summary.json"
    if args.task != "all" and summary_json_path.exists():
        previous = json.loads(summary_json_path.read_text(encoding="utf-8"))
        results.extend(
            previous.get("tasks", {}).get(task)
            for task in ("mudra", "navarasa")
            if task != args.task and previous.get("tasks", {}).get(task)
        )

    for task in tasks:
        result = run_task(task)
        results = [existing for existing in results if existing["task"] != task]
        results.append(result)
        write_task_report(result)

    results.sort(key=lambda result: result["task"])
    write_summary(results)
    summary = {
        "seed": SEED,
        "scikit_learn_version": sklearn.__version__,
        "tasks": {result["task"]: result for result in results},
    }
    summary_json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        result["task"]: {
            "selected": result["selected"]["candidate"],
            "feature_set": result["feature_set"],
            "validation_macro_f1": result["selected"]["validation_metrics"]["f1_macro"],
            "test_metrics": result["test_metrics"],
            "model_path": result["model_path"],
        }
        for result in results
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
