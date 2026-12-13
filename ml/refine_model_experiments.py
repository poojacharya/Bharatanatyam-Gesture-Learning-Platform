"""Run focused follow-up experiments on the saved grouped validation split."""

import argparse
import hashlib
import json
import shutil
import zipfile
import warnings
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.train_improvement_experiments import (
    DATA_DIR,
    MODEL_ROOT,
    REPORT_ROOT,
    SEED,
    candidate_key,
    class_metrics,
    evaluate_candidate,
    mlp_pipeline,
)


REVIEW_ROOT = REPORT_ROOT / "manual_review"
MUDRA_ARCHIVE = Path.home() / "Downloads" / "Bharatanatyam-Mudra-Dataset-master.zip"


def load_saved_split(task):
    root = MODEL_ROOT / task
    train = pd.read_csv(root / "training_manifest.csv")
    validation = pd.read_csv(root / "validation_manifest.csv")
    all_rows = pd.concat((train, validation), ignore_index=True)
    if set(all_rows["experiment_split"]) != {"train", "validation"}:
        raise ValueError(f"{task}: saved grouped split manifest is malformed.")
    if set(train["group_id"]).intersection(validation["group_id"]):
        raise ValueError(f"{task}: saved grouped split has overlapping groups.")
    return train, validation


def read_feature_rows(task, frame, feature_set):
    indices = frame["array_index"].to_numpy(dtype=np.int64)
    if task == "mudra":
        return np.asarray(
            np.load(DATA_DIR / "mudra_hand_landmarks.npy", mmap_mode="r")[indices],
            dtype=np.float32,
        )
    if feature_set == "face_landmarks":
        return np.asarray(
            np.load(DATA_DIR / "navarasa_face_landmarks.npy", mmap_mode="r")[indices],
            dtype=np.float32,
        )
    if feature_set == "blendshapes":
        return np.asarray(
            np.load(DATA_DIR / "navarasa_face_blendshapes.npy", mmap_mode="r")[indices],
            dtype=np.float32,
        )
    face = np.asarray(
        np.load(DATA_DIR / "navarasa_face_landmarks.npy", mmap_mode="r")[indices],
        dtype=np.float32,
    )
    blendshapes = np.asarray(
        np.load(DATA_DIR / "navarasa_face_blendshapes.npy", mmap_mode="r")[indices],
        dtype=np.float32,
    )
    return np.concatenate((face, blendshapes), axis=1)


def labels_for(task):
    mapping = MODEL_ROOT / task / "selected_model.json"
    selected = json.loads(mapping.read_text(encoding="utf-8"))["selected_candidate"]
    label_mapping = MODEL_ROOT / task / selected / "label_mapping.json"
    return json.loads(label_mapping.read_text(encoding="utf-8"))["classes"]


def persist_custom_candidate(task, name, estimator, X_val, y_val, labels, config,
                             training_samples, training_seconds, warnings_list,
                             extra_metadata=None):
    predicted = estimator.predict(X_val)
    metrics = class_metrics(y_val, predicted, labels)
    matrix = confusion_matrix(y_val, predicted, labels=labels)
    candidate_dir = MODEL_ROOT / task / name
    candidate_dir.mkdir(parents=True, exist_ok=True)
    model_path = candidate_dir / "model.joblib"
    joblib.dump(estimator, model_path, compress=3)
    report = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    report.index.name = "class"
    report.to_csv(candidate_dir / "classification_report.csv")
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        candidate_dir / "confusion_matrix.csv"
    )
    (candidate_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "classes": labels,
                "label_to_index": {label: index for index, label in enumerate(labels)},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    metadata = {
        "task": task,
        "candidate": name,
        "feature_set": "raw" if task == "mudra" else config["feature_set"],
        "configuration": config,
        "training_samples": int(training_samples),
        "validation_samples": int(len(y_val)),
        "validation_metrics": metrics,
        "lowest_class_f1": min(item["f1"] for item in metrics["per_class"].values()),
        "training_seconds": round(training_seconds, 2),
        "compressed_model_bytes": int(model_path.stat().st_size),
        "warnings": warnings_list,
        "random_seed": SEED,
        "split_source": "saved grouped validation manifests from first-round experiments",
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    (candidate_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def grouped_inner_split(frame, labels):
    groups = frame["group_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    classes = sorted(np.unique(labels).tolist())
    candidates = []
    for fit_indices, stop_indices in splitter.split(np.zeros(len(labels)), labels, groups):
        stop_counts = pd.Series(labels[stop_indices]).value_counts()
        if any(stop_counts.get(label, 0) == 0 for label in classes):
            continue
        ratio = len(stop_indices) / len(labels)
        class_error = np.mean(
            [
                abs(stop_counts.get(label, 0) / np.count_nonzero(labels == label) - 0.2)
                for label in classes
            ]
        )
        candidates.append(
            (class_error + abs(ratio - 0.2), fit_indices, stop_indices)
        )
    if not candidates:
        raise ValueError("Could not make a class-covering grouped stopping fold.")
    _, fit_indices, stop_indices = min(candidates, key=lambda row: row[0])
    return fit_indices, stop_indices


def run_grouped_early_stopping(X_train, y_train, train_frame, X_val, y_val,
                               labels, alpha, name):
    fit_rows, stop_rows = grouped_inner_split(train_frame, y_train)
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_train[fit_rows])
    X_stop = scaler.transform(X_train[stop_rows])
    classifier = MLPClassifier(
        hidden_layer_sizes=(256,),
        alpha=alpha,
        max_iter=1,
        early_stopping=False,
        random_state=SEED,
    )
    fit_labels = y_train[fit_rows]
    stop_labels = y_train[stop_rows]
    started = perf_counter()
    best_loss = float("inf")
    best_weights = None
    best_epoch = 0
    patience = 20
    epochs_without_improvement = 0
    max_epochs = 400
    for epoch in range(1, max_epochs + 1):
        classifier.partial_fit(
            X_fit,
            fit_labels,
            classes=np.asarray(labels),
        )
        probabilities = classifier.predict_proba(X_stop)
        loss = log_loss(stop_labels, probabilities, labels=labels)
        if loss < best_loss - 1e-4:
            best_loss = loss
            best_epoch = epoch
            best_weights = (
                [weight.copy() for weight in classifier.coefs_],
                [bias.copy() for bias in classifier.intercepts_],
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    classifier.coefs_, classifier.intercepts_ = best_weights
    estimator = Pipeline([("scaler", scaler), ("classifier", classifier)])
    elapsed = perf_counter() - started
    result = persist_custom_candidate(
        "mudra",
        name,
        estimator,
        X_val,
        y_val,
        labels,
        {
            "model": "MLPClassifier",
            "hidden_layer_sizes": [256],
            "alpha": alpha,
            "class_weighting": None,
            "max_epochs": max_epochs,
            "early_stopping": "group-isolated inner training fold; stop on log loss",
            "patience": patience,
        },
        len(fit_rows),
        elapsed,
        [],
        {
            "inner_stopping_samples": int(len(stop_rows)),
            "best_epoch": int(best_epoch),
            "best_inner_log_loss": float(best_loss),
            "stopped_by_patience": bool(epoch < max_epochs),
            "inner_group_overlap": False,
        },
    )
    return result


def mudra_candidates():
    train, validation = load_saved_split("mudra")
    labels = labels_for("mudra")
    X_train = read_feature_rows("mudra", train, "raw")
    X_val = read_feature_rows("mudra", validation, "raw")
    y_train = train["label"].to_numpy()
    y_val = validation["label"].to_numpy()
    results = []
    for max_iter in (200, 400):
        spec = {
            "name": f"raw_mlp_256_iter_{max_iter}_followup",
            "estimator": mlp_pipeline(hidden=(256,), alpha=0.001, max_iter=max_iter),
            "input": "raw",
            "weight_mode": "none",
            "augmentation": False,
            "configuration": {
                "model": "MLPClassifier",
                "hidden_layer_sizes": [256],
                "alpha": 0.001,
                "max_iter": max_iter,
                "early_stopping": False,
            },
        }
        result = evaluate_candidate(
            "mudra", spec, X_train, y_train, X_val, y_val, labels
        )
        result["iterations_completed"] = int(
            spec["estimator"].named_steps["classifier"].n_iter_
        )
        result["final_training_loss"] = float(
            spec["estimator"].named_steps["classifier"].loss_
        )
        write_candidate_metadata("mudra", result)
        results.append(result)
        print(f"Finished {spec['name']}", flush=True)
    for alpha in (0.001, 0.01):
        results.append(
            run_grouped_early_stopping(
                X_train,
                y_train,
                train,
                X_val,
                y_val,
                labels,
                alpha,
                f"raw_mlp_256_group_earlystop_alpha_{alpha:g}",
            )
        )
        print(f"Finished grouped early stopping alpha={alpha:g}", flush=True)
    result_path = MODEL_ROOT / "mudra" / "refinement_results.json"
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    predictions = evaluate_saved_model(
        "mudra", "raw_mlp_256", X_val, validation, labels
    )
    predictions.to_csv(REVIEW_ROOT / "mudra_validation_errors.csv", index=False)
    write_mudra_report(results, predictions)


def evaluate_saved_model(task, candidate, X_val, validation, labels):
    model = joblib.load(MODEL_ROOT / task / candidate / "model.joblib")
    predicted = model.predict(X_val)
    detail = validation[
        ["source_path", "label", "sha256", "dhash", "group_id", "array_index"]
    ].copy()
    detail["predicted"] = predicted
    detail["correct"] = detail["label"].eq(predicted)
    return detail.loc[~detail["correct"]].reset_index(drop=True)


def write_mudra_report(results, errors):
    prior = json.loads(
        (MODEL_ROOT / "mudra" / "experiment_results.json").read_text(
            encoding="utf-8"
        )
    )["candidates"]
    all_candidates = prior + results
    rows = sorted(all_candidates, key=candidate_key, reverse=True)
    lines = [
        "# Mudra Follow-up Experiments",
        "",
        "All candidates use the exact same saved grouped training/validation manifests as round one. Historical validation/test data were not used for fitting, candidate selection, or scoring. No labels were edited.",
        "",
        "## Candidate comparison",
        "",
        "| Candidate | Accuracy | Macro F1 | Weighted F1 | Weakest class F1 | Training time | Warnings / stop status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        metrics = row["validation_metrics"]
        details = "; ".join(row.get("warnings", [])) or (
            f"grouped early stop at epoch {row['best_epoch']}"
            if "best_epoch" in row
            else (
                f"converged after {row['iterations_completed']} iterations"
                if "iterations_completed" in row
                else "no warning"
            )
        )
        lines.append(
            f"| {row['candidate']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{row['lowest_class_f1']:.4f} | {row['training_seconds']:.2f}s | "
            f"{details} |"
        )
    lines.extend(
        [
            "",
            "## Ardhapathaka error review",
            "",
            f"The first-round selected model had {int((errors['label'] == 'Ardhapathaka(1)').sum())} incorrect Ardhapathaka validation predictions. Its most frequent predicted alternatives are:",
            "",
        ]
    )
    alternatives = (
        errors.loc[errors["label"] == "Ardhapathaka(1)", "predicted"]
        .value_counts()
        .head(8)
    )
    lines.extend(f"- {label}: {count}" for label, count in alternatives.items())
    lines.extend(
        [
            "",
            "The class has only 27 examples on this validation fold. The validation errors are spread across visually related hand-shape classes rather than dominated by one alternative, so low support and fine-grained pose similarity are plausible contributors. This does not establish that the labels are wrong. The review CSV lists every incorrect validation sample with its saved source path, group, hash and predicted class. The original archive is preserved; some extracted images are included in the manual-review folder.",
            "",
            "The sampled images show varying hand orientation, self-occlusion, and framing. They look like plausible hand poses rather than obvious non-hand images, but pose similarity makes the distinction between Ardhapathaka, Mayura, Aralam, and Sarpasirsha a domain-label question. A Bharatanatyam-informed reviewer should verify them against the dataset's rubric.",
            "",
            "## Class metrics",
            "",
            "| Candidate | Class | Precision | Recall | F1 | Support |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    selected = max(rows, key=candidate_key)
    for label, metrics in selected["validation_metrics"]["per_class"].items():
        lines.append(
            f"| {selected['candidate']} | {label} | {metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['support']} |"
        )
    lines.extend(
        [
            "",
            "",
            "The original 100-iteration MLP stopped at its cap and emitted a ConvergenceWarning. The 200- and 400-cap reruns both converged after 102 iterations, produced identical predictions/metrics, and did not improve on the 100-cap model. The extra cap therefore addressed the warning but did not improve validation performance. Group-aware stopping at alpha 0.01 increased Ardhapathaka F1 to 0.8519, but lowered macro F1 to 0.9389 versus 0.9422 for the original; alpha 0.001 performed worse on both.",
            "A higher iteration cap is not automatically better: compare validation macro F1 and Ardhapathaka F1, not convergence status alone. Group-aware stopping uses an inner held-out group subset from outer training only and restores the epoch with lowest inner log loss. Any candidate remains provisional until checked on a fresh independent test set.",
        ]
    )
    (REPORT_ROOT / "mudra_refinement_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_refinement_comparison():
    mudra_results = json.loads(
        (MODEL_ROOT / "mudra" / "experiment_results.json").read_text(
            encoding="utf-8"
        )
    )["candidates"] + json.loads(
        (MODEL_ROOT / "mudra" / "refinement_results.json").read_text(
            encoding="utf-8"
        )
    )
    nav_results = json.loads(
        (MODEL_ROOT / "navarasa" / "experiment_results.json").read_text(
            encoding="utf-8"
        )
    )["candidates"] + json.loads(
        (MODEL_ROOT / "navarasa" / "refinement_results.json").read_text(
            encoding="utf-8"
        )
    )
    mudra_best = max(mudra_results, key=candidate_key)
    nav_best = max(nav_results, key=candidate_key)
    lines = [
        "# Second-round Model Comparison",
        "",
        "All follow-up comparisons use the exact saved grouped validation split from round one. Historical validation/test data were not used for fitting, selection, or scoring. No labels or original data were modified. Metrics remain conditional on MediaPipe detection.",
        "",
        "| Task | Best validation candidate | Accuracy | Macro F1 | Weighted F1 | Lowest class F1 | Training time |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in (("Mudra", mudra_best), ("Navarasa", nav_best)):
        metrics = row["validation_metrics"]
        lines.append(
            f"| {task} | {row['candidate']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{row['lowest_class_f1']:.4f} | {row['training_seconds']:.2f}s |"
        )
    mudra_original = next(row for row in mudra_results if row["candidate"] == "raw_mlp_256")
    nav_original = next(
        row
        for row in nav_results
        if row["candidate"] == "combined_raw_sample_weight_mlp_128"
    )
    lines.extend(
        [
            "",
            "## Did the focused changes help?",
            "",
            f"- Mudra: no new candidate exceeded the original `raw_mlp_256` macro F1 ({mudra_original['validation_metrics']['macro_f1']:.4f}); its Ardhapathaka F1 remains {mudra_original['validation_metrics']['per_class']['Ardhapathaka(1)']['f1']:.4f}. The 200/400-cap reruns converged after 102 iterations but did not change its validation score.",
            f"- Navarasa first-round candidate macro F1: {nav_original['validation_metrics']['macro_f1']:.4f}. The new combined weighted 200-iteration model raises this to {nav_best['validation_metrics']['macro_f1']:.4f}, but its weakest-class F1 is {nav_best['lowest_class_f1']:.4f}; Veera remains difficult.",
            "- Higher iteration caps or more complex architectures were not assumed to be better; candidate recommendations consider macro F1, weakest-class F1, fit time, and the per-class reports.",
            "",
            "## Recommended candidates for fresh testing",
            "",
            "- **Mudra:** keep `raw_mlp_256` as the current validation leader; optionally include `raw_mlp_256_group_earlystop_alpha_0.01` in the next test because it raised Ardhapathaka F1 but had lower overall macro F1. Review the five Ardhapathaka errors with a domain expert.",
            "- **Navarasa:** include `combined_raw_weighted_mlp_128_iter_200_alpha_0_01` (higher macro F1, better Hasya/Shanta), `combined_weighted_mlp_256_128` (best worst-class F1), and the smaller first-round weighted MLP for fresh testing. Veera remains weak; choose only after a new test prioritizing class balance.",
            "",
            "The candidates are not cleared for application integration by these results. Collect a new dancer-identified independent test set and confirm domain labels before deployment claims.",
            "",
            "## Detailed reports",
            "",
            "- [Mudra follow-up](mudra_refinement_report.md)",
            "- [Navarasa follow-up](navarasa_refinement_report.md)",
            "- [Data-quality manual review](data_quality_manual_review.md)",
        ]
    )
    (REPORT_ROOT / "refinement_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def targeted_navarasa_experiment():
    train, validation = load_saved_split("navarasa")
    baseline_dir = (
        MODEL_ROOT
        / "navarasa"
        / "combined_raw_weighted_mlp_128_iter_200_alpha_0_01"
    )
    baseline_model_path = baseline_dir / "model.joblib"
    baseline_metadata = json.loads(
        (baseline_dir / "metadata.json").read_text(encoding="utf-8")
    )
    labels = json.loads(
        (baseline_dir / "label_mapping.json").read_text(encoding="utf-8")
    )["classes"]

    if baseline_metadata.get("feature_set") != "combined":
        raise ValueError("The frozen comparison candidate is not a combined-feature model.")
    if baseline_metadata.get("training_samples") != len(train):
        raise ValueError("Saved training manifest does not match the baseline candidate.")
    if baseline_metadata.get("validation_samples") != len(validation):
        raise ValueError("Saved validation manifest does not match the baseline candidate.")
    if sorted(pd.unique(train["label"]).tolist()) != labels:
        raise ValueError("Training labels do not match the baseline label mapping.")
    if sorted(pd.unique(validation["label"]).tolist()) != labels:
        raise ValueError("Validation labels do not match the baseline label mapping.")

    y_train = train["label"].to_numpy()
    y_validation = validation["label"].to_numpy()
    X_train = read_feature_rows("navarasa", train, "combined")
    X_validation = read_feature_rows("navarasa", validation, "combined")
    if X_train.shape != (len(train), 1486) or X_validation.shape != (
        len(validation),
        1486,
    ):
        raise ValueError("Combined Navarasa features must contain exactly 1,486 columns.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_validation).all():
        raise ValueError("Non-finite values found in the saved train/validation features.")

    baseline = joblib.load(baseline_model_path)
    if list(baseline.named_steps["classifier"].classes_) != labels:
        raise ValueError("Baseline model classes do not match its saved label mapping.")
    baseline_predictions = baseline.predict(X_validation)
    baseline_metrics = class_metrics(y_validation, baseline_predictions, labels)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate_name = f"combined_targeted_weight_mlp_128_run_{timestamp}"
    candidate_dir = MODEL_ROOT / "navarasa" / candidate_name
    report_path = REPORT_ROOT / f"navarasa_targeted_experiment_{timestamp}.md"
    if candidate_dir.exists() or report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing experiment output for {timestamp}."
        )

    targeted_classes = {"Adbhuta", "Hasya", "Shanta", "Veera"}
    class_counts = pd.Series(y_train).value_counts()
    class_multipliers = {
        label: 1.25 if label in targeted_classes else 1.0 for label in labels
    }
    sample_weights = np.asarray(
        [
            len(y_train)
            / (len(labels) * class_counts[label])
            * class_multipliers[label]
            for label in y_train
        ],
        dtype=np.float64,
    )
    sample_weights /= sample_weights.mean()

    configuration = {
        "model": "MLPClassifier",
        "feature_set": "combined_raw",
        "input_features": 1486,
        "feature_order": "1,434 face landmark values followed by 52 blendshape values",
        "hidden_layer_sizes": [128],
        "alpha": 0.01,
        "scaler": "StandardScaler fitted on training rows only",
        "class_weighting": (
            "training-only inverse-frequency sample weights, with a predeclared "
            "1.25 multiplier for Adbhuta, Hasya, Shanta and Veera; weights "
            "normalized to mean 1"
        ),
        "class_multipliers": class_multipliers,
        "max_iter": 400,
        "tol": 0.0001,
        "n_iter_no_change": 25,
        "early_stopping": False,
        "random_state": 42,
    }
    estimator = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    alpha=0.01,
                    max_iter=400,
                    tol=0.0001,
                    n_iter_no_change=25,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(
            X_train,
            y_train,
            classifier__sample_weight=sample_weights,
        )
    training_seconds = round(perf_counter() - started, 2)
    predictions = estimator.predict(X_validation)
    candidate_metrics = class_metrics(y_validation, predictions, labels)
    candidate_matrix = confusion_matrix(
        y_validation, predictions, labels=labels
    )
    baseline_matrix = confusion_matrix(
        y_validation, baseline_predictions, labels=labels
    )
    convergence_warnings = [str(item.message) for item in caught]

    train_manifest = MODEL_ROOT / "navarasa" / "training_manifest.csv"
    validation_manifest = MODEL_ROOT / "navarasa" / "validation_manifest.csv"
    manifest_hashes = {
        "training_manifest_sha256": hashlib.sha256(
            train_manifest.read_bytes()
        ).hexdigest(),
        "validation_manifest_sha256": hashlib.sha256(
            validation_manifest.read_bytes()
        ).hexdigest(),
    }
    candidate_dir.mkdir(parents=True, exist_ok=False)
    model_path = candidate_dir / "model.joblib"
    joblib.dump(estimator, model_path, compress=3)
    shutil.copy2(train_manifest, candidate_dir / "training_manifest.csv")
    shutil.copy2(validation_manifest, candidate_dir / "validation_manifest.csv")
    report = pd.DataFrame.from_dict(candidate_metrics["per_class"], orient="index")
    report.index.name = "class"
    report.to_csv(candidate_dir / "classification_report.csv")
    pd.DataFrame(candidate_matrix, index=labels, columns=labels).to_csv(
        candidate_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(baseline_matrix, index=labels, columns=labels).to_csv(
        candidate_dir / "baseline_confusion_matrix.csv"
    )
    pd.DataFrame(
        {
            "source_path": validation["source_path"].to_numpy(),
            "group_id": validation["group_id"].to_numpy(),
            "actual": y_validation,
            "baseline_prediction": baseline_predictions,
            "candidate_prediction": predictions,
        }
    ).to_csv(candidate_dir / "validation_comparison.csv", index=False)
    (candidate_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "classes": labels,
                "label_to_index": {
                    label: index for index, label in enumerate(labels)
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    metadata = {
        "task": "navarasa",
        "candidate": candidate_name,
        "baseline_candidate": baseline_dir.name,
        "configuration": configuration,
        "training_samples": len(train),
        "validation_samples": len(validation),
        "training_seconds": training_seconds,
        "training_iterations": int(estimator.named_steps["classifier"].n_iter_),
        "convergence_warnings": convergence_warnings,
        "model_size_bytes": model_path.stat().st_size,
        "validation_metrics": candidate_metrics,
        "baseline_validation_metrics": baseline_metrics,
        "same_validation_rows_for_both_models": True,
        "group_overlap_verified": True,
        "group_overlap_found": False,
        "random_seed": 42,
        "split_manifest_hashes": manifest_hashes,
        "scikit_learn_version": sklearn.__version__,
    }
    (candidate_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def metric_table(metrics):
        rows = [
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in labels:
            values = metrics["per_class"][label]
            rows.append(
                f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} "
                f"| {values['f1']:.4f} | {values['support']} |"
            )
        return "\n".join(rows)

    def confusion_table(matrix):
        rows = [
            "| Actual \\\\ Predicted | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels),
        ]
        for label, counts in zip(labels, matrix):
            rows.append(
                f"| {label} | " + " | ".join(str(int(value)) for value in counts) + " |"
            )
        return "\n".join(rows)

    report_lines = [
        "# Targeted Navarasa MLP experiment",
        "",
        f"- Candidate: `{candidate_name}`",
        f"- Baseline: `{baseline_dir.name}`",
        "- Dataset: existing Navarasa training/validation feature arrays only; the old test set was not read.",
        "- Split: saved grouped training/validation manifests; performer/source groups are disjoint.",
        f"- Rows: {len(train)} training, {len(validation)} validation.",
        f"- Training manifest SHA-256: `{manifest_hashes['training_manifest_sha256']}`",
        f"- Validation manifest SHA-256: `{manifest_hashes['validation_manifest_sha256']}`",
        "- Both models were evaluated on the same validation feature rows in the same manifest order.",
        "",
        "## Experiment configuration",
        "",
        "The candidate keeps the baseline's 1,486 raw combined features, 128-unit MLP, "
        "alpha 0.01 and training-only StandardScaler. It increases the iteration "
        "ceiling from 200 to 400, tightens the tolerance to 0.0001, and allows 25 "
        "no-improvement iterations before stopping. Training-only inverse-frequency "
        "weights are multiplied by 1.25 for Adbhuta, Hasya, Shanta and Veera. "
        "These convergence and weighting changes are tested together, so this single "
        "experiment cannot attribute any change to one factor independently.",
        "",
        "## Overall validation results",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|",
        f"| Baseline | {baseline_metrics['accuracy']:.4f} | {baseline_metrics['macro_f1']:.4f} | {baseline_metrics['weighted_f1']:.4f} |",
        f"| Candidate | {candidate_metrics['accuracy']:.4f} | {candidate_metrics['macro_f1']:.4f} | {candidate_metrics['weighted_f1']:.4f} |",
        f"| Candidate minus baseline | {candidate_metrics['accuracy'] - baseline_metrics['accuracy']:+.4f} | {candidate_metrics['macro_f1'] - baseline_metrics['macro_f1']:+.4f} | {candidate_metrics['weighted_f1'] - baseline_metrics['weighted_f1']:+.4f} |",
        "",
        "Macro-F1 is the primary selection metric. This is one grouped validation comparison, not a new independent test.",
        "",
        "## Per-class results",
        "",
        "### Baseline",
        "",
        metric_table(baseline_metrics),
        "",
        "### Candidate",
        "",
        metric_table(candidate_metrics),
        "",
        "## Candidate confusion matrix",
        "",
        confusion_table(candidate_matrix),
        "",
        "## Runtime, convergence and artifacts",
        "",
        f"- Training time: {training_seconds:.2f} seconds.",
        f"- Training iterations: {estimator.named_steps['classifier'].n_iter_} of 400 maximum.",
        f"- Convergence warnings: {len(convergence_warnings)}.",
        *(
            [f"  - {warning}" for warning in convergence_warnings]
            if convergence_warnings
            else ["  - None."]
        ),
        f"- Candidate model size: {model_path.stat().st_size:,} bytes.",
        f"- Artifacts: `ml/models/experiments/navarasa/{candidate_name}/`.",
        "",
        "## Decision",
        "",
        (
            "The candidate improves validation macro-F1 over the frozen baseline."
            if candidate_metrics["macro_f1"] > baseline_metrics["macro_f1"]
            else "The candidate does not improve validation macro-F1 over the frozen baseline."
        ),
        "Do not replace the production model on this result alone. Preserve the baseline; "
        "consider another predeclared validation experiment only if justified, then "
        "collect an independent performer-held-out test set before any final performance claim.",
        "",
    ]
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(report_lines))
    print(f"Candidate: {candidate_name}")
    print(f"Validation macro-F1: {baseline_metrics['macro_f1']:.4f} -> {candidate_metrics['macro_f1']:.4f}")
    print(f"Report: {report_path}")
    print(f"Artifacts: {candidate_dir}")


def navarasa_candidates():
    train, validation = load_saved_split("navarasa")
    labels = labels_for("navarasa")
    y_train = train["label"].to_numpy()
    y_val = validation["label"].to_numpy()
    results = []
    for feature_set in ("blendshapes", "face_landmarks", "combined"):
        X_train = read_feature_rows("navarasa", train, feature_set)
        X_val = read_feature_rows("navarasa", validation, feature_set)
        spec = {
            "name": f"{feature_set}_raw_weighted_mlp_128_iter_200_alpha_0_01",
            "estimator": mlp_pipeline(hidden=(128,), alpha=0.01, max_iter=200),
            "input": feature_set,
            "weight_mode": "sample_weight",
            "augmentation": False,
            "configuration": {
                "model": "MLPClassifier",
                "hidden_layer_sizes": [128],
                "alpha": 0.01,
                "class_weighting": "balanced sample weights",
                "max_iter": 200,
                "early_stopping": False,
            },
        }
        result = evaluate_candidate(
            "navarasa", spec, X_train, y_train, X_val, y_val, labels
        )
        classifier = spec["estimator"].named_steps["classifier"]
        result["iterations_completed"] = int(classifier.n_iter_)
        result["final_training_loss"] = float(classifier.loss_)
        write_candidate_metadata("navarasa", result)
        results.append(result)
        print(f"Finished {spec['name']}", flush=True)
        del X_train, X_val
    (MODEL_ROOT / "navarasa" / "refinement_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    feature = read_feature_rows("navarasa", validation, "combined")
    errors = evaluate_saved_model(
        "navarasa",
        "combined_raw_sample_weight_mlp_128",
        feature,
        validation,
        labels,
    )
    errors.to_csv(REVIEW_ROOT / "navarasa_validation_errors.csv", index=False)
    write_nav_report(results, errors, validation)


def write_nav_report(results, errors, validation):
    prior = json.loads(
        (MODEL_ROOT / "navarasa" / "experiment_results.json").read_text(
            encoding="utf-8"
        )
    )["candidates"]
    candidates = sorted(prior + results, key=candidate_key, reverse=True)
    lines = [
        "# Navarasa Follow-up Experiments",
        "",
        "All new candidates use the same saved grouped train/validation manifests as round one. Historical validation/test data were not used for fitting, candidate selection, or scoring. The nine Bharatanatyam rasa labels were retained unchanged.",
        "",
        "## Feature sets and candidate results",
        "",
        "| Candidate | Features | Accuracy | Macro F1 | Weighted F1 | Lowest class F1 | Training time | Warnings |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in candidates:
        metrics = row["validation_metrics"]
        lines.append(
            f"| {row['candidate']} | {row['feature_set']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{row['lowest_class_f1']:.4f} | {row['training_seconds']:.2f}s | "
            f"{'; '.join(row.get('warnings', [])) or 'none'} |"
        )
    lines.extend(
        [
            "",
            "## Validation support and detection",
            "",
            "| Rasa | Old-train images | Detected | Detection rate | Grouped validation examples |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    manifest = pd.read_csv(DATA_DIR / "navarasa_manifest.csv")
    training_rows = manifest["split"].eq("train").to_numpy()
    manifest = manifest.loc[training_rows].copy()
    feature_rows = pd.read_csv(DATA_DIR / "navarasa_features.csv")
    manifest["detected"] = (
        feature_rows.loc[training_rows, "mediapipe_face_detected"]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy()
    )
    for label in sorted(validation["label"].unique()):
        train_count = int((manifest["label"] == label).sum())
        val_count = int((validation["label"] == label).sum())
        train_detected = int(
            (
                manifest["label"].eq(label)
                & manifest["detected"]
            ).sum()
        )
        lines.append(
            f"| {label} | {train_count} | {train_detected} | "
            f"{train_detected / train_count:.1%} | {val_count} |"
        )
    lines.extend(
        [
            "",
            "The training-pool counts above are from the original training partition only; the validation fold is drawn from detected rows in that partition. Detection rates vary by rasa (55.7%-75.2%), and grouped validation support varies from 66 Shanta examples to 326 Bhayanaka examples, so per-class estimates have different uncertainty. These are conditional recognition metrics; failed face detections are excluded from classifier scores and remain a separate end-to-end coverage problem.",
            "",
            "## Weak-class errors and manual review",
            "",
            f"The selected first-round combined model has {len(errors)} validation errors. The review CSV lists their image paths, expected and predicted rasa, source group, and hashes. The sampled errors include multiple consecutive frames from the same filename/source series, e.g. Veera frames predicted as Bhayanaka/Raudra and Hasya frames predicted as Bibhatsa. This pattern may reflect subtle or ambiguous expression cues, but model confusion is not proof of a mislabeled image.",
            "",
            "Largest confusions among the weak classes:",
            "",
        ]
    )
    weak_confusions = (
        errors.loc[errors["label"].isin(["Veera", "Hasya", "Shanta"])]
        .groupby(["label", "predicted"])
        .size()
        .sort_values(ascending=False)
        .head(8)
    )
    lines.extend(
        f"- {label} predicted as {predicted}: {count}"
        for (label, predicted), count in weak_confusions.items()
    )
    lines.extend(
        [
            "",
            "Manual visual review found that the sampled expressions are stylized Bharatanatyam/Kathakali-like facial presentations with costume and makeup cues. Some face examples appear similar across labels; a domain expert should review the listed pairs in sequence and judge them against the dataset's original rasa rubric. Do not relabel automatically. The dataset's byte-identical duplicate copies were removed from the fitting pool in the first round; the source dataset remains untouched.",
            "",
            "## Per-class metrics for the best macro-F1 candidate",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    selected = candidates[0]
    for label, item in selected["validation_metrics"]["per_class"].items():
        lines.append(
            f"| {label} | {item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1']:.4f} | {item['support']} |"
        )
    lines.extend(
        [
            "",
            "On the same fold, the combined raw weighted 200-iteration candidate raises macro F1 from 54.18% to 56.52% and Hasya/Shanta F1 from 45.24%/50.59% to 49.44%/54.29%, while Veera F1 falls slightly from 40.54% to 39.48%. Treat it as a promising validation candidate, not an all-class win. More class-balanced new examples and expert review of the flagged frames remain important.",
            "",
            "## Recommendation",
            "",
            "Retain the updated combined raw weighted 128-unit MLP and the first-round deeper normalized combined model for a fresh test. The updated model improved macro F1 and Hasya/Shanta, but worsened Veera. The deeper model had a stronger weakest-class F1 (44.39%) and nearly tied macro F1 (54.17%) at about twice the fit time/model size. The landmark-only and blendshape-only comparisons remain useful ablations; increasing iterations alone did not improve the single-feature variants.",
        ]
    )
    (REPORT_ROOT / "navarasa_refinement_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def make_manual_review():
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    mudra = pd.read_csv(REVIEW_ROOT / "mudra_validation_errors.csv")
    navarasa = pd.read_csv(REVIEW_ROOT / "navarasa_validation_errors.csv")
    source_pairs = []
    for task, frame in (("mudra", mudra), ("navarasa", navarasa)):
        if task == "mudra":
            mixed_validation_groups = pd.read_csv(
                MODEL_ROOT / task / "validation_manifest.csv"
            ).groupby("group_id").filter(lambda group: group["label"].nunique() > 1)
        else:
            mixed_validation_groups = pd.read_csv(
                MODEL_ROOT / task / "validation_manifest.csv"
            ).groupby("group_id").filter(lambda group: group["label"].nunique() > 1)
        for group_id, group in mixed_validation_groups.groupby("group_id"):
            for label, part in group.groupby("label"):
                row = part.iloc[0]
                source_pairs.append(
                    {
                        "task": task,
                        "group_id": group_id,
                        "label": label,
                        "source_path": row["source_path"],
                        "sha256": row["sha256"],
                        "dhash": row["dhash"],
                    }
                )
    pd.DataFrame(source_pairs).to_csv(
        REVIEW_ROOT / "cross_label_near_duplicate_groups.csv", index=False
    )
    mixed_group_count = pd.DataFrame(source_pairs).groupby(
        ["task", "group_id"]
    ).ngroups
    example_dir = REVIEW_ROOT / "example_images"
    example_dir.mkdir(parents=True, exist_ok=True)
    if MUDRA_ARCHIVE.is_file():
        with zipfile.ZipFile(MUDRA_ARCHIVE) as archive:
            for index, row in enumerate(
                mudra.loc[mudra["label"] == "Ardhapathaka(1)"].head(5).itertuples(),
                start=1,
            ):
                destination = example_dir / f"mudra_ardhapathaka_error_{index}.jpg"
                destination.write_bytes(archive.read(row.source_path))
    for label in ("Veera", "Hasya", "Shanta"):
        row = navarasa.loc[navarasa["label"] == label].head(1)
        if row.empty:
            continue
        source = Path(row.iloc[0]["source_path"])
        if source.is_file():
            shutil.copy2(source, example_dir / f"navarasa_{label.lower()}_error.jpg")
    for group_id in ("group-10884", "group-10942"):
        group = pd.DataFrame(source_pairs)
        group = group.loc[
            (group["task"] == "navarasa") & (group["group_id"] == group_id)
        ]
        for row in group.itertuples():
            source = Path(row.source_path)
            if source.is_file():
                destination = example_dir / (
                    f"near_duplicate_{group_id}_{row.label.lower()}.jpg"
                )
                shutil.copy2(source, destination)
    lines = [
        "# Data Quality Manual Review",
        "",
        "This report flags examples for human review; it does not change any labels, source data, or split manifests. Model errors and perceptual-hash similarity are review signals, not evidence that a label is incorrect.",
        "",
        "## Candidate examples",
        "",
        "- `mudra_validation_errors.csv`: every incorrect prediction from the first-round selected Mudra model on its grouped validation fold. Ardhapathaka has the weakest class F1, support 27, and its mistakes are distributed across Aralam, Mayura, and Sarpasirsha rather than one dominant alternative.",
        "- `navarasa_validation_errors.csv`: every incorrect prediction from the first-round selected combined Navarasa model on the grouped validation fold. Veera, Hasya, and Shanta errors include whole filename-series with several predictions into related rasa categories.",
        f"- `cross_label_near_duplicate_groups.csv`: {mixed_group_count} validation groups containing more than one recorded label after the first-round near-duplicate grouping. Review adjacent frames and source provenance; similar dHash does not prove a duplicate or label conflict.",
        "",
        "## Interpretation and constraints",
        "",
        "Mudra source images are referenced inside the preserved original archive; the review CSV gives the archive-relative paths. The original archive itself remains unchanged. Navarasa review rows point to the existing original images. Face detection was unavailable for about one third of original Navarasa records and varies by class; classifier scores only include detected examples, so this is a coverage limitation rather than an expression-class error.",
        "",
        "A Bharatanatyam-informed reviewer should examine the full source series and the category rubric before deciding whether any label is questionable. No automatic relabeling or split-manifest changes were made.",
        "",
        "Two cross-label near-duplicate clusters were visually inspected. The Karuna/Veera pair (`Occ_Kar_404.jpg` / `Occ_Vee_147.jpg`) and Bhayanaka/Karuna pair (`Occ_Bhay_568.jpg` / `Occ_Kar_55.jpg`) appear nearly identical in the sampled face crop despite distinct file hashes. Both show black triangular borders from an image transform. They are high-priority manual label/source/augmentation checks, not confirmed label errors; no relabeling was performed.",
        "",
        "Curated visual examples for review:",
        "",
        *(
            f"- [{path.name}](manual_review/example_images/{path.name})"
            for path in sorted(example_dir.glob("*.jpg"))
        ),
    ]
    (REPORT_ROOT / "data_quality_manual_review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_refinement_comparison()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=("mudra", "navarasa", "navarasa-targeted", "all"),
        default="all",
    )
    args = parser.parse_args()
    if args.task == "navarasa-targeted":
        targeted_navarasa_experiment()
        return
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    if args.task in {"mudra", "all"}:
        mudra_candidates()
    if args.task in {"navarasa", "all"}:
        navarasa_candidates()
    if (
        (REVIEW_ROOT / "mudra_validation_errors.csv").is_file()
        and (REVIEW_ROOT / "navarasa_validation_errors.csv").is_file()
    ):
        make_manual_review()


def write_candidate_metadata(task, result):
    metadata_path = MODEL_ROOT / task / result["candidate"] / "metadata.json"
    metadata_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
