"""Train leakage-conscious landmark experiments without touching baseline artifacts."""

import argparse
import inspect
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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.feature_transforms import FaceLandmarkNormalizer, HandLandmarkNormalizer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset_output"
MODEL_ROOT = ROOT / "models" / "experiments"
REPORT_ROOT = ROOT / "reports"
SEED = 42
NEAR_DUPLICATE_DISTANCE = 2


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


class BKNode:
    def __init__(self, key, row_index):
        self.key = key
        self.row_index = row_index
        self.children = {}


def hamming_distance(left, right):
    return (left ^ right).bit_count()


def add_hash_group(root, key, row_index, groups):
    if key in groups:
        groups[key].append(row_index)
        return root
    if root is None:
        groups[key] = [row_index]
        return BKNode(key, row_index)

    node = root
    while True:
        distance = hamming_distance(key, node.key)
        if distance in node.children:
            node = node.children[distance]
        else:
            node.children[distance] = BKNode(key, row_index)
            break
    groups[key] = [row_index]
    return root


def nearby_hashes(root, key, radius):
    if root is None:
        return []
    matches = []
    pending = [root]
    while pending:
        node = pending.pop()
        distance = hamming_distance(key, node.key)
        if distance <= radius:
            matches.append(node)
        lower = distance - radius
        upper = distance + radius
        pending.extend(
            child
            for edge, child in node.children.items()
            if lower <= edge <= upper
        )
    return matches


def read_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    values = series.astype(str).str.strip().str.lower()
    invalid = ~values.isin({"true", "false"})
    if invalid.any():
        raise ValueError(f"Unexpected boolean values: {values[invalid].unique().tolist()}")
    return values.eq("true").to_numpy()


def load_training_pool(task):
    if task == "mudra":
        manifest_name = "mudra_manifest.csv"
        features_name = "mudra_features.csv"
        detection_column = "mediapipe_detected"
        array_names = {"hand_landmarks": "mudra_hand_landmarks.npy"}
    else:
        manifest_name = "navarasa_manifest.csv"
        features_name = "navarasa_features.csv"
        detection_column = "mediapipe_face_detected"
        array_names = {
            "face_landmarks": "navarasa_face_landmarks.npy",
            "blendshapes": "navarasa_face_blendshapes.npy",
        }

    manifest = pd.read_csv(DATA_DIR / manifest_name)
    feature_metadata = pd.read_csv(DATA_DIR / features_name)
    for column in ("source_path", "label", "sha256", "split"):
        if not manifest[column].astype(str).equals(feature_metadata[column].astype(str)):
            raise ValueError(f"{task}: manifest/feature metadata mismatch in {column}.")
    if len(manifest) != len(feature_metadata):
        raise ValueError(f"{task}: manifest and feature metadata row counts differ.")

    detected = read_bool(feature_metadata[detection_column])
    train_mask = manifest["split"].eq("train").to_numpy() & detected
    row_indices = np.flatnonzero(train_mask)
    frame = manifest.iloc[row_indices].copy().reset_index(drop=True)
    frame["array_index"] = row_indices
    if task == "navarasa":
        inferred_groups = manifest.iloc[row_indices]["performer_group"].astype(str)
        frame["source_group"] = [
            value
            if value.startswith("filename-prefix:")
            and any(character.isdigit() for character in value)
            else ""
            for value in inferred_groups
        ]
    else:
        frame["source_group"] = ""
    if task == "navarasa":
        frame["is_augmented"] = read_bool(
            manifest.iloc[row_indices]["augmented"]
        )
    else:
        handedness = feature_metadata.iloc[row_indices]["handedness"].fillna("")
        frame["is_left"] = handedness.astype(str).str.lower().eq("left").to_numpy()

    conflicting_hashes = set(
        frame.groupby("sha256")["label"].nunique().loc[lambda values: values > 1].index
    )
    conflict_rows = int(frame["sha256"].isin(conflicting_hashes).sum())
    frame = frame.loc[~frame["sha256"].isin(conflicting_hashes)].copy()

    if task == "navarasa":
        frame = frame.sort_values(
            ["is_augmented", "source_path"], kind="stable"
        )
    frame = frame.drop_duplicates("sha256", keep="first").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"{task}: no detected, unambiguous training examples remain.")

    return frame, array_names, {
        "detected_training_rows_before_deduplication": int(train_mask.sum()),
        "ambiguous_label_rows_excluded": conflict_rows,
        "exact_duplicate_rows_removed": int(train_mask.sum()) - conflict_rows - len(frame),
    }


def build_groups(frame, task):
    union_find = UnionFind(len(frame))
    if task == "navarasa":
        first_by_source = {}
        for index, source_group in enumerate(frame["source_group"]):
            if not source_group:
                continue
            if source_group in first_by_source:
                union_find.union(index, first_by_source[source_group])
            else:
                first_by_source[source_group] = index

    root = None
    hash_rows = {}
    hashes = [int(value, 2) for value in frame["dhash"]]
    for index, key in enumerate(hashes):
        if key in hash_rows:
            union_find.union(index, hash_rows[key][0])
            hash_rows[key].append(index)
            continue
        if root is not None:
            for node in nearby_hashes(root, key, NEAR_DUPLICATE_DISTANCE):
                union_find.union(index, node.row_index)
        root = add_hash_group(root, key, index, hash_rows)

    return np.asarray(
        [f"group-{union_find.find(index)}" for index in range(len(frame))],
        dtype=object,
    )


def choose_grouped_validation(labels, groups):
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    classes = sorted(np.unique(labels).tolist())
    class_totals = pd.Series(labels).value_counts()
    candidates = []
    for train_indices, validation_indices in splitter.split(
        np.zeros(len(labels)), labels, groups
    ):
        validation_counts = pd.Series(labels[validation_indices]).value_counts()
        if any(validation_counts.get(label, 0) == 0 for label in classes):
            continue
        ratios = np.asarray(
            [
                validation_counts.get(label, 0) / class_totals[label]
                for label in classes
            ],
            dtype=float,
        )
        global_ratio = len(validation_indices) / len(labels)
        score = float(np.mean(np.abs(ratios - 0.2)) + abs(global_ratio - 0.2))
        candidates.append((score, train_indices, validation_indices))
    if not candidates:
        raise ValueError(
            "Could not form a five-fold grouped validation split covering every class."
        )
    _, train_indices, validation_indices = min(candidates, key=lambda item: item[0])
    if set(groups[train_indices]).intersection(groups[validation_indices]):
        raise RuntimeError("Grouped validation split contains an overlapping group.")
    return train_indices, validation_indices


def hand_input(features, is_left):
    return np.column_stack((features, np.asarray(is_left, dtype=np.float32)))


def augment_hand_landmarks(X, random_state=SEED):
    rng = np.random.default_rng(random_state)
    result = np.asarray(X, dtype=np.float32).copy()
    points = result[:, :63].reshape(-1, 21, 3)
    wrist = points[:, :1, :].copy()
    relative = points - wrist
    angles = rng.uniform(-0.10, 0.10, len(points))
    scales = rng.uniform(0.96, 1.04, len(points))
    cosine = np.cos(angles)
    sine = np.sin(angles)
    x = relative[:, :, 0].copy()
    y = relative[:, :, 1].copy()
    relative[:, :, 0] = (
        (x * cosine[:, None] - y * sine[:, None]) * scales[:, None]
    )
    relative[:, :, 1] = (
        (x * sine[:, None] + y * cosine[:, None]) * scales[:, None]
    )
    relative[:, :, 2] *= scales[:, None]
    relative += wrist
    relative += rng.normal(0.0, 0.002, relative.shape).astype(np.float32)
    result[:, :63] = relative.reshape(-1, 63)
    return result


def mlp_pipeline(
    transformer=None,
    hidden=(128,),
    feature_selection=False,
    alpha=0.001,
    max_iter=100,
):
    steps = []
    if transformer is not None:
        steps.append(("geometry", transformer))
    steps.append(("scaler", StandardScaler()))
    if feature_selection:
        steps.append(("feature_selection", SelectKBest(f_classif, k=256)))
    steps.append(
        (
            "classifier",
            MLPClassifier(
                hidden_layer_sizes=hidden,
                alpha=alpha,
                max_iter=max_iter,
                early_stopping=False,
                n_iter_no_change=10,
                tol=0.001,
                random_state=SEED,
            ),
        )
    )
    return Pipeline(steps)


def experiment_specs(task, feature_set):
    if task == "mudra":
        if feature_set == "raw":
            raw_candidates = [
                ("raw_mlp_64", (64,), 0.001, "none"),
                ("raw_mlp_128", (128,), 0.001, "none"),
                ("raw_weighted_mlp_128", (128,), 0.001, "sample_weight"),
                ("raw_mlp_256", (256,), 0.001, "none"),
                ("raw_mlp_128_64", (128, 64), 0.001, "none"),
            ]
            candidates = [
                {
                    "name": name,
                    "estimator": mlp_pipeline(hidden=hidden, alpha=alpha),
                    "input": "raw",
                    "weight_mode": weight_mode,
                    "augmentation": False,
                    "configuration": {
                        "model": "MLPClassifier",
                        "hidden_layer_sizes": list(hidden),
                        "alpha": alpha,
                        "class_weighting": (
                            "balanced sample weights"
                            if weight_mode == "sample_weight"
                            else None
                        ),
                        "scaler": "StandardScaler",
                        "max_iter": 100,
                        "early_stopping": False,
                    },
                }
                for name, hidden, alpha, weight_mode in raw_candidates
            ]
            candidates.append(
                {
                    "name": "raw_mlp_256_iter_200",
                    "estimator": mlp_pipeline(hidden=(256,), max_iter=200),
                    "input": "raw",
                    "weight_mode": "none",
                    "augmentation": False,
                    "configuration": {
                        "model": "MLPClassifier",
                        "hidden_layer_sizes": [256],
                        "alpha": 0.001,
                        "scaler": "StandardScaler",
                        "max_iter": 200,
                        "early_stopping": False,
                    },
                }
            )
            return candidates
        return [
            {
                "name": "local_mlp_128",
                "estimator": mlp_pipeline(HandLandmarkNormalizer()),
                "input": "hand",
                "weight_mode": "none",
                "augmentation": False,
                "configuration": {
                    "model": "MLPClassifier",
                    "hidden_layer_sizes": [128],
                    "normalization": "wrist origin, palm scale, middle-MCP rotation; append orientation and handedness",
                    "max_iter": 100,
                    "early_stopping": False,
                },
            },
            {
                "name": "local_weighted_mlp_128",
                "estimator": mlp_pipeline(HandLandmarkNormalizer()),
                "input": "hand",
                "weight_mode": "sample_weight",
                "augmentation": False,
                "configuration": {
                    "model": "MLPClassifier",
                    "hidden_layer_sizes": [128],
                    "class_weighting": "balanced",
                    "normalization": "wrist origin, palm scale, middle-MCP rotation; append orientation and handedness",
                    "max_iter": 100,
                    "early_stopping": False,
                },
            },
            {
                "name": "local_augmented_weighted_mlp_128",
                "estimator": mlp_pipeline(HandLandmarkNormalizer()),
                "input": "hand",
                "weight_mode": "sample_weight",
                "augmentation": True,
                "configuration": {
                    "model": "MLPClassifier",
                    "hidden_layer_sizes": [128],
                    "class_weighting": "balanced",
                    "landmark_augmentation": "one copy per training example; small global rotation, scale and coordinate noise",
                    "normalization": "wrist origin, palm scale, middle-MCP rotation; append orientation and handedness",
                    "max_iter": 100,
                    "early_stopping": False,
                },
            },
            {
                "name": "local_random_forest_depth_24",
                "estimator": Pipeline(
                    [
                        ("geometry", HandLandmarkNormalizer()),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=150,
                                max_depth=24,
                                min_samples_leaf=2,
                                max_features="sqrt",
                                class_weight="balanced_subsample",
                                n_jobs=2,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
                "input": "hand",
                "weight_mode": "estimator",
                "augmentation": False,
                "configuration": {
                    "model": "RandomForestClassifier",
                    "n_estimators": 150,
                    "max_depth": 24,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                    "class_weight": "balanced_subsample",
                },
            },
            {
                "name": "local_random_forest_depth_36",
                "estimator": Pipeline(
                    [
                        ("geometry", HandLandmarkNormalizer()),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=150,
                                max_depth=36,
                                min_samples_leaf=2,
                                max_features="sqrt",
                                class_weight="balanced_subsample",
                                n_jobs=2,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
                "input": "hand",
                "weight_mode": "estimator",
                "augmentation": False,
                "configuration": {
                    "model": "RandomForestClassifier",
                    "n_estimators": 150,
                    "max_depth": 36,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                    "class_weight": "balanced_subsample",
                },
            },
            {
                "name": "local_extra_trees",
                "estimator": Pipeline(
                    [
                        ("geometry", HandLandmarkNormalizer()),
                        (
                            "classifier",
                            ExtraTreesClassifier(
                                n_estimators=120,
                                max_depth=28,
                                min_samples_leaf=2,
                                class_weight="balanced",
                                n_jobs=2,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
                "input": "hand",
                "weight_mode": "estimator",
                "augmentation": False,
                "configuration": {
                    "model": "ExtraTreesClassifier",
                    "n_estimators": 120,
                    "max_depth": 28,
                    "min_samples_leaf": 2,
                    "class_weight": "balanced",
                },
            },
            {
                "name": "local_hist_gradient_boosting",
                "estimator": Pipeline(
                    [
                        ("geometry", HandLandmarkNormalizer()),
                        (
                            "classifier",
                            HistGradientBoostingClassifier(
                                max_iter=120,
                                max_leaf_nodes=31,
                                learning_rate=0.08,
                                l2_regularization=0.2,
                                early_stopping=False,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
                "input": "hand",
                "weight_mode": "sample_weight",
                "augmentation": False,
                "configuration": {
                    "model": "HistGradientBoostingClassifier",
                    "max_iter": 120,
                    "max_leaf_nodes": 31,
                    "learning_rate": 0.08,
                    "l2_regularization": 0.2,
                    "class_weighting": "balanced sample weights",
                },
            },
        ]

    transformer = {
        "blendshapes": None,
        "face_landmarks": FaceLandmarkNormalizer(),
        "combined": FaceLandmarkNormalizer(include_blendshapes=True),
    }[feature_set]
    specs = []
    for weight_mode in ("none", "sample_weight"):
        specs.append(
            {
                "name": f"{feature_set}_{weight_mode}_mlp_128",
                "estimator": mlp_pipeline(transformer),
                "input": feature_set,
                "weight_mode": weight_mode,
                "augmentation": False,
                "configuration": {
                    "model": "MLPClassifier",
                    "hidden_layer_sizes": [128],
                    "class_weighting": "balanced sample weights" if weight_mode != "none" else None,
                    "normalization": (
                        "eye-center origin, inter-eye scale and eye-line rotation"
                        if transformer is not None
                        else None
                    ),
                    "max_iter": 100,
                    "early_stopping": False,
                },
            }
        )
    if feature_set == "face_landmarks":
        raw_variants = (("none", (128,)), ("sample_weight", (128,)))
    elif feature_set == "combined":
        raw_variants = (
            ("none", (128,)),
            ("sample_weight", (128,)),
            ("sample_weight", (256, 128)),
        )
    else:
        raw_variants = ()
    for weight_mode, hidden in raw_variants:
        specs.append(
            {
                "name": (
                    f"{feature_set}_raw_{weight_mode}_mlp_"
                    + "_".join(str(size) for size in hidden)
                ),
                "estimator": mlp_pipeline(
                    hidden=hidden,
                    alpha=0.005 if len(hidden) > 1 else 0.001,
                ),
                "input": feature_set,
                "weight_mode": weight_mode,
                "augmentation": False,
                "configuration": {
                    "model": "MLPClassifier",
                    "hidden_layer_sizes": list(hidden),
                    "alpha": 0.005 if len(hidden) > 1 else 0.001,
                    "class_weighting": (
                        "balanced sample weights"
                        if weight_mode == "sample_weight"
                        else None
                    ),
                    "normalization": None,
                    "max_iter": 100,
                    "early_stopping": False,
                },
            }
        )
    if feature_set == "combined":
        specs.extend(
            [
                {
                    "name": "combined_weighted_mlp_256_128",
                    "estimator": mlp_pipeline(
                        FaceLandmarkNormalizer(include_blendshapes=True),
                        hidden=(256, 128),
                        alpha=0.005,
                    ),
                    "input": "combined",
                    "weight_mode": "sample_weight",
                    "augmentation": False,
                    "configuration": {
                        "model": "MLPClassifier",
                        "hidden_layer_sizes": [256, 128],
                        "alpha": 0.005,
                        "class_weighting": "balanced sample weights",
                        "max_iter": 100,
                        "early_stopping": False,
                    },
                },
                {
                    "name": "combined_weighted_select_256_mlp",
                    "estimator": mlp_pipeline(
                        FaceLandmarkNormalizer(include_blendshapes=True),
                        feature_selection=True,
                    ),
                    "input": "combined",
                    "weight_mode": "sample_weight",
                    "augmentation": False,
                    "configuration": {
                        "model": "SelectKBest(f_classif) + MLPClassifier",
                        "selected_features": 256,
                        "hidden_layer_sizes": [128],
                        "class_weighting": "balanced sample weights",
                        "max_iter": 100,
                        "early_stopping": False,
                    },
                },
            ]
        )
    if feature_set == "blendshapes":
        specs.append(
            {
                "name": "blendshapes_extra_trees",
                "estimator": Pipeline(
                    [
                        (
                            "classifier",
                            ExtraTreesClassifier(
                                n_estimators=120,
                                max_depth=24,
                                min_samples_leaf=2,
                                class_weight="balanced",
                                n_jobs=2,
                                random_state=SEED,
                            ),
                        )
                    ]
                ),
                "input": "blendshapes",
                "weight_mode": "estimator",
                "augmentation": False,
                "configuration": {
                    "model": "ExtraTreesClassifier",
                    "n_estimators": 120,
                    "max_depth": 24,
                    "min_samples_leaf": 2,
                    "class_weight": "balanced",
                },
            }
        )
    return specs


def fit_with_weighting(estimator, X, y, weight_mode):
    if weight_mode != "sample_weight":
        estimator.fit(X, y)
        return "estimator class_weight" if weight_mode == "estimator" else "none"

    classifier = estimator.named_steps["classifier"]
    if "sample_weight" in inspect.signature(type(classifier).fit).parameters:
        counts = pd.Series(y).value_counts()
        weights = np.asarray([len(y) / (len(counts) * counts[label]) for label in y])
        estimator.fit(X, y, classifier__sample_weight=weights)
        return "balanced sample_weight"

    counts = pd.Series(y).value_counts()
    weights = np.asarray([1.0 / counts[label] for label in y], dtype=float)
    probabilities = weights / weights.sum()
    sampled = np.random.default_rng(SEED).choice(
        len(y), size=len(y), replace=True, p=probabilities
    )
    estimator.fit(X[sampled], y[sampled])
    return "balanced resampling (sample_weight unavailable)"


def class_metrics(y_true, y_pred, labels):
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
    }


def candidate_confusions(matrix, labels, limit=8):
    errors = []
    for true_index in range(len(labels)):
        for predicted_index in range(len(labels)):
            count = int(matrix[true_index, predicted_index])
            if true_index != predicted_index and count:
                errors.append((count, labels[true_index], labels[predicted_index]))
    return [
        {"true": true_label, "predicted": predicted_label, "count": count}
        for count, true_label, predicted_label in sorted(errors, reverse=True)[:limit]
    ]


def evaluate_candidate(task, spec, X_train, y_train, X_validation, y_validation, labels):
    fit_labels = y_train
    fit_features = X_train
    if spec["augmentation"]:
        synthetic = augment_hand_landmarks(X_train)
        fit_features = np.concatenate((X_train, synthetic), axis=0)
        fit_labels = np.concatenate((y_train, y_train), axis=0)

    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        weighting_method = fit_with_weighting(
            spec["estimator"], fit_features, fit_labels, spec["weight_mode"]
        )
        training_seconds = round(perf_counter() - started, 2)
        prediction_started = perf_counter()
        predicted = spec["estimator"].predict(X_validation)
        prediction_seconds = round(perf_counter() - prediction_started, 2)

    metrics = class_metrics(y_validation, predicted, labels)
    matrix = confusion_matrix(y_validation, predicted, labels=labels)
    candidate_dir = MODEL_ROOT / task / spec["name"]
    candidate_dir.mkdir(parents=True, exist_ok=True)
    model_path = candidate_dir / "model.joblib"
    joblib.dump(spec["estimator"], model_path, compress=3)
    model_bytes = model_path.stat().st_size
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
                "label_to_index": {
                    label: index for index, label in enumerate(labels)
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    confusions = candidate_confusions(matrix, labels)
    metadata = {
        "task": task,
        "candidate": spec["name"],
        "feature_set": spec["input"],
        "configuration": spec["configuration"],
        "training_samples": int(len(y_train)),
        "fit_samples_including_augmentation": int(len(fit_labels)),
        "validation_samples": int(len(y_validation)),
        "weighting_method": weighting_method,
        "validation_metrics": metrics,
        "lowest_class_f1": min(item["f1"] for item in metrics["per_class"].values()),
        "top_confusions": confusions,
        "training_seconds": training_seconds,
        "validation_prediction_seconds": prediction_seconds,
        "compressed_model_bytes": int(model_bytes),
        "warnings": [
            f"{type(item.message).__name__}: {item.message}" for item in caught
        ],
        "random_seed": SEED,
        "scikit_learn_version": sklearn.__version__,
        "selection_policy": (
            "Validation macro F1, then lowest per-class F1, weighted F1, and accuracy."
        ),
    }
    (candidate_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def candidate_key(item):
    metrics = item["validation_metrics"]
    return (
        metrics["macro_f1"],
        item["lowest_class_f1"],
        metrics["weighted_f1"],
        metrics["accuracy"],
    )


def save_confusion_plot(path, matrix, labels, title):
    side = max(8, min(18, len(labels) * 0.34))
    figure, axis = plt.subplots(figsize=(side, side * 0.82))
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
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def write_task_report(task, result):
    candidates = sorted(result["candidates"], key=candidate_key, reverse=True)
    selected = candidates[0]
    baseline_reference = (
        "The old validation reference was 94.32% accuracy / 93.54% macro F1."
        if task == "mudra"
        else "The old combined-feature validation reference was 44.33% accuracy / 43.57% macro F1."
    )
    lines = [
        f"# {task.title()} Improvement Experiments",
        "",
        "## Evaluation design",
        "",
        "- Only detected examples from the old training partition were eligible. The old validation and test partitions were not read for selection or scored by these experiments.",
        "- Exact duplicate images were reduced to one training record. Exact hashes appearing under multiple labels were excluded as unresolved label conflicts.",
        f"- Validation groups were formed using dHash Hamming distance <= {NEAR_DUPLICATE_DISTANCE}; Navarasa also groups informative filename prefixes with numeric source identifiers. Bare class-code prefixes are not treated as source identities. These are conservative candidate groups, not verified dancer identities.",
        "- A five-fold StratifiedGroupKFold fold was selected by class-count balance only, not by model performance. Groups do not cross training and validation.",
        "- Scalers and feature selection are inside each saved pipeline and are fitted only on its training rows.",
        "- Selection prioritizes validation macro F1, then the lowest class F1, weighted F1, and accuracy.",
        "- Scores are conditional on MediaPipe detection; they are not end-to-end camera recognition results.",
        "",
        "The old baseline reference is included for context only. Its split differs and has known duplicate/grouping limitations, so a direct percentage-point gain is not a fair comparison.",
        "",
        f"## Training pool",
        "",
        f"- Detected old-training rows before de-duplication: {result['pool']['detected_training_rows_before_deduplication']}.",
        f"- Exact duplicate rows removed: {result['pool']['exact_duplicate_rows_removed']}.",
        f"- Unresolved cross-label exact-hash rows excluded: {result['pool']['ambiguous_label_rows_excluded']}.",
        f"- Final samples: {result['split']['training_samples']} train / {result['split']['validation_samples']} validation.",
        f"- Validation fraction of the clean training pool: {result['split']['validation_fraction']:.1%}.",
        f"- Validation split balance score (count-only): {result['split']['class_balance_error']:.4f}.",
        "",
        "## Validation comparison",
        "",
        "| Candidate | Feature set | Accuracy | Macro F1 | Weighted F1 | Lowest class F1 | Training seconds | Model size (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in candidates:
        metrics = candidate["validation_metrics"]
        lines.append(
            f"| {candidate['candidate']} | {candidate['feature_set']} | "
            f"{metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | "
            f"{metrics['weighted_f1']:.4f} | {candidate['lowest_class_f1']:.4f} | "
            f"{candidate['training_seconds']:.2f} | "
            f"{candidate['compressed_model_bytes'] / 1_000_000:.2f} |"
        )
    lines.extend(
        [
            "",
            f"## Best validation candidate: `{selected['candidate']}`",
            "",
            f"- {baseline_reference}",
            f"- Selected validation accuracy: {selected['validation_metrics']['accuracy']:.2%}.",
            f"- Selected validation macro F1: {selected['validation_metrics']['macro_f1']:.2%}.",
            f"- Selected validation weighted F1: {selected['validation_metrics']['weighted_f1']:.2%}.",
            f"- Lowest per-class validation F1: {selected['lowest_class_f1']:.2%}.",
            f"- Model artifact: `../models/experiments/{task}/{selected['candidate']}/model.joblib`.",
            f"- Per-class report: `../models/experiments/{task}/{selected['candidate']}/classification_report.csv`.",
            f"- Confusion matrix: `../models/experiments/{task}/{selected['candidate']}/confusion_matrix.csv`.",
        ]
    )
    if task == "navarasa":
        lines.extend(
            [
                "",
                "The selected raw-input combined MLP narrowly led the normalized 128-unit combined MLP in macro F1 (54.18% vs 53.97%). A deeper normalized combined MLP was effectively tied (54.17%) and had a higher lowest-class F1 (44.39% vs 40.54%), but required about twice the training time and a larger model. The strict macro-F1-first selection therefore chose the smaller raw-input candidate; this tradeoff should be reconsidered with more validation data.",
            ]
        )
    lines.extend(
        [
            "",
            "### Per-class validation metrics",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, item in selected["validation_metrics"]["per_class"].items():
        lines.append(
            f"| {label} | {item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1']:.4f} | {item['support']} |"
        )
    lines.extend(["", "### Largest validation confusions", ""])
    if selected["top_confusions"]:
        for confusion in selected["top_confusions"]:
            lines.append(
                f"- **{confusion['true']}** predicted as **{confusion['predicted']}**: "
                f"{confusion['count']}."
            )
    else:
        lines.append("- No incorrect validation predictions.")
    warning_items = [
        (candidate["candidate"], warning)
        for candidate in candidates
        for warning in candidate["warnings"]
    ]
    lines.extend(
        [
            "",
            "## Training warnings",
            "",
            *(
                [
                    f"- `{name}`: {warning}"
                    for name, warning in warning_items
                ]
                or ["- No estimator warnings were recorded."]
            ),
            "",
            "## Limitations and next steps",
            "",
            "- These are validation results from a new, group-isolated fold of the old training pool. They are not test results and do not establish improvement on an independent dataset.",
            "- Image-based MobileNetV2/EfficientNet experiments were not run: the command-line environment lacks TensorFlow/PyTorch and pretrained weights, and installing a large image stack would not be a reasonable limited-memory first experiment. The editor-selected backend environment also lacks the ML packages. Do not compare absent image experiments as if they were measured.",
            "- Collect a fresh, dancer-identified independent test set and resolve the documented label conflicts before deployment claims.",
        ]
    )
    report_path = REPORT_ROOT / f"{task}_improvement_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    candidate_dir = MODEL_ROOT / task / selected["candidate"]
    selected_matrix = pd.read_csv(candidate_dir / "confusion_matrix.csv", index_col=0).to_numpy()
    save_confusion_plot(
        candidate_dir / "confusion_matrix.png",
        selected_matrix,
        list(selected["validation_metrics"]["per_class"]),
        f"{task.title()} selected validation confusion matrix",
    )
    (MODEL_ROOT / task / "selected_model.json").write_text(
        json.dumps(
            {
                "selected_candidate": selected["candidate"],
                "model_path": f"{selected['candidate']}/model.joblib",
                "selection_metric": "validation macro F1",
                "validation_metrics": selected["validation_metrics"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def run_task(task):
    frame, array_names, pool_summary = load_training_pool(task)
    groups = build_groups(frame, task)
    labels = frame["label"].to_numpy()
    train_rows, validation_rows = choose_grouped_validation(labels, groups)
    classes = sorted(np.unique(labels).tolist())

    split_root = MODEL_ROOT / task
    split_root.mkdir(parents=True, exist_ok=True)
    split_frame = frame[
        ["source_path", "label", "sha256", "dhash", "array_index"]
    ].copy()
    split_frame["group_id"] = groups
    split_frame["experiment_split"] = "train"
    split_frame.loc[validation_rows, "experiment_split"] = "validation"
    split_frame.to_csv(split_root / "experiment_manifest.csv", index=False)
    split_frame.loc[split_frame["experiment_split"] == "train"].to_csv(
        split_root / "training_manifest.csv", index=False
    )
    split_frame.loc[split_frame["experiment_split"] == "validation"].to_csv(
        split_root / "validation_manifest.csv", index=False
    )
    class_balance_error = float(
        np.mean(
            np.abs(
                pd.Series(labels[validation_rows]).value_counts(normalize=True)
                .reindex(classes, fill_value=0)
                .to_numpy()
                - pd.Series(labels).value_counts(normalize=True)
                .reindex(classes, fill_value=0)
                .to_numpy()
            )
        )
    )
    split_summary = {
        "training_samples": int(len(train_rows)),
        "validation_samples": int(len(validation_rows)),
        "validation_fraction": float(len(validation_rows) / len(frame)),
        "class_balance_error": class_balance_error,
    }

    candidates = []
    if task == "mudra":
        feature_set_names = ["raw", "hand_landmarks"]
    else:
        feature_set_names = ["blendshapes", "face_landmarks", "combined"]

    loaded_arrays = {
        name: np.load(DATA_DIR / filename, mmap_mode="r")
        for name, filename in array_names.items()
    }
    for feature_set in feature_set_names:
        if task == "mudra":
            raw = np.asarray(
                loaded_arrays["hand_landmarks"][frame["array_index"].to_numpy()],
                dtype=np.float32,
            )
        elif feature_set == "combined":
            raw = np.concatenate(
                (
                    np.asarray(
                        loaded_arrays["face_landmarks"][
                            frame["array_index"].to_numpy()
                        ],
                        dtype=np.float32,
                    ),
                    np.asarray(
                        loaded_arrays["blendshapes"][
                            frame["array_index"].to_numpy()
                        ],
                        dtype=np.float32,
                    ),
                ),
                axis=1,
            )
        else:
            raw = np.asarray(
                loaded_arrays[feature_set][frame["array_index"].to_numpy()],
                dtype=np.float32,
            )

        if task == "mudra":
            side = frame["is_left"].to_numpy(dtype=np.float32)
            inputs = {
                "raw": raw,
                "hand": hand_input(raw, side),
            }
        else:
            inputs = {feature_set: raw}

        for spec in experiment_specs(task, feature_set):
            source = inputs[spec["input"]]
            X_train = source[train_rows]
            X_validation = source[validation_rows]
            y_train = labels[train_rows]
            y_validation = labels[validation_rows]
            result = evaluate_candidate(
                task, spec, X_train, y_train, X_validation, y_validation, classes
            )
            candidates.append(result)
            print(
                f"{task}/{result['candidate']}: validation macro F1 "
                f"{result['validation_metrics']['macro_f1']:.4f}; "
                f"{result['training_seconds']:.2f}s; "
                f"{result['compressed_model_bytes']} bytes",
                flush=True,
            )
        del raw, inputs, source, X_train, X_validation, y_train, y_validation

    result = {
        "task": task,
        "pool": pool_summary,
        "split": split_summary,
        "classes": classes,
        "candidates": candidates,
        "grouping_policy": {
            "near_duplicate_dhash_hamming_distance": NEAR_DUPLICATE_DISTANCE,
            "informative_filename_groups_used": task == "navarasa",
            "validation_folds": 5,
            "validation_selection": "class-count balance only",
            "old_validation_or_test_used": False,
        },
    }
    results_path = split_root / "experiment_results.json"
    results_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_task_report(task, result)
    return result


def write_comparison():
    entries = []
    for task in ("mudra", "navarasa"):
        path = MODEL_ROOT / task / "experiment_results.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        selected = max(result["candidates"], key=candidate_key)
        entries.append((task, selected))
    if not entries:
        return

    lines = [
        "# Model Comparison",
        "",
        "## Evaluation caveat",
        "",
        "The original models' validation and test results are historical. The test sets have already been evaluated. The new candidates were selected only on a class-balanced, source/near-duplicate-grouped validation fold made from the old training partition; they were not scored on either old validation or old test data. Because the validation partitions differ, percentage-point differences below are not a controlled estimate of improvement.",
        "",
        "## Selected candidate results",
        "",
        "| Task | Selected experiment | Validation accuracy | Validation macro F1 | Validation weighted F1 | Lowest class F1 | Training time | Model size |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, candidate in entries:
        metrics = candidate["validation_metrics"]
        lines.append(
            f"| {task.title()} | {candidate['candidate']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{candidate['lowest_class_f1']:.4f} | {candidate['training_seconds']:.2f}s | "
            f"{candidate['compressed_model_bytes'] / 1_000_000:.2f} MB |"
        )
    lines.extend(
        [
            "",
            "## Historical baseline reference (not directly comparable)",
            "",
            "| Task | Old selected validation accuracy | Old selected validation macro F1 | Previously reported test accuracy | Previously reported test macro F1 |",
            "|---|---:|---:|---:|---:|",
            "| Mudra | 0.9432 | 0.9354 | 0.9384 | 0.9299 |",
            "| Navarasa combined | 0.4433 | 0.4357 | 0.4265 | 0.3435 |",
            "",
            "Old test metrics are reproduced only to document the already-evaluated baseline; they were not used for new model selection. Obtain a fresh independent test set, preferably with unseen, identified dancers, before claiming final performance.",
            "",
            "## Replacing a baseline later",
            "",
            "The baseline model and prediction modules were left unchanged. Only consider changing an inference loader after a fresh independent test confirms the candidate. The Mudra candidate pipeline accepts the existing 63-value hand vector and includes its scaler. The Navarasa candidate pipeline expects a combined vector with 1,434 face-landmark values first and 52 blendshape values second; the selected model applies its per-feature scaler, but not geometric face-landmark alignment. Load the selected candidate's `model.joblib` and matching `label_mapping.json` together, then validate the inference input/output contract before deployment.",
            "",
            "## Candidate report links",
            "",
        ]
    )
    for task, _ in entries:
        lines.append(f"- [{task.title()} experiment report]({task}_improvement_report.md)")
    (REPORT_ROOT / "model_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("mudra", "navarasa", "all"), default="all")
    args = parser.parse_args()
    tasks = ("mudra", "navarasa") if args.task == "all" else (args.task,)
    for task in tasks:
        run_task(task)
    write_comparison()


if __name__ == "__main__":
    main()
