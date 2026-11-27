import gc
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

if "__file__" in globals():
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
elif (Path.cwd() / "shared").exists():
    PROJECT_ROOT = Path.cwd()
else:
    PROJECT_ROOT = Path("/kaggle/working/ML-for-Wireless-Security-Threats-Identification")

sys.path.insert(0, str(PROJECT_ROOT))

from shared.config import (
    DROP_COLUMNS,
    INDEX_TO_LABEL,
    LABEL_COLUMN,
    LABEL_TO_INDEX,
    LABELS,
    NORMAL_INDEX,
    SEED,
    find_dataset_dir,
)

MLP_DIR = Path(os.environ["MLP_OUT"]) if "MLP_OUT" in os.environ else PROJECT_ROOT / "models" / "mlp"
ARTIFACTS_DIR = MLP_DIR / "artifacts"
EVIDENCE_DIR = MLP_DIR / "evidence"

NORMAL_KEEP_RATIO = 0.10
CAP_PER_CLASS = 150_000
CLIP_VALUE = 10.0
PREDICT_CHUNK = 200_000

CANDIDATES = [
    {"hidden_layer_sizes": [128, 64], "alpha": 1e-4, "learning_rate_init": 1e-3, "oversample_to": None},
    {"hidden_layer_sizes": [256, 128], "alpha": 1e-4, "learning_rate_init": 1e-3, "oversample_to": None},
    {"hidden_layer_sizes": [256, 128], "alpha": 1e-3, "learning_rate_init": 1e-3, "oversample_to": 50_000},
]


def get_feature_columns(parquet_path: Path) -> list[str]:
    schema = pq.read_schema(parquet_path)
    excluded = set(DROP_COLUMNS) | {LABEL_COLUMN}
    return [name for name in schema.names if name not in excluded]


def _parse_token(raw_str: str, cmap: dict, fit_cats: bool) -> float:
    s = raw_str.strip()
    if not s or s.lower() in ("nan", "none", "?"):
        return np.nan
    if "," in s:
        s = s.split(",", 1)[0].strip()
    if s.startswith(("0x", "0X")):
        try:
            return float(int(s, 16))
        except ValueError:
            return np.nan
    low = s.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(s)
    except ValueError:
        if fit_cats:
            if len(cmap) < 200 and s not in cmap:
                cmap[s] = float(len(cmap) + 1)
            return cmap.get(s, np.nan)
        return cmap.get(s, np.nan)


def _convert_column_values(raw_vals: list, cmap: dict, fit_cats: bool) -> np.ndarray:
    cache = {}
    out = np.empty(len(raw_vals), dtype=np.float32)
    for idx, v in enumerate(raw_vals):
        if v is None:
            out[idx] = np.nan
        elif isinstance(v, (int, float)):
            out[idx] = float(v)
        elif v in cache:
            out[idx] = cache[v]
        else:
            parsed = _parse_token(str(v), cmap, fit_cats)
            cache[v] = parsed
            out[idx] = parsed
    return out


def read_labels(parquet_path: Path) -> np.ndarray:
    raw_labels = pq.read_table(parquet_path, columns=[LABEL_COLUMN], use_threads=False)[LABEL_COLUMN].to_pylist()
    return np.fromiter(
        (LABEL_TO_INDEX.get(str(lbl).strip(), NORMAL_INDEX) for lbl in raw_labels),
        dtype=np.int64,
        count=len(raw_labels),
    )


def select_training_rows(y_all: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    keep = np.zeros(len(y_all), dtype=bool)
    for cls in np.unique(y_all):
        positions = np.flatnonzero(y_all == cls)
        if cls == NORMAL_INDEX:
            positions = positions[rng.random(len(positions)) < NORMAL_KEEP_RATIO]
        if len(positions) > CAP_PER_CLASS:
            positions = rng.choice(positions, CAP_PER_CLASS, replace=False)
        keep[positions] = True
    return np.flatnonzero(keep)


def oversample(X: np.ndarray, y: np.ndarray, target: int, rng: np.random.Generator):
    parts = [np.arange(len(y))]
    for cls in np.unique(y):
        positions = np.flatnonzero(y == cls)
        if len(positions) < target:
            parts.append(rng.choice(positions, target - len(positions), replace=True))
    idx = np.concatenate(parts)
    return X[idx], y[idx]


def load_train_columnar(parquet_path: Path, feature_cols: list[str]):
    rng = np.random.default_rng(SEED)
    y_all = read_labels(parquet_path)
    keep_indices = select_training_rows(y_all, rng)
    y_train = y_all[keep_indices]
    del y_all
    gc.collect()

    n_cols = len(feature_cols)
    X_train = np.empty((len(keep_indices), n_cols), dtype=np.float32)
    col_medians = np.zeros(n_cols, dtype=np.float32)
    cat_maps = {}

    for i, col_name in enumerate(feature_cols):
        col_vals = pq.read_table(parquet_path, columns=[col_name], use_threads=False)[col_name].to_pylist()
        sampled_vals = [col_vals[idx] for idx in keep_indices]
        del col_vals

        cmap = cat_maps.setdefault(col_name, {})
        arr = _convert_column_values(sampled_vals, cmap, fit_cats=True)
        del sampled_vals

        finite = np.isfinite(arr)
        med = float(np.median(arr[finite])) if np.any(finite) else 0.0
        col_medians[i] = med
        arr[~finite] = med
        X_train[:, i] = arr

        if (i + 1) % 50 == 0 or (i + 1) == n_cols:
            print(f"    -> Đã nạp {i + 1}/{n_cols} cột...", flush=True)

    gc.collect()
    return X_train, y_train, col_medians, cat_maps


def load_eval_columnar(parquet_path: Path, feature_cols: list[str], col_medians: np.ndarray, cat_maps: dict):
    y_true = read_labels(parquet_path)
    X = np.empty((len(y_true), len(feature_cols)), dtype=np.float32)

    for i, col_name in enumerate(feature_cols):
        col_vals = pq.read_table(parquet_path, columns=[col_name], use_threads=False)[col_name].to_pylist()
        arr = _convert_column_values(col_vals, cat_maps.get(col_name, {}), fit_cats=False)
        del col_vals

        finite = np.isfinite(arr)
        arr[~finite] = col_medians[i]
        X[:, i] = arr

    gc.collect()
    return X, y_true


def build_pipeline(params: dict) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -CLIP_VALUE, "a_max": CLIP_VALUE})),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
                    alpha=params["alpha"],
                    learning_rate_init=params["learning_rate_init"],
                    batch_size=512,
                    max_iter=40,
                    early_stopping=True,
                    n_iter_no_change=5,
                    random_state=SEED,
                ),
            ),
        ]
    )


def predict_chunked(model, X: np.ndarray) -> np.ndarray:
    return np.concatenate([model.predict(X[s:s + PREDICT_CHUNK]) for s in range(0, len(X), PREDICT_CHUNK)])


def save_evidence(y_true, y_pred, mlp, train_sec, latency_ms, best_params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    label_indices = list(range(len(LABELS)))
    metrics = {
        "model": "MLP",
        "best_params": best_params,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "train_time_seconds": float(train_sec),
        "predict_latency_ms_per_packet": float(latency_ms),
        "total_test_packets": int(len(y_true)),
    }
    (EVIDENCE_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    report = classification_report(
        y_true, y_pred, labels=label_indices, target_names=LABELS, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(EVIDENCE_DIR / "per_class_report.csv", index_label="class")

    cm = confusion_matrix(y_true, y_pred, labels=label_indices).astype(float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(label_indices, LABELS, rotation=55, ha="right")
    ax.set_yticks(label_indices, LABELS)
    ax.set_xlabel("Dự đoán (Predicted)")
    ax.set_ylabel("Thực tế (True)")
    ax.set_title("MLP - Normalized Confusion Matrix (AWID3 Test)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, color="#2b7bba")
    ax_loss.set_title("MLP - Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_acc.plot(range(1, len(mlp.validation_scores_) + 1), mlp.validation_scores_, color="#d1495b")
    ax_acc.set_title("MLP - Validation Accuracy (internal split)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "training_curve.png", dpi=160)
    plt.close(fig)

    return metrics


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    data_dir = find_dataset_dir()
    train_path = data_dir / "train.parquet"
    val_path = data_dir / "val.parquet"
    test_path = data_dir / "test.parquet"

    feature_cols = get_feature_columns(train_path)
    print(f"[*] Số cột đặc trưng sử dụng: {len(feature_cols)}", flush=True)

    print(f"[*] Đang nạp tập Train (10% Normal, tối đa {CAP_PER_CLASS} mẫu mỗi lớp)...", flush=True)
    t0 = time.time()
    X_train, y_train, col_medians, cat_maps = load_train_columnar(train_path, feature_cols)
    print(f"[+] X_train: {X_train.shape} ({time.time() - t0:.1f}s)", flush=True)
    print(f"    Phân bố lớp: {dict(zip(*np.unique(y_train, return_counts=True)))}", flush=True)

    print("\n[*] Đang nạp tập Validation...", flush=True)
    X_val, y_val = load_eval_columnar(val_path, feature_cols, col_medians, cat_maps)

    rng = np.random.default_rng(SEED)
    best_model, best_params, best_train_sec, best_f1 = None, None, 0.0, -1.0
    for params in CANDIDATES:
        print(f"\n[*] Đang train MLP với tham số: {params}", flush=True)
        if params["oversample_to"]:
            X_fit, y_fit = oversample(X_train, y_train, params["oversample_to"], rng)
        else:
            X_fit, y_fit = X_train, y_train

        ts = time.time()
        model = build_pipeline(params)
        model.fit(X_fit, y_fit)
        elapsed = time.time() - ts
        del X_fit, y_fit
        gc.collect()

        yv_pred = predict_chunked(model, X_val)
        val_f1 = f1_score(y_val, yv_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, yv_pred)
        print(f"[+] {elapsed:.1f}s | Val Accuracy: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1, best_model, best_params, best_train_sec = val_f1, model, params, elapsed

    del X_train, y_train, X_val, y_val
    gc.collect()

    print("\n[*] Đang nạp tập Test để đánh giá cuối cùng...", flush=True)
    X_test, y_test = load_eval_columnar(test_path, feature_cols, col_medians, cat_maps)

    t_lat = time.perf_counter()
    best_model.predict(X_test[:1000])
    latency_ms = (time.perf_counter() - t_lat) * 1000.0 / 1000.0

    yt_pred = predict_chunked(best_model, X_test)
    metrics = save_evidence(
        y_test, yt_pred, best_model.named_steps["mlp"], best_train_sec, latency_ms, best_params
    )
    print("[+] Kết quả trên tập Test:", json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    del X_test, y_test
    gc.collect()

    model_file = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(best_model, model_file, compress=3)

    metadata = {
        "model_name": "mlp",
        "model_file": "model.joblib",
        "best_params": best_params,
        "feature_columns": feature_cols,
        "label_mapping": {str(k): v for k, v in INDEX_TO_LABEL.items()},
        "col_defaults": {col: float(val) for col, val in zip(feature_cols, col_medians)},
        "category_maps": cat_maps,
    }
    meta_file = ARTIFACTS_DIR / "metadata.json"
    meta_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    model_mb = model_file.stat().st_size / (1024 * 1024)
    meta_mb = meta_file.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] model.joblib: {model_mb:.1f} MB | metadata.json: {meta_mb:.1f} MB (cả hai phải < 100 MB)", flush=True)
    print(f"[SUCCESS] Artifacts: {ARTIFACTS_DIR}", flush=True)
    print(f"[SUCCESS] Evidence: {EVIDENCE_DIR}", flush=True)


if __name__ == "__main__":
    main()
