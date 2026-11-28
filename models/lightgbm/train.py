import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import gc
import json
import sys
import time
from pathlib import Path

# Import pyarrow trước numpy/pandas/sklearn/lightgbm để tránh Segfault trên Python 3.13 của Kaggle
import pyarrow.parquet as pq
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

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

LGBM_DIR = Path(os.environ["LGBM_OUT"]) if "LGBM_OUT" in os.environ else PROJECT_ROOT / "models" / "lightgbm"
ARTIFACTS_DIR = LGBM_DIR / "artifacts"
EVIDENCE_DIR = LGBM_DIR / "evidence"

NORMAL_KEEP_RATIO = 0.10
MAX_CATEGORIES = 200
EARLY_STOPPING_ROUNDS = 30
PREDICT_CHUNK = 200_000
NUM_THREADS = 4

CANDIDATES = [
    {
        "n_estimators": 350,
        "learning_rate": 0.08,
        "num_leaves": 63,
        "max_depth": 12,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "class_weight": None,
    },
    {
        "n_estimators": 350,
        "learning_rate": 0.08,
        "num_leaves": 63,
        "max_depth": 12,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "class_weight": "sqrt_balanced",
    },
    {
        "n_estimators": 450,
        "learning_rate": 0.05,
        "num_leaves": 95,
        "max_depth": -1,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 2.0,
        "class_weight": "sqrt_balanced",
    },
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
        except (ValueError, OverflowError):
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
            if len(cmap) < MAX_CATEGORIES and s not in cmap:
                cmap[s] = float(len(cmap) + 1)
            return cmap.get(s, np.nan)
        return cmap.get(s, np.nan)


def _convert_column_values(raw_vals: list, cmap: dict, fit_cats: bool) -> np.ndarray:
    """Chuyển đổi danh sách giá trị của 1 cột sang mảng float32 dùng bộ nhớ đệm (memoization)."""
    cache = {}
    out = np.empty(len(raw_vals), dtype=np.float32)
    for idx, v in enumerate(raw_vals):
        if v is None:
            out[idx] = np.nan
        elif isinstance(v, bool):
            out[idx] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            try:
                out[idx] = float(v)
            except OverflowError:
                out[idx] = np.nan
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


def load_train_columnar(
    parquet_path: Path,
    feature_cols: list[str],
    normal_keep_ratio: float = NORMAL_KEEP_RATIO,
):
    """Đọc từng cột từ Parquet (không dùng to_pandas), giữ 100% mẫu tấn công + 10% mẫu Normal."""
    rng = np.random.default_rng(SEED)

    y_all = read_labels(parquet_path)
    is_attack = y_all != NORMAL_INDEX
    keep_mask = is_attack | (rng.random(len(y_all)) < normal_keep_ratio)
    keep_indices = np.flatnonzero(keep_mask)
    y_train = y_all[keep_indices]
    del y_all, is_attack, keep_mask
    gc.collect()

    n_rows = len(keep_indices)
    n_cols = len(feature_cols)
    X_train = np.empty((n_rows, n_cols), dtype=np.float32)
    col_medians = np.zeros(n_cols, dtype=np.float32)
    cat_maps = {}

    for i, col_name in enumerate(feature_cols):
        col_vals = pq.read_table(parquet_path, columns=[col_name], use_threads=False)[col_name].to_pylist()
        sampled_vals = [col_vals[idx] for idx in keep_indices]
        del col_vals

        cmap = {}
        arr = _convert_column_values(sampled_vals, cmap, fit_cats=True)
        del sampled_vals

        if cmap:
            cat_maps[col_name] = cmap

        finite = np.isfinite(arr)
        med = float(np.median(arr[finite])) if np.any(finite) else 0.0
        col_medians[i] = med
        arr[~finite] = med
        X_train[:, i] = arr

        if (i + 1) % 50 == 0 or (i + 1) == n_cols:
            print(f"    -> Đã nạp {i + 1}/{n_cols} cột...", flush=True)

    gc.collect()
    return X_train, y_train, col_medians, cat_maps


def load_eval_columnar(
    parquet_path: Path,
    feature_cols: list[str],
    col_medians: np.ndarray,
    cat_maps: dict,
):
    """Nạp toàn bộ tập Val/Test theo từng cột một để tránh tràn RAM và Segfault."""
    y_true = read_labels(parquet_path)
    n_rows = len(y_true)
    n_cols = len(feature_cols)
    X = np.empty((n_rows, n_cols), dtype=np.float32)

    for i, col_name in enumerate(feature_cols):
        col_vals = pq.read_table(parquet_path, columns=[col_name], use_threads=False)[col_name].to_pylist()
        cmap = cat_maps.get(col_name, {})
        arr = _convert_column_values(col_vals, cmap, fit_cats=False)
        del col_vals

        finite = np.isfinite(arr)
        arr[~finite] = col_medians[i]
        X[:, i] = arr

        if (i + 1) % 80 == 0 or (i + 1) == n_cols:
            print(f"    -> Đã nạp {i + 1}/{n_cols} cột...", flush=True)

    gc.collect()
    return X, y_true


def compute_class_weights(y: np.ndarray, mode: str | None) -> dict[int, float] | None:
    """Tính trọng số lớp dạng sqrt-balanced để nâng Recall lớp hiếm mà không bùng nổ cảnh báo giả."""
    if mode is None:
        return None
    classes, counts = np.unique(y, return_counts=True)
    n_total = float(len(y))
    n_classes = float(len(classes))
    if mode == "sqrt_balanced":
        raw = np.sqrt(n_total / (n_classes * counts.astype(np.float64)))
        norm = raw / np.mean(raw)
        return {int(cls): float(w) for cls, w in zip(classes, norm)}
    if mode == "balanced":
        raw = n_total / (n_classes * counts.astype(np.float64))
        return {int(cls): float(w) for cls, w in zip(classes, raw)}
    raise ValueError(f"Chế độ class_weight không hỗ trợ: {mode}")


def predict_chunked(model, X: np.ndarray, chunk_size: int = PREDICT_CHUNK) -> np.ndarray:
    preds = np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), chunk_size):
        stop = min(start + chunk_size, len(X))
        preds[start:stop] = model.predict(X[start:stop])
    return preds


def save_evidence(y_true, y_pred, feature_cols, importances, train_sec, latency_ms, best_params):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_indices = list(range(len(LABELS)))
    metrics = {
        "model": "LightGBM",
        "best_params": best_params,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "train_time_seconds": float(train_sec),
        "predict_latency_ms_per_packet": float(latency_ms),
        "total_test_packets": int(len(y_true)),
    }
    (EVIDENCE_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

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
    ax.set_title("LightGBM - Normalized Confusion Matrix (AWID3 Test)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    importances_arr = np.asarray(importances, dtype=np.float64)
    top_k = min(20, len(feature_cols))
    top_idx = np.argsort(importances_arr)[-top_k:]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(np.asarray(feature_cols)[top_idx], importances_arr[top_idx], color="#2b7bba")
    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title("LightGBM - Top 20 Most Important Features")
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "feature_importance.png", dpi=160)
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

    print("[*] Đang nạp tập Train theo từng cột (100% lớp tấn công + 10% lớp Normal)...", flush=True)
    t0 = time.time()
    X_train, y_train, col_medians, cat_maps = load_train_columnar(
        train_path, feature_cols, normal_keep_ratio=NORMAL_KEEP_RATIO
    )
    print(
        f"[+] Đã nạp X_train: {X_train.shape} | RAM: {X_train.nbytes / (1024**3):.2f} GB ({time.time() - t0:.1f}s)",
        flush=True,
    )
    cls_counts = {INDEX_TO_LABEL[int(c)]: int(n) for c, n in zip(*np.unique(y_train, return_counts=True))}
    print(f"    Phân bố lớp Train: {cls_counts}", flush=True)

    print("\n[*] Đang nạp tập Validation theo từng cột...", flush=True)
    t_val = time.time()
    X_val, y_val = load_eval_columnar(val_path, feature_cols, col_medians, cat_maps)
    print(
        f"[+] Đã nạp X_val: {X_val.shape} | RAM: {X_val.nbytes / (1024**3):.2f} GB ({time.time() - t_val:.1f}s)",
        flush=True,
    )

    best_model, best_params, best_train_sec, best_f1 = None, None, 0.0, -1.0

    for params in CANDIDATES:
        cw = compute_class_weights(y_train, params["class_weight"])
        val_sw = None
        if cw is not None:
            val_sw = [np.array([cw.get(int(c), 1.0) for c in y_val], dtype=np.float32)]

        print(f"\n[*] Đang train LightGBM với tham số: {params}", flush=True)
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(LABELS),
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"],
            max_depth=params["max_depth"],
            min_child_samples=params["min_child_samples"],
            subsample=params["subsample"],
            subsample_freq=1,
            colsample_bytree=params["colsample_bytree"],
            reg_lambda=params["reg_lambda"],
            class_weight=cw,
            importance_type="gain",
            random_state=SEED,
            n_jobs=NUM_THREADS,
            verbose=-1,
        )

        ts = time.time()
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_sample_weight=val_sw,
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True),
                lgb.log_evaluation(50),
            ],
        )
        elapsed = time.time() - ts

        yv_pred = predict_chunked(clf, X_val)
        val_f1 = f1_score(y_val, yv_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, yv_pred)
        best_iter = int(getattr(clf, "best_iteration_", 0) or params["n_estimators"])
        print(
            f"[+] Hoàn tất {elapsed:.1f}s (best_iter={best_iter}) -> Val Accuracy: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model = clf
            best_params = {**params, "best_iteration": best_iter}
            best_train_sec = elapsed
        else:
            del clf
        del val_sw, yv_pred
        gc.collect()

    del X_train, y_train, X_val, y_val
    gc.collect()

    print(f"\n[*] Mô hình tốt nhất trên Validation (Macro-F1={best_f1:.4f}): {best_params}", flush=True)
    print("[*] Đang nạp tập Test để đánh giá cuối cùng...", flush=True)
    t_test = time.time()
    X_test, y_test = load_eval_columnar(test_path, feature_cols, col_medians, cat_maps)
    print(f"[+] Đã nạp X_test: {X_test.shape} ({time.time() - t_test:.1f}s)", flush=True)

    sample_n = min(1000, len(X_test))
    t_lat = time.perf_counter()
    best_model.predict(X_test[:sample_n])
    latency_ms = (time.perf_counter() - t_lat) * 1000.0 / sample_n

    yt_pred = predict_chunked(best_model, X_test)
    metrics = save_evidence(
        y_test,
        yt_pred,
        feature_cols,
        best_model.feature_importances_,
        best_train_sec,
        latency_ms,
        best_params,
    )
    print("[+] Kết quả trên tập Test:", json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    del X_test, y_test, yt_pred
    gc.collect()

    model_file = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(best_model, model_file, compress=3)

    metadata = {
        "model_name": "lightgbm",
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
    print(
        f"\n[SUCCESS] Đã lưu model.joblib ({model_mb:.2f} MB) và metadata.json ({meta_mb:.2f} MB) tại {ARTIFACTS_DIR}",
        flush=True,
    )
    if model_mb >= 100.0 or meta_mb >= 100.0:
        print("[WARNING] Có tệp vượt quá giới hạn 100 MB của GitHub!", flush=True)
    print(f"[SUCCESS] Đã lưu toàn bộ bằng chứng tại {EVIDENCE_DIR}", flush=True)


if __name__ == "__main__":
    main()
