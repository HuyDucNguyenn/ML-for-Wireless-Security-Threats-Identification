import gc
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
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

RF_DIR = PROJECT_ROOT / "models" / "random_forest"
ARTIFACTS_DIR = RF_DIR / "artifacts"
EVIDENCE_DIR = RF_DIR / "evidence"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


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
            return cmap[s]
        return cmap.get(s, np.nan)


def _convert_column_values(raw_vals: list, cmap: dict, fit_cats: bool) -> np.ndarray:
    """Chuyển đổi danh sách giá trị của 1 cột sang mảng float32 dùng bộ nhớ đệm (memoization)."""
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


def load_train_columnar(parquet_path: Path, feature_cols: list[str], normal_keep_ratio: float = 0.10):
    """Đọc từng cột một từ Parquet (không dùng to_pandas), giữ 100% mẫu tấn công + 10% mẫu Normal."""
    rng = np.random.default_rng(SEED)

    # 1. Đọc trước cột nhãn để xác định các dòng cần giữ lại
    raw_labels = pq.read_table(parquet_path, columns=[LABEL_COLUMN], use_threads=False)[LABEL_COLUMN].to_pylist()
    y_all = np.fromiter(
        (LABEL_TO_INDEX.get(str(lbl).strip(), NORMAL_INDEX) for lbl in raw_labels),
        dtype=np.int64,
        count=len(raw_labels),
    )
    del raw_labels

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

    # 2. Đọc và chuẩn hóa lần lượt từng cột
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
    """Nạp toàn bộ tập Val/Test theo từng cột một để tránh tràn RAM và Segfault."""
    raw_labels = pq.read_table(parquet_path, columns=[LABEL_COLUMN], use_threads=False)[LABEL_COLUMN].to_pylist()
    y_true = np.fromiter(
        (LABEL_TO_INDEX.get(str(lbl).strip(), NORMAL_INDEX) for lbl in raw_labels),
        dtype=np.int64,
        count=len(raw_labels),
    )
    del raw_labels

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

    gc.collect()
    return X, y_true


def save_evidence(y_true, y_pred, feature_cols, importances, train_sec, latency_ms, best_params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_indices = list(range(len(LABELS)))
    metrics = {
        "model": "Random Forest",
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
    ax.set_title("Random Forest - Normalized Confusion Matrix (AWID3 Test)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    top_idx = np.argsort(importances)[-20:]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(np.asarray(feature_cols)[top_idx], importances[top_idx], color="#2b7bba")
    ax.set_title("Random Forest - Top 20 Most Important Features")
    fig.tight_layout()
    fig.savefig(EVIDENCE_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    return metrics


def main():
    data_dir = find_dataset_dir()
    train_path = data_dir / "train.parquet"
    val_path = data_dir / "val.parquet"
    test_path = data_dir / "test.parquet"

    feature_cols = get_feature_columns(train_path)
    print(f"[*] Số cột đặc trưng sử dụng: {len(feature_cols)}", flush=True)

    print("[*] Đang nạp tập Train theo từng cột (100% lớp tấn công + 10% lớp Normal)...", flush=True)
    t0 = time.time()
    X_train, y_train, col_medians, cat_maps = load_train_columnar(train_path, feature_cols, normal_keep_ratio=0.10)
    print(f"[+] Đã nạp X_train: {X_train.shape} | RAM: {X_train.nbytes / (1024**3):.2f} GB ({time.time() - t0:.1f}s)", flush=True)

    candidates = [
        {"n_estimators": 80, "max_depth": 20, "min_samples_leaf": 10, "class_weight": None},
        {"n_estimators": 100, "max_depth": 22, "min_samples_leaf": 10, "class_weight": "balanced_subsample"},
    ]

    trained = []
    for params in candidates:
        ts = time.time()
        print(f"\n[*] Đang train Random Forest với tham số: {params}", flush=True)
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight=params["class_weight"],
            n_jobs=4,
            random_state=SEED,
        )
        clf.fit(X_train, y_train)
        elapsed = time.time() - ts
        print(f"[+] Hoàn tất train trong {elapsed:.1f}s", flush=True)
        trained.append((params, clf, elapsed))

    del X_train, y_train
    gc.collect()

    print("\n[*] Đang nạp tập Validation để chọn mô hình tốt nhất...", flush=True)
    X_val, y_val = load_eval_columnar(val_path, feature_cols, col_medians, cat_maps)

    best_model, best_params, best_train_sec, best_f1 = None, None, 0.0, -1.0
    for params, clf, elapsed in trained:
        yv_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, yv_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, yv_pred)
        print(f"[+] {params} -> Val Accuracy: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model = clf
            best_params = params
            best_train_sec = elapsed

    del X_val, y_val, trained
    gc.collect()

    print("\n[*] Đang nạp tập Test để đánh giá cuối cùng...", flush=True)
    X_test, y_test = load_eval_columnar(test_path, feature_cols, col_medians, cat_maps)

    t_lat = time.perf_counter()
    best_model.predict(X_test[:1000])
    latency_ms = (time.perf_counter() - t_lat) * 1000.0 / 1000.0

    yt_pred = best_model.predict(X_test)
    metrics = save_evidence(
        y_test, yt_pred, feature_cols, best_model.feature_importances_, best_train_sec, latency_ms, best_params
    )
    print("[+] Kết quả trên tập Test:", json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    del X_test, y_test
    gc.collect()

    model_file = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(best_model, model_file, compress=3)

    metadata = {
        "model_name": "random_forest",
        "model_file": "model.joblib",
        "best_params": best_params,
        "feature_columns": feature_cols,
        "label_mapping": {str(k): v for k, v in INDEX_TO_LABEL.items()},
        "col_defaults": {col: float(val) for col, val in zip(feature_cols, col_medians)},
        "category_maps": cat_maps,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    size_mb = model_file.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Đã lưu model.joblib ({size_mb:.1f} MB) tại {ARTIFACTS_DIR}", flush=True)
    print(f"[SUCCESS] Đã lưu toàn bộ bằng chứng tại {EVIDENCE_DIR}", flush=True)


if __name__ == "__main__":
    main()
