import os
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import gc
import json
import sys
import time
from pathlib import Path

# Bắt buộc import pyarrow trước numpy/pandas/sklearn/matplotlib để tránh Segfault trên Python 3.13
import pyarrow.parquet as pq
import joblib
import numpy as np
import pandas as pd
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
from shared.feature_pipeline import convert_dataframe_to_float32

RF_DIR = PROJECT_ROOT / "models" / "random_forest"
ARTIFACTS_DIR = RF_DIR / "artifacts"
EVIDENCE_DIR = RF_DIR / "evidence"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def get_feature_columns(parquet_path: Path) -> list[str]:
    schema = pq.read_schema(parquet_path)
    excluded = set(DROP_COLUMNS) | {LABEL_COLUMN}
    return [name for name in schema.names if name not in excluded]


def load_train_balanced(parquet_path: Path, feature_cols: list[str], normal_keep_ratio: float = 0.10):
    """Đọc theo từng lô nhỏ 50.000 dòng, giữ 100% mẫu tấn công và 10% mẫu Normal để chống tràn RAM."""
    pf = pq.ParquetFile(parquet_path)
    rng = np.random.default_rng(SEED)
    cat_maps = {}
    X_chunks, y_chunks = [], []

    for batch in pf.iter_batches(batch_size=50_000, columns=[LABEL_COLUMN] + feature_cols, use_threads=False):
        df = batch.to_pandas()
        y_b = df[LABEL_COLUMN].astype(str).str.strip().map(LABEL_TO_INDEX).fillna(NORMAL_INDEX).to_numpy(dtype=np.int64)

        is_attack = y_b != NORMAL_INDEX
        keep_normal = (~is_attack) & (rng.random(len(y_b)) < normal_keep_ratio)
        keep_mask = is_attack | keep_normal

        if np.any(keep_mask):
            df_kept = df.loc[keep_mask, feature_cols].reset_index(drop=True)
            X_b = convert_dataframe_to_float32(df_kept, feature_cols, cat_maps, fit_cats=True)
            X_chunks.append(X_b)
            y_chunks.append(y_b[keep_mask])

        del df, batch
        gc.collect()

    X_train = np.vstack(X_chunks)
    y_train = np.concatenate(y_chunks)
    del X_chunks, y_chunks
    gc.collect()

    col_medians = np.zeros(len(feature_cols), dtype=np.float32)
    for i in range(len(feature_cols)):
        col = X_train[:, i]
        finite = np.isfinite(col)
        med = float(np.median(col[finite])) if np.any(finite) else 0.0
        col_medians[i] = med
        col[~finite] = med

    return X_train, y_train, col_medians, cat_maps


def evaluate_streaming(clf, parquet_path: Path, feature_cols: list[str], col_medians: np.ndarray, cat_maps: dict):
    """Chấm điểm toàn bộ tập Val/Test theo từng lô 100.000 dòng."""
    pf = pq.ParquetFile(parquet_path)
    y_true_all, y_pred_all = [], []
    latency_ms = 0.0

    for batch in pf.iter_batches(batch_size=100_000, columns=[LABEL_COLUMN] + feature_cols, use_threads=False):
        df = batch.to_pandas()
        y_b = df[LABEL_COLUMN].astype(str).str.strip().map(LABEL_TO_INDEX).fillna(NORMAL_INDEX).to_numpy(dtype=np.int64)
        X_b = convert_dataframe_to_float32(df[feature_cols], feature_cols, cat_maps, fit_cats=False)

        for i in range(len(feature_cols)):
            col = X_b[:, i]
            finite = np.isfinite(col)
            col[~finite] = col_medians[i]

        if latency_ms == 0.0 and len(X_b) >= 1000:
            t0 = time.perf_counter()
            clf.predict(X_b[:1000])
            latency_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0

        preds = clf.predict(X_b)
        y_true_all.append(y_b)
        y_pred_all.append(preds)

        del df, batch, X_b
        gc.collect()

    return np.concatenate(y_true_all), np.concatenate(y_pred_all), latency_ms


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

    print("[*] Đang nạp tập Train (giữ 100% lớp tấn công + 10% lớp Normal)...", flush=True)
    t0 = time.time()
    X_train, y_train, col_medians, cat_maps = load_train_balanced(train_path, feature_cols, normal_keep_ratio=0.10)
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

    print("\n[*] Đang chọn mô hình tốt nhất trên toàn bộ tập Validation...", flush=True)
    best_model, best_params, best_train_sec, best_f1 = None, None, 0.0, -1.0
    for params, clf, elapsed in trained:
        yv_true, yv_pred, _ = evaluate_streaming(clf, val_path, feature_cols, col_medians, cat_maps)
        val_f1 = f1_score(yv_true, yv_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(yv_true, yv_pred)
        print(f"[+] {params} -> Val Accuracy: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model = clf
            best_params = params
            best_train_sec = elapsed

    del trained
    gc.collect()

    print("\n[*] Đang đánh giá mô hình tốt nhất trên toàn bộ tập Test...", flush=True)
    yt_true, yt_pred, latency_ms = evaluate_streaming(best_model, test_path, feature_cols, col_medians, cat_maps)
    metrics = save_evidence(
        yt_true, yt_pred, feature_cols, best_model.feature_importances_, best_train_sec, latency_ms, best_params
    )
    print("[+] Kết quả trên tập Test:", json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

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
