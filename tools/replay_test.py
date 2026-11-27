import argparse, csv, json, sys, time
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.feature_pipeline import LiveFeatureProcessor

parser = argparse.ArgumentParser()
parser.add_argument("-f", "--file", default="shared/test_sample.csv")
parser.add_argument("-m", "--model", default="random_forest")
parser.add_argument("-d", "--delay", type=float, default=0.02, help="Độ trễ hiển thị mỗi gói (giây)")
args = parser.parse_args()

art_dir = ROOT / "models" / args.model / "artifacts"
meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
clf = joblib.load(art_dir / meta["model_file"])
proc = LiveFeatureProcessor(meta["feature_columns"], meta.get("col_defaults", {}), meta.get("category_maps", {}))
idx_to_label = {int(k): v for k, v in meta["label_mapping"].items()}
log_path = ROOT / "alerts.log"

with open(args.file, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

total = len(rows)
print("=" * 72)
print(f"[+] QUÉT TUẦN TỰ TỪNG GÓI TIN | MODEL: {args.model.upper()} | TỔNG: {total} GÓI")
print("=" * 72)

X = proc.transform_batch(rows)
preds = clf.predict(X)
probs = clf.predict_proba(X) if hasattr(clf, "predict_proba") else None

normal_cnt, attack_cnt = 0, 0
for idx, cls_id in enumerate(preds, start=1):
    pred_label = idx_to_label[int(cls_id)]
    conf = float(np.max(probs[idx - 1])) * 100 if probs is not None else 100.0
    now = datetime.now().strftime("%H:%M:%S")

    if pred_label == "Normal":
        normal_cnt += 1
        print(f"\033[92m[{now}] [Gói {idx:03d}/{total}] Bình thường (Normal) | Độ tin cậy: {conf:.1f}%\033[0m")
    else:
        attack_cnt += 1
        msg = f"[{now}] [Gói {idx:03d}/{total}] [PHÁT HIỆN TẤN CÔNG] Loại: {pred_label} | Độ tin cậy: {conf:.1f}%"
        print(f"\033[91m{msg}\033[0m")
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    if args.delay > 0:
        time.sleep(args.delay)

print("=" * 72)
print(f"[*] Hoàn tất quét {total} gói: {normal_cnt} gói Bình thường | {attack_cnt} gói Tấn công")
