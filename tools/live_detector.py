import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.feature_pipeline import LiveFeatureProcessor
from tools.sniffer import WirelessSniffer


def main():
    parser = argparse.ArgumentParser(description="Real-time Wireless Attack Detector (Atheros AR9271)")
    parser.add_argument("-i", "--iface", default="wlan0", help="Tên card Wi-Fi ở chế độ Monitor Mode (mặc định: wlan0)")
    parser.add_argument(
        "-m", "--model",
        default="random_forest",
        choices=["random_forest", "lightgbm", "mlp"],
        help="Chọn model muốn chạy nhận diện (mặc định: random_forest)",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=20, help="Số gói tin gom mỗi lần dự đoán")
    parser.add_argument("-t", "--threshold", type=float, default=0.55, help="Ngưỡng độ tin cậy báo động (0.0 - 1.0)")
    args = parser.parse_args()

    artifacts_dir = PROJECT_ROOT / "models" / args.model / "artifacts"
    meta_path = artifacts_dir / "metadata.json"
    if not meta_path.exists():
        print(f"[ERROR] Chưa có model tại {artifacts_dir}. Hãy copy model.joblib và metadata.json vào trước.")
        sys.exit(1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(artifacts_dir / meta["model_file"])

    processor = LiveFeatureProcessor(
        meta["feature_columns"],
        meta.get("col_defaults", {}),
        meta.get("category_maps", {}),
    )
    sniffer = WirelessSniffer(args.iface, meta["feature_columns"])
    label_map = meta["label_mapping"]
    log_path = PROJECT_ROOT / "alerts.log"

    print("=" * 68)
    print(f"[+] ĐANG GIÁM SÁT WI-FI | MODEL: {args.model.upper()} | CARD: {args.iface}")
    print("[+] Nhấn Ctrl + C để dừng.")
    print("=" * 68)

    batch = []
    total_pkts = 0
    total_alerts = 0

    try:
        for pkt in sniffer.stream_packets():
            batch.append(pkt)
            if len(batch) < args.batch_size:
                continue

            X = processor.transform_batch(batch)
            preds = model.predict(X)
            probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None

            total_pkts += len(batch)
            detected = {}

            for idx, cls_id in enumerate(preds):
                name = label_map.get(str(cls_id), str(cls_id))
                conf = float(np.max(probs[idx])) if probs is not None else 1.0
                if name != "Normal" and conf >= args.threshold:
                    detected[name] = detected.get(name, 0) + 1
                    total_alerts += 1

            now = datetime.now().strftime("%H:%M:%S")
            if detected:
                for atk, cnt in detected.items():
                    msg = f"[{now}] [CẢNH BÁO TẤN CÔNG] Loại: {atk} | Số gói bắt được: {cnt}/{len(batch)}"
                    print(f"\033[91m{msg}\033[0m")
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")
            else:
                print(f"[{now}] Bình thường (Normal) | Đã quét: {total_pkts} gói | Cảnh báo: {total_alerts}", end="\r")

            batch.clear()
    except KeyboardInterrupt:
        print(f"\n[*] Đã dừng giám sát. Tổng gói: {total_pkts} | Tổng cảnh báo: {total_alerts}")


if __name__ == "__main__":
    main()
