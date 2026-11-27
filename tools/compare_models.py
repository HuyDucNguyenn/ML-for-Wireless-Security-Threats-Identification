import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = ["random_forest", "lightgbm", "mlp"]

rows = []
for m in MODELS:
    metrics_file = PROJECT_ROOT / "models" / m / "evidence" / "metrics.json"
    if metrics_file.exists():
        rows.append(json.loads(metrics_file.read_text(encoding="utf-8")))

if not rows:
    print("Chưa tìm thấy file metrics.json nào trong models/*/evidence/")
else:
    df = pd.DataFrame(rows)
    print("\n=== BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH ===")
    print(df.to_string(index=False))
