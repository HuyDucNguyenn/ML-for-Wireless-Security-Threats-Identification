import os
from pathlib import Path

SEED = 42

LABELS = [
    "Normal", "Deauth", "Disas", "(Re)Assoc", "RogueAP", "Krack", "Kr00k",
    "SSH", "Botnet", "Malware", "SQL_Injection", "SSDP", "Evil_Twin",
    "Website_spoofing",
]
LABEL_TO_INDEX = {name: idx for idx, name in enumerate(LABELS)}
INDEX_TO_LABEL = {idx: name for idx, name in enumerate(LABELS)}
NORMAL_INDEX = LABEL_TO_INDEX["Normal"]

LABEL_COLUMN = "Label"

# Loại bỏ địa chỉ MAC/IP và metadata thời gian để model tổng quát hóa khi bắt gói thật
DROP_COLUMNS = [
    "wlan.sa", "wlan.ta", "wlan.ra", "wlan.da", "wlan.bssid", "wlan.ssid",
    "ip.src", "ip.dst", "frame.time_epoch", "frame.number",
    "wlan_radio.channel", "wlan_radio.frequency", "source_file",
]


def find_dataset_dir() -> Path:
    if "AWID3_DATA" in os.environ:
        return Path(os.environ["AWID3_DATA"])
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        found = next(kaggle_input.rglob("train.parquet"), None)
        if found:
            return found.parent
    return Path("data")
