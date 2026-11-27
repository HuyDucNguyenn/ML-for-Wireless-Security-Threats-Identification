import subprocess


def get_valid_tshark_fields(requested_fields: list[str]) -> list[str]:
    output = subprocess.check_output(["tshark", "-G", "fields"], stderr=subprocess.DEVNULL, text=True)
    supported = set()
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[0] == "F":
            supported.add(parts[2].strip())
    return [f for f in requested_fields if f in supported]


class WirelessSniffer:
    def __init__(self, interface: str, feature_columns: list[str]):
        self.interface = interface
        self.valid_fields = get_valid_tshark_fields(feature_columns)
        if not self.valid_fields:
            raise RuntimeError("Không tìm thấy trường tshark hợp lệ nào khớp với metadata.json!")
        print(f"[*] Tshark trích xuất {len(self.valid_fields)}/{len(feature_columns)} trường từ card {self.interface}")

    def stream_packets(self):
        cmd = [
            "tshark",
            "-i", self.interface,
            "-l",
            "-n",
            "-T", "fields",
            "-E", "separator=|",
            "-E", "occurrence=f",
        ]
        for field in self.valid_fields:
            cmd.extend(["-e", field])

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                vals = line.rstrip("\r\n").split("|")
                if len(vals) == len(self.valid_fields):
                    yield dict(zip(self.valid_fields, vals))
        finally:
            proc.terminate()
