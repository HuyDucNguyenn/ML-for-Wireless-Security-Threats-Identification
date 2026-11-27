import numpy as np
import pandas as pd


def convert_dataframe_to_float32(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_maps: dict,
    fit_cats: bool = False,
) -> np.ndarray:
    """Chuyển đổi DataFrame đặc trưng sang ma trận float32 (hỗ trợ số, hex 0x..., boolean, text)."""
    n_rows = len(df)
    n_cols = len(feature_cols)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

    for i, col_name in enumerate(feature_cols):
        s = df[col_name]
        if pd.api.types.is_bool_dtype(s):
            out[:, i] = s.to_numpy(dtype=np.float32)
            continue
        if pd.api.types.is_numeric_dtype(s):
            out[:, i] = s.to_numpy(dtype=np.float32, na_value=np.nan)
            continue

        num = pd.to_numeric(s, errors="coerce")
        rem_mask = s.notna() & num.isna()

        if rem_mask.any():
            rem = s[rem_mask].astype(str).str.strip()
            has_comma = rem.str.contains(",", regex=False)
            if has_comma.any():
                rem = rem.where(~has_comma, rem.str.split(",").str[0].str.strip())
                num_split = pd.to_numeric(rem, errors="coerce")
                valid_split = num_split.notna()
                if valid_split.any():
                    num.loc[rem[valid_split].index] = num_split[valid_split]

            # Chuyển chuỗi Hex (ví dụ: 0x000c -> 12.0)
            is_hex = rem.str.startswith(("0x", "0X"))
            if is_hex.any():
                hex_vals = rem[is_hex].apply(
                    lambda x: float(int(x, 16))
                    if len(x) > 2 and all(c in "0123456789abcdefABCDEF" for c in x[2:])
                    else np.nan
                )
                num.loc[rem[is_hex].index] = hex_vals

            # Xử lý True/False và chuỗi phân loại
            still_mask = s.notna() & num.isna()
            if still_mask.any():
                rem2 = s[still_mask].astype(str).str.strip()
                low = rem2.str.lower()
                num.loc[rem2[low == "true"].index] = 1.0
                num.loc[rem2[low == "false"].index] = 0.0

                cat_mask = s.notna() & num.isna()
                if cat_mask.any():
                    rem3 = s[cat_mask].astype(str).str.strip()
                    cmap = cat_maps.setdefault(col_name, {})
                    if fit_cats:
                        for v in rem3.unique():
                            if v and v.lower() not in ("nan", "none", "?") and v not in cmap:
                                cmap[v] = float(len(cmap) + 1)
                    num.loc[rem3.index] = rem3.map(cmap)

        out[:, i] = num.to_numpy(dtype=np.float32, na_value=np.nan)
    return out


class LiveFeatureProcessor:
    """Bộ tiền xử lý thời gian thực cho các gói tin đọc từ tshark."""

    def __init__(self, feature_columns: list[str], col_defaults: dict, category_maps: dict | None = None):
        self.feature_columns = feature_columns
        self.col_defaults = col_defaults
        self.category_maps = category_maps or {}

    def _parse_val(self, val: str, col_name: str) -> float:
        default_v = self.col_defaults.get(col_name, 0.0)
        if val is None:
            return default_v
        val = val.strip()
        if not val or val.lower() in ("nan", "none", "?"):
            return default_v
        if "," in val:
            val = val.split(",")[0].strip()
        if val.startswith(("0x", "0X")):
            try:
                return float(int(val, 16))
            except ValueError:
                return default_v
        low = val.lower()
        if low == "true":
            return 1.0
        if low == "false":
            return 0.0
        try:
            return float(val)
        except ValueError:
            cmap = self.category_maps.get(col_name, {})
            return float(cmap.get(val, default_v))

    def transform_batch(self, raw_rows: list[dict]) -> np.ndarray:
        n_rows = len(raw_rows)
        n_cols = len(self.feature_columns)
        X = np.empty((n_rows, n_cols), dtype=np.float32)
        for r_idx, row in enumerate(raw_rows):
            for c_idx, col_name in enumerate(self.feature_columns):
                if col_name in row:
                    X[r_idx, c_idx] = self._parse_val(row[col_name], col_name)
                else:
                    X[r_idx, c_idx] = self.col_defaults.get(col_name, 0.0)
        return X
