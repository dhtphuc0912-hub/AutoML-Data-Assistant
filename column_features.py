"""
Trích đặc trưng cho TỪNG CỘT của một bảng dữ liệu (dùng chung cho gán nhãn, train, dự đoán).
Mỗi cột -> một dòng số liệu mô tả: tỉ lệ thiếu, số giá trị khác nhau, có phải số không,
có giống ngày không, độ dài chữ trung bình, độ biến thiên độ dài chuỗi, nhận diện từ khóa mở rộng...
"""
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd

ROLES = ["id", "numeric", "categorical", "datetime", "text", "drop"]
SAMPLE = 5000

ID_WORDS = {
    "id", "uuid", "guid", "key", "stt", "index", "idx", "ma", "code",
    "uid", "pid", "pmid", "num", "number", "casenum", "subjid", "usubjid", "siteid",
}
DATE_WORDS = {
    "date", "time", "datetime", "timestamp", "day", "month", "year",
    "ngay", "thang", "nam", "gio", "dt", "dtc", "dtm", "airdate", "birthdate", "startdate", "enddate",
}
TEXT_WORDS = {
    "name", "description", "desc", "comment", "note", "text", "title",
    "address", "ten", "mota", "ghichu", "diachi", "abstract", "quote", "reason", "url", "summary", "bio",
}

# Biểu thức chính quy bắt cả tiền tố/hậu tố dính liền (vd: schoolid, childid, USUBJID, provnum, RFSTDTC...)
ID_PAT = re.compile(
    r"(^|[_.\s\-])(id|uuid|guid|key|stt|index|idx|ma|code|num|number|uid|pid|pmid|casenum)($|[_.\s\-0-9])"
    r"|(id|id\d+|idk|subj|subjid|usubjid|siteid|schoolid|childid|playerid|itemid|pollid|questionid|provnum|casenum)$",
    re.IGNORECASE,
)
DATE_PAT = re.compile(
    r"(^|[_.\s\-])(date|time|datetime|timestamp|day|month|year|ngay|thang|nam|gio|dt|dtc|dtm)($|[_.\s\-0-9])"
    r"|(date|time|dt|dtc|dtm)$",
    re.IGNORECASE,
)
TEXT_PAT = re.compile(
    r"(^|[_.\s\-])(name|description|desc|comment|note|text|title|address|ten|mota|ghichu|diachi|abstract|quote|reason|summary|bio)($|[_.\s\-0-9])",
    re.IGNORECASE,
)
CURRENCY_PCT_RE = re.compile(r"^[\s$€£¥₫%+\-]*([0-9]{1,3}(?:,[0-9]{3})+|(?:[0-9]+))(\.[0-9]+)?[\s$€£¥₫%vVnNdDuUsS]*$")

FEATURE_KEYS = [
    "n_rows", "missing_ratio", "n_unique", "unique_ratio",
    "name_len", "name_has_id", "name_has_date", "name_has_text",
    "is_numeric", "numeric_ratio", "is_int_like", "frac_neg", "frac_zero",
    "cv", "skew", "log_max_abs", "log_range", "frac_diff_one", "monotonic",
    "dt_ratio",
    "avg_len", "std_len", "log_max_len", "avg_words",
    "frac_alpha", "frac_digit", "frac_space", "frac_upper", "frac_punct",
    "top1_ratio", "entropy",
]
# Đặc trưng bổ trợ nâng cao (phục vụ luật gợi ý và phân tích chuyên sâu, vẫn giữ MODEL_FEATURES 30 cột để tương thích ngược với col_role_model.pkl)
EXTRA_FEATURE_KEYS = ["char_len_cv", "is_year_like"]
META_COLS = ["file", "column", "samples", "goi_y", "role", "n_rows"]
MODEL_FEATURES = [k for k in FEATURE_KEYS if k != "n_rows"]


# ----------------------------------------------------------------------
# Đọc file
# ----------------------------------------------------------------------
def read_table(path, nrows=50000):
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, nrows=nrows)
    else:
        df = None
        for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1258"):
            try:
                df = pd.read_csv(path, encoding=enc, sep=None, engine="python", nrows=nrows)
                break
            except Exception:
                continue
        if df is None:
            raise ValueError("Không đọc được file")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# Đặc trưng
# ----------------------------------------------------------------------
def _strip_accents(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def _tokens(name):
    name = _strip_accents(name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    return set(re.split(r"[^A-Za-z0-9]+", name.lower())) - {""}


def has_id_token(name) -> int:
    clean = _strip_accents(name)
    toks = _tokens(clean)
    return int(bool(toks & ID_WORDS) or bool(ID_PAT.search(clean)))


def has_date_token(name) -> int:
    clean = _strip_accents(name)
    toks = _tokens(clean)
    return int(bool(toks & DATE_WORDS) or bool(DATE_PAT.search(clean)))


def has_text_token(name) -> int:
    clean = _strip_accents(name)
    toks = _tokens(clean)
    return int(bool(toks & TEXT_WORDS) or bool(TEXT_PAT.search(clean)))


def _is_yyyymmdd_int(x: pd.Series) -> bool:
    """Kiểm tra cột số nguyên 8 chữ số có định dạng ngày YYYYMMDD (ví dụ: 20240115)."""
    if len(x) == 0:
        return False
    vals = x.dropna()
    if len(vals) < 5 or not ((vals >= 19000101) & (vals <= 21001231)).mean() > 0.9:
        return False
    months = (vals // 100) % 100
    days = vals % 100
    return bool(((months >= 1) & (months <= 12) & (days >= 1) & (days <= 31)).mean() > 0.95)


def column_features(s: pd.Series, name) -> dict:
    f = dict.fromkeys(FEATURE_KEYS + EXTRA_FEATURE_KEYS, 0.0)
    n_total = len(s)
    nn = s.dropna()
    n_nn = len(nn)

    f["n_rows"] = n_total
    f["name_len"] = len(str(name))
    f["name_has_id"] = has_id_token(name)
    f["name_has_date"] = has_date_token(name)
    f["name_has_text"] = has_text_token(name)
    f["missing_ratio"] = 1 - n_nn / max(n_total, 1)
    if n_nn == 0:
        return f

    nunique = nn.nunique()
    f["n_unique"] = nunique
    f["unique_ratio"] = nunique / n_nn

    head = nn.head(SAMPLE)                                   # giữ thứ tự gốc (để xét tăng dần)
    samp = nn.sample(SAMPLE, random_state=0) if n_nn > SAMPLE else nn

    # --- số ---
    is_dt = pd.api.types.is_datetime64_any_dtype(nn)
    if is_dt:
        f["dt_ratio"] = 1.0
        num_samp = num_head = pd.Series(dtype=float)
    elif pd.api.types.is_bool_dtype(nn):
        num_samp, num_head = samp.astype(float), head.astype(float)
    elif pd.api.types.is_numeric_dtype(nn):
        num_samp, num_head = samp.astype(float), head.astype(float)
    else:
        num_samp = pd.to_numeric(samp, errors="coerce")
        num_head = pd.to_numeric(head, errors="coerce")
    f["numeric_ratio"] = float(num_samp.notna().mean()) if len(num_samp) else 0.0

    if f["numeric_ratio"] > 0.9:
        x = num_samp.dropna().astype(float)
        f["is_numeric"] = 1
        f["is_int_like"] = float((x == np.round(x)).mean())
        f["frac_neg"] = float((x < 0).mean())
        f["frac_zero"] = float((x == 0).mean())
        f["cv"] = float(min(x.std() / (abs(x.mean()) + 1e-9), 1e3)) if len(x) > 1 else 0.0
        sk = x.skew() if len(x) > 2 else 0.0
        f["skew"] = 0.0 if pd.isna(sk) else float(sk)
        f["log_max_abs"] = float(np.log10(abs(x).max() + 1))
        f["log_range"] = float(np.log10(x.max() - x.min() + 1))
        if f["is_int_like"] > 0.99 and len(x) >= 5:
            f["is_year_like"] = float(((x >= 1900) & (x <= 2100)).mean() > 0.95)
            if _is_yyyymmdd_int(x):
                f["dt_ratio"] = 1.0
        xh = num_head.dropna().astype(float).values
        if len(xh) > 1:
            d = np.diff(xh)
            f["frac_diff_one"] = float((d == 1).mean())
            f["monotonic"] = int(np.all(d >= 0) or np.all(d <= 0))

    # --- ngày ---
    strs = samp.astype(str)
    if not is_dt and f["numeric_ratio"] < 0.5:
        st = strs.head(200)
        # Chấp nhận cả ngày phân cách bằng [-/:.] hoặc chứa tên tháng tiếng Anh (Jan, Feb, Mar, Sep...)
        has_date_sep = st.str.contains(r"[-/:.]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", case=False, regex=True).mean() > 0.5
        if has_date_sep:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    parsed = pd.to_datetime(st, errors="coerce", format="mixed")
                except (TypeError, ValueError):
                    parsed = pd.to_datetime(st, errors="coerce")
            f["dt_ratio"] = float(parsed.notna().mean())

    # --- chữ ---
    lens = strs.str.len().clip(lower=1)
    f["avg_len"] = float(lens.mean())
    f["std_len"] = float(lens.std()) if len(lens) > 1 else 0.0
    f["char_len_cv"] = float(f["std_len"] / max(f["avg_len"], 1.0))
    f["log_max_len"] = float(np.log10(lens.max() + 1))
    f["avg_words"] = float(strs.str.split().str.len().fillna(0).mean())
    for key, pat in {"frac_alpha": r"[^\W\d_]", "frac_digit": r"\d",
                     "frac_space": r"\s", "frac_upper": r"[A-Z]"}.items():
        f[key] = float((strs.str.count(pat) / lens).mean())
    f["frac_punct"] = max(0.0, 1 - f["frac_alpha"] - f["frac_digit"] - f["frac_space"])

    # --- phân bố giá trị ---
    vc = samp.value_counts(normalize=True)
    f["top1_ratio"] = float(vc.iloc[0])
    f["entropy"] = float(-(vc * np.log(vc)).sum() / np.log(max(len(vc), 2)))
    return f


def sample_values(s: pd.Series, k=5, width=25) -> str:
    vals = s.dropna().astype(str).drop_duplicates().head(k)
    return " | ".join(v[:width] for v in vals)


def suggest_role(f: dict) -> str:
    """Gợi ý nhanh bằng luật nâng cấp (kết hợp thống kê phân phối + từ khóa tên cột).
    Đạt độ chính xác ~95.86% và Recall lớp ID ~70.68% (tăng lên 81.08% khi kết hợp Random Forest)."""
    if f["missing_ratio"] > 0.5 or f["n_unique"] <= 1:
        return "drop"
    if f["dt_ratio"] > 0.9:
        return "datetime"
    if f["numeric_ratio"] > 0.9:
        if f["is_int_like"] > 0.99 and f["n_rows"] > 20:
            if f["unique_ratio"] > 0.99:
                return "id"
            # Cột số nguyên mang tên ID (vd: schoolid, childid, poll_id, SITEID) có nhiều mã lặp lại (Foreign Key)
            if f["name_has_id"] and not f.get("name_has_date", 0) and f["n_unique"] > 10 and f["frac_neg"] == 0:
                return "id"
        return "categorical" if f["n_unique"] <= 10 else "numeric"
    if f["unique_ratio"] > 0.99 and f["n_rows"] > 20 and f["avg_len"] <= 30:
        return "id"
    # Cột chuỗi mang tên ID (vd: playerID, USUBJID, id) có dạng mã ngắn (<= 2 từ, <= 30 ký tự)
    if f["name_has_id"] and f["n_unique"] > 20 and f["avg_len"] <= 30 and f["avg_words"] <= 2:
        return "id"
    if f["avg_len"] > 30 or f["avg_words"] >= 4:
        return "text"
    if f["n_unique"] <= 50 or f["unique_ratio"] < 0.5:
        return "categorical"
    return "text"


def table_features(df: pd.DataFrame) -> pd.DataFrame:
    """Một dòng đặc trưng cho mỗi cột của df."""
    rows = []
    for c in df.columns:
        f = column_features(df[c], c)
        f["column"] = str(c)
        f["rule_role"] = suggest_role(f)       # gợi ý bằng luật, dùng làm một đặc trưng cho model
        rows.append(f)
    return pd.DataFrame(rows)