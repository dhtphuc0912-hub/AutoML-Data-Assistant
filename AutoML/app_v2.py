"""
AutoML Data Assistant - Hệ thống tự động tiền xử lý, trực quan hóa và phân tích Insights bằng AI

Luồng kiến trúc nâng cấp (Role-first Preprocessing + Draco Visualization + Gemini Chart Insights):
1. Làm sạch sơ bộ: chuẩn hóa Unicode/khoảng trắng, tách số từ chuỗi tiền tệ/phần trăm ($1,200, 85%...),
   đổi ký hiệu thiếu (-1, ?, N/A, 9999...) thành ô trống (NaN).
2. Phân loại vai trò cột (AI Random Forest + Luật + Thuật toán lồng refine_roles) NGAY TRƯỚC khi điền khuyết
   và cắt nhiễu, giúp bảo toàn chính xác tỷ lệ thiếu (missing_ratio) để nhận diện cột 'drop' và bảo vệ cột 'id'.
3. Tiền xử lý chuyên biệt theo đúng vai trò từng cột:
   - numeric: giới hạn nhiễu ngoại lai theo IQR và điền khuyết bằng trung vị / trung bình / mode.
   - categorical: gom biến thể nhãn (bảo toàn ký tự toán học/đặc thù như A+, A-, C++, C#) và điền mode.
   - id / text: bảo vệ nguyên vẹn mã định danh và văn bản, không cắt IQR, không điền khuyết giả tạo.
   - datetime: chuẩn hóa ngày giờ, không cắt IQR.
   - GIỮ LẠI TẤT CẢ CÁC CỘT; xóa dòng trùng lặp sau chuẩn hóa và đánh giá chất lượng từng cột.
4. Trực quan hóa & AI Insights: dùng kết quả phân loại cột để loại cột 'drop'/'id'/'text', gợi ý biểu đồ
   bằng Draco 2 + matplotlib (giao diện Cam - Trắng) và gọi Gemini API phân tích chuyên sâu từng biểu đồ.

Chạy:  streamlit run app_v2.py
"""
import hashlib
import io
import os
import re
import sys
import unicodedata
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

try:                                   # Draco nhúng toàn bộ dữ liệu vào biểu đồ Altair, nên bỏ giới hạn 5000 dòng mặc định
    import altair as alt
    alt.data_transformers.disable_max_rows()
except ImportError:
    alt = None

# Bảng màu chủ đạo Cam - Nền trắng hiện đại
PRIMARY = "#F97316"
PALETTE = ["#F97316", "#3B82F6", "#10B981", "#8B5CF6", "#F59E0B", "#64748B", "#EF4444", "#06B6D4"]


def apply_mpl_style():
    """Style chung cho mọi biểu đồ matplotlib (nền trắng, lưới nhạt, bỏ khung trên/phải, màu cam chủ đạo)."""
    from cycler import cycler
    for name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(name)
            break
        except OSError:
            continue
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "grid.color": "#F3F4F6", "grid.alpha": 1.0, "figure.dpi": 110,
        "axes.prop_cycle": cycler(color=PALETTE),
    })


apply_mpl_style()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

st.set_page_config(page_title="AutoML Data Assistant", layout="wide")

# CSS tùy chỉnh giao diện tông Cam - Trắng
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #1F2937;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFF7ED !important;
        border-right: 1px solid #FFEDD5;
    }
    button[kind="primary"] {
        background-color: #F97316 !important;
        border-color: #EA580C !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover {
        background-color: #EA580C !important;
        border-color: #C2410C !important;
    }
    div[data-testid="stMetric"] {
        background-color: #FFF7ED;
        padding: 12px 16px;
        border-radius: 10px;
        border-left: 4px solid #F97316;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #EA580C !important;
        border-bottom-color: #F97316 !important;
        font-weight: 600 !important;
    }
    .ai-insight-box {
        background-color: #FFF7ED;
        border-left: 4px solid #F97316;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 8px;
        margin-bottom: 18px;
        color: #1F2937;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MISSING_DROP = 0.5      # ngưỡng cảnh báo/bỏ cột thiếu quá 50%
CLS, REG = "Phân loại", "Hồi quy"
MODEL_PATH = os.path.join(HERE, "col_role_model")  # model vai trò cột (không gồm .pkl)
AI_MODE, RULE_MODE = "AI (model vai trò cột đã train)", "Luật cố định (kết hợp từ khóa & thống kê)"
ROLE_VI = {
    "id": "Mã định danh (ID)", "numeric": "Số liên tục", "categorical": "Phân loại",
    "datetime": "Ngày giờ", "text": "Văn bản", "drop": "Nên bỏ",
}
VI_TO_ROLE = {v: k for k, v in ROLE_VI.items()}
VIZ_ROLES = {}   # {tên cột: vai trò} sau khi tiền xử lý, dùng để chọn cột cho từng loại biểu đồ
PIE_MAX = 5      # quy ước: biểu đồ tròn/donut chỉ dùng khi có tối đa 5 hạng mục
ROLE_VI_SHORT = {"numeric": "số liên tục", "categorical": "phân loại", "datetime": "ngày giờ"}


# ----------------------------------------------------------------------
# Đọc dữ liệu
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_file(file_bytes: bytes, name: str) -> pd.DataFrame:
    buf = io.BytesIO(file_bytes)
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf)
    else:
        df = None
        for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1258"):
            try:
                buf.seek(0)
                df = pd.read_csv(buf, encoding=enc, sep=None, engine="python")
                break
            except Exception:
                continue
        if df is None:
            raise ValueError("Không đọc được file. Hãy kiểm tra định dạng CSV.")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# Làm sạch tự động & Nhận diện vai trò cột
# ----------------------------------------------------------------------
def is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def looks_like_datetime(s: pd.Series) -> bool:
    if not is_text(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty:
        return False
    has_sep = sample.str.contains(r"[-/:.]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", case=False, regex=True).mean() > 0.8
    if not has_sep:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() > 0.9


MISSING_TOKENS = "-1, ?, N/A, NA, null, none, nan, -"
IMPUTE_VI = {"median": "trung vị", "mean": "trung bình", "mode": "giá trị phổ biến nhất"}
_NUM_RE = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")
_CURRENCY_STRIP_RE = re.compile(r"^(?:[$€£¥₫]|vn[dđ]|usd)\s*|\s*(?:[$€£¥₫%]|vn[dđ]|usd)$", re.IGNORECASE)
_PLACEHOLDER_TEXT = {
    "-", "--", "---", "?", "??", "???", "n/a", "na", "n.a.", "#n/a", "nan", "null", "none", "nil", "missing",
    "unknown", "undefined", "tbd", "không rõ", "khong ro", "chưa có", "chua co", "không có", "khong co", "\n",
}
DEFAULT_QOPTS = dict(
    fix_missing=True, tokens=tuple(t.strip() for t in MISSING_TOKENS.split(",")), auto_missing=True, auto_values=None,
    impute="median", normalize_text=True, outliers=True, iqr_k=3.0, dedup=True, use_ai=True, role_overrides=None,
)


def parse_tokens(text):
    return tuple(t.strip() for t in str(text).split(",") if t.strip())


def _is_num_col(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _clean_text_value(v):
    """Bỏ ký tự điều khiển, khoảng trắng thừa; chuẩn hóa Unicode."""
    if not isinstance(v, str):
        return v
    v = unicodedata.normalize("NFC", v)
    v = re.sub(r"[\x00-\x1f\x7f\u200b\ufeff]", " ", v)
    return re.sub(r"\s+", " ", v).strip()


def sentinel_mask(s, tokens, allow_numeric=True):
    """Ô mang giá trị đánh dấu 'thiếu' (ví dụ -1, ?, N/A) hoặc ô chữ trống."""
    toks = {str(t).strip().lower() for t in tokens}
    if _is_num_col(s):
        m = pd.Series(False, index=s.index)
        if not allow_numeric:
            return m
        nums = set()
        for t in toks:
            try:
                nums.add(float(t))
            except ValueError:
                pass
        valid = s.dropna()
        for v in nums:
            if v < 0 and not (len(valid) and valid.min() == v and valid.nunique() > 2
                              and (valid[valid != v] >= 0).all()):
                continue
            m = m | (s == v)
        return m.fillna(False).astype(bool)
    if is_text(s):
        t = s.astype("string").str.strip().str.lower()
        return (t.isin(list(toks)) | (t == "")).fillna(False).astype(bool)
    return pd.Series(False, index=s.index)


def _strip_currency_pct(s_str: pd.Series) -> pd.Series:
    """Bóc tách ký hiệu tiền tệ ($ , ₫, VNĐ, USD) và phần trăm (%) ở đầu/cuối chuỗi số."""
    return s_str.str.replace(_CURRENCY_STRIP_RE, "", regex=True).str.strip()


def to_numeric_if_possible(s):
    """Cột chữ nhưng thực chất là số (vd ' 12 ', '1,234', '$1,250.50', '85.5%') thì chuyển sang số.
    Bảo vệ các mã định danh có số 0 đứng đầu (vd '007', '0123'). Trả về (cột mới, đã chuyển?, số ô lỗi)."""
    raw_vals = s.dropna().astype(str).str.strip()
    raw_vals = raw_vals[raw_vals != ""]
    if len(raw_vals) < 5:
        return s, False, 0
    vals = _strip_currency_pct(raw_vals)
    if vals.map(lambda v: bool(_NUM_RE.match(v))).mean() < 0.95:
        return s, False, 0
    if vals.str.match(r"^[+-]?0\d").any():
        return s, False, 0
    cleaned_all = _strip_currency_pct(s.astype(str).str.strip()).str.replace(",", "", regex=False)
    conv = pd.to_numeric(cleaned_all, errors="coerce").astype(float)
    bad = int((s.notna() & (s.astype(str).str.strip() != "") & conv.isna()).sum())
    return conv, True, bad


def _norm_cat_key(v) -> str:
    """Tạo khóa gom nhóm biến thể nhãn nhưng BẢO TOÀN các ký hiệu mang ngữ nghĩa (+, -, #, <, >, %, &).
    Tránh gộp nhầm 'C++', 'C#' với 'C', hoặc nhóm máu 'A+' với 'A-'."""
    s = unicodedata.normalize("NFC", str(v)).casefold().strip()
    if re.fullmatch(r"[\W_]+", s):
        return s
    s = re.sub(r"(?<=\w)[\-\._]+(?=\w)", "", s)
    s = re.sub(r"[\s_]+", "", s)
    return s


def merge_variants(s):
    """Gom các biến thể cùng nghĩa (khác hoa/thường, dấu cách, dấu gạch nối) về dạng xuất hiện nhiều nhất.
    Trả về (cột mới, số ô đổi, số nhóm biến thể)."""
    vc = s.dropna().value_counts()
    if vc.empty:
        return s, 0, 0
    keys = pd.Series({v: _norm_cat_key(v) for v in vc.index})
    mapping, groups = {}, 0
    for k, grp in keys.groupby(keys):
        if k and len(grp) > 1:
            groups += 1
            canon = max(grp.index, key=lambda v: vc[v])
            mapping.update({v: canon for v in grp.index if v != canon})
    if not mapping:
        return s, 0, 0
    return s.map(lambda v: mapping.get(v, v)), int(s.isin(list(mapping)).sum()), groups


def clip_iqr(x, k):
    """Giới hạn giá trị về [Q1 - k*IQR, Q3 + k*IQR]. Trả về (cột mới, số ô bị giới hạn, (thấp, cao))."""
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return x, 0, None
    lo, hi = float(q1 - k * iqr), float(q3 + k * iqr)
    return x.clip(lo, hi), int(((x < lo) | (x > hi)).sum()), (lo, hi)


def _char_class(v):
    t = str(v).strip()
    if re.fullmatch(r"[+-]?\d+([.,]\d+)?", t):
        return "num"
    if re.fullmatch(r"[\W_]+", t):
        return "sym"
    return "alpha" if re.search(r"[^\W\d_]", t) else "other"


def _numeric_sentinel_candidates(v):
    """Các giá trị số 'có vẻ là mã thiếu' trong một cột số (v: Series số, không có NaN). Trả về [(giá trị, lý do)]."""
    out = []
    if len(v) < 10 or v.nunique() <= 2:
        return out
    lo, hi = v.min(), v.max()
    if lo < 0 and float(lo).is_integer() and re.fullmatch(r"-(1|9+)", str(int(lo))) and (v[v != lo] >= 0).all():
        out.append((lo, "số âm kiểu mã (-1, -99...) trong cột chỉ còn lại giá trị không âm"))
    if hi > 0 and float(hi).is_integer() and re.fullmatch(r"9{2,}", str(int(hi))):
        rest = v[v != hi]
        if len(rest) >= 5:
            q1, q3 = rest.quantile(0.25), rest.quantile(0.75)
            if hi > q3 + 3 * max(q3 - q1, 1e-9):
                out.append((hi, "giá trị kiểu 99, 999, 9999... nằm tách xa phần còn lại"))
    return out


def detect_disguised_missing(df, target=None, task=None):
    """Tự tìm các giá trị 'ngụy trang' là dữ liệu thiếu (ví dụ -1, 9999, '?', 'N/A') mà không cần biết trước."""
    found, seen = [], set()

    def add(c, val, n, reason):
        if (c, str(val)) not in seen:
            seen.add((c, str(val)))
            found.append(dict(col=c, value=val, n=int(n), reason=reason))

    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        if len(nn) < 10:
            continue
        if _is_num_col(s):
            if c == target and task != REG:
                continue
            v = nn.astype(float)
            vc = v.value_counts()
            for val, why in _numeric_sentinel_candidates(v):
                add(c, int(val) if float(val).is_integer() else val, vc[val], why)
        elif is_text(s):
            vals = nn.map(_clean_text_value).astype(str)
            vc = vals.value_counts()
            cls = pd.Series({v: _char_class(v) for v in vc.index})
            alpha_share = float(vc[cls[cls == "alpha"].index].sum()) / max(int(vc.sum()), 1)
            for val, cnt in vc.items():
                low = val.strip().lower()
                if low in _PLACEHOLDER_TEXT:
                    add(c, val, cnt, "từ/ký hiệu thường dùng thay cho 'không có dữ liệu'")
                elif alpha_share >= 0.7 and cls[val] in ("num", "sym"):
                    add(c, val, cnt, "cột chủ yếu là chữ nhưng giá trị này chỉ là số/ký hiệu")
                elif len(low) >= 4 and re.fullmatch(r"(.)\1{3,}", low) and vc.size > 5:
                    add(c, val, cnt, "chuỗi lặp một ký tự (0000, 1111, xxxx...) trong cột đa dạng giá trị")
    return found


def _value_mask(s, values):
    """Ô có giá trị nằm trong danh sách values (so sánh số với số, chữ với chữ)."""
    if _is_num_col(s):
        nums = []
        for v in values:
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                pass
        return s.isin(nums)
    if is_text(s):
        return s.astype("string").str.strip().isin([str(v).strip() for v in values]).fillna(False).astype(bool)
    return pd.Series(False, index=s.index)


@st.cache_data(show_spinner=False)
def auto_detect(df, target, task):
    return detect_disguised_missing(df, target, task)


ID_MIN_ROWS = 10


def refine_roles(df, roles, target=None, overrides=None):
    """THUẬT TOÁN LỒNG chạy ngay sau khi phân loại cột:
    1) Cột được phân loại là 'categorical' mà KHÔNG có giá trị nào trùng lặp (mỗi giá trị chỉ xuất hiện một lần)
       thì thực chất là mã định danh, nên đổi vai trò thành 'id'.
    2) Áp dụng ghi đè thủ công (overrides) nếu người dùng chỉ định."""
    roles = roles.copy()
    roles["dieu_chinh"] = ""
    overrides = dict(overrides or {})
    for i in roles.index:
        c = roles.at[i, "column"]
        if c in overrides and overrides[c] != roles.at[i, "role"]:
            old_r = roles.at[i, "role"]
            roles.at[i, "role"] = overrides[c]
            roles.at[i, "confidence"] = 1.0
            roles.at[i, "dieu_chinh"] = f"{old_r} → {overrides[c]} (người dùng chọn)"
            continue
        if roles.at[i, "role"] != "categorical" or c == target or c not in df.columns:
            continue
        key = df[c].dropna().astype(str).str.strip().str.casefold()
        if len(key) >= ID_MIN_ROWS and not key.duplicated().any():
            roles.at[i, "role"] = "id"
            roles.at[i, "confidence"] = np.nan
            roles.at[i, "dieu_chinh"] = "categorical → id (không có giá trị trùng lặp)"
    return roles


def classify_columns(df, use_ai=True, target=None, overrides=None):
    """Phân loại vai trò từng cột: model AI nếu dùng được, nếu không thì dùng luật; sau đó chạy thuật toán lồng
    refine_roles (categorical không trùng lặp → id và áp dụng overrides). Trả về (bảng vai trò, nguồn)."""
    roles, src = None, "luật"
    if use_ai:
        try:
            from predict_roles import predict_roles

            roles, src = predict_roles(df, MODEL_PATH), "AI"
        except Exception:
            roles = None
    if roles is None:
        from column_features import table_features

        tf = table_features(df)
        roles = pd.DataFrame({"column": tf["column"].values, "role": tf["rule_role"].values,
                              "confidence": np.nan, "rule_role": tf["rule_role"].values})
        src = "luật"
    return refine_roles(df, roles, target, overrides=overrides), src


def preprocess_data(df, target, task, opts=None):
    """Luồng tiền xử lý nâng cấp (Role-first Architecture):
    (1) Chuẩn hóa chữ, chuyển chữ số/tiền tệ sang số, đổi ký hiệu thiếu (-1, ?...) thành NaN.
    (2) PHÂN LOẠI VAI TRÒ CỘT ngay trên dữ liệu đã mở khóa mã thiếu (trước khi điền khuyết), giúp nhận diện chính xác
        cột 'drop' (thiếu > 50%), cột 'id', 'numeric', 'categorical', 'datetime', 'text'.
    (3) Xử lý chuyên biệt theo đúng vai trò từng cột:
        - categorical: gom biến thể nhãn (bảo toàn A+, A-, C++, C#).
        - numeric: giới hạn nhiễu ngoại lai theo IQR (tuyệt đối không cắt vào cột id hay categorical).
        - xóa dòng trùng lặp sau chuẩn hóa, xóa dòng thiếu target.
        - điền khuyết theo đúng vai trò (numeric dùng median/mean/mode; categorical dùng mode; id/text/drop không điền giả tạo).
    Trả về (df sạch, nhật ký, thống kê)."""
    opts = {**DEFAULT_QOPTS, **(opts or {})}
    df = df.copy()
    log, detail = [], {}
    stats = dict(rows_before=len(df), cols_before=df.shape[1], nan_before=int(df.isna().sum().sum()),
                 dup_before=int(df.duplicated().sum()), sentinel=0, text_fixed=0, variant_cells=0, variant_groups=0,
                 bad_numeric=0, outliers=0, dup_after_norm=0, dup_removed=0, filled=0, target_rows_dropped=0,
                 unfilled={}, bounds={}, tokens=tuple(opts["tokens"]), detail=detail, roles_view=None, role_src="luật")
    for c, n in df.isna().sum().items():
        detail[c] = dict(nan=int(n), sentinel=0, text=0, variants=0, outliers=0, filled=0)
    int_like = {c for c in df.columns if pd.api.types.is_integer_dtype(df[c])}

    # ---- Bước 1A: Chuẩn hóa khoảng trắng / Unicode ở các cột chữ
    if opts["normalize_text"]:
        fixed = {}
        for c in df.columns:
            s = df[c]
            if is_text(s):
                new = s.map(_clean_text_value)
                n = int((s.map(lambda v: isinstance(v, str)) & (s != new)).sum())
                if n:
                    df[c] = new
                    fixed[c] = n
                    detail[c]["text"] += n
        if fixed:
            stats["text_fixed"] = sum(fixed.values())
            log.append(f"Dữ liệu không nhất quán: chuẩn hóa {stats['text_fixed']} ô chữ có khoảng trắng thừa hoặc ký tự lạ ("
                       + ", ".join(f"{c}: {n}" for c, n in fixed.items()) + ")")

    # ---- Bước 1B: Đổi giá trị đánh dấu thiếu (-1, ?, N/A, 9999...) thành NaN
    if opts["fix_missing"]:
        found, auto = {}, {}
        for c, val in (opts.get("auto_values") or ()):
            auto.setdefault(c, []).append(val)
        for c in df.columns:
            m = sentinel_mask(df[c], opts["tokens"], allow_numeric=(c != target or task == REG))
            if c in auto:
                m = m | _value_mask(df[c], auto[c])
            n = int(m.sum())
            if n:
                df[c] = df[c].mask(m)
                found[c] = n
                detail[c]["sentinel"] += n
        if found:
            stats["sentinel"] = sum(found.values())
            how = "tự phát hiện & danh sách mã thiếu" if auto else ", ".join(opts["tokens"][:4]) + "..."
            log.append(f"Dữ liệu thiếu: đổi {stats['sentinel']} giá trị đánh dấu thiếu ({how}) thành ô trống: "
                       + ", ".join(f"{c} ({n})" for c, n in found.items()))

    # ---- Bước 1C: Chuyển cột chữ thực chất là số (kể cả tiền tệ/phần trăm) sang số
    if opts["normalize_text"]:
        for c in [c for c in df.columns if c != target and is_text(df[c])]:
            conv, ok, bad = to_numeric_if_possible(df[c])
            if ok:
                if opts["fix_missing"] and opts.get("auto_missing", True):
                    for val, _why in _numeric_sentinel_candidates(conv.dropna()):
                        k = int((conv == val).sum())
                        conv = conv.mask(conv == val)
                        stats["sentinel"] += k
                        detail[c]["sentinel"] += k
                        log.append(f"Dữ liệu thiếu: cột '{c}' (số lưu bằng chữ) có {k} ô mang mã thiếu {val:g}, đã đổi thành ô trống")
                df[c] = conv
                if (conv.dropna() == conv.dropna().round()).all():
                    int_like.add(c)
                stats["bad_numeric"] += bad
                detail[c]["text"] += bad
                log.append(f"Dữ liệu không nhất quán: cột '{c}' lưu bằng chữ/tiền tệ nhưng là số, đã chuyển sang số"
                           + (f" ({bad} ô không phải số được coi là thiếu)" if bad else ""))

    # ---- Bước 2: PHÂN LOẠI VAI TRÒ CỘT ngay trên dữ liệu đã chuẩn hóa sơ bộ (trước khi điền khuyết!)
    roles_view, role_src = classify_columns(
        df, use_ai=opts.get("use_ai", True), target=target, overrides=opts.get("role_overrides")
    )
    stats["roles_view"] = roles_view
    stats["role_src"] = role_src
    role_map = dict(zip(roles_view["column"], roles_view["role"]))
    role_counts = roles_view["role"].map(ROLE_VI).value_counts().to_dict()
    log.append("Phân loại vai trò cột (" + ("AI + Luật" if role_src == "AI" else "Luật") + "): "
               + ", ".join(f"{k}: {v} cột" for k, v in role_counts.items()))

    # ---- Bước 3A: Dữ liệu không nhất quán (gom biến thể nhãn ở các cột phân loại 'categorical' hoặc cột target phân loại)
    if opts["normalize_text"]:
        merged = []
        for c in df.columns:
            s = df[c]
            if not is_text(s):
                continue
            r = role_map.get(c, "categorical")
            if r == "categorical" or (c == target and task == CLS):
                new, cells, groups = merge_variants(s)
                if cells:
                    df[c] = new
                    stats["variant_cells"] += cells
                    stats["variant_groups"] += groups
                    detail[c]["variants"] += cells
                    merged.append(f"{c} ({groups} nhóm, {cells} ô)")
        if merged:
            log.append("Dữ liệu không nhất quán: gom biến thể cùng nghĩa (khác hoa/thường, dấu cách, dấu gạch nối) ở cột phân loại: "
                       + ", ".join(merged))

    # ---- Bước 3B: Dữ liệu nhiễu: CHỈ giới hạn ngoại lai theo IQR trên cột có vai trò 'numeric' (bảo vệ tuyệt đối cột 'id')
    if opts["outliers"]:
        clipped = []
        for c in df.columns:
            s = df[c]
            if c == target or role_map.get(c) != "numeric" or not _is_num_col(s) or s.nunique(dropna=True) <= 2:
                continue
            new, n, b = clip_iqr(s.astype(float), opts["iqr_k"])
            if n:
                df[c] = new
                stats["outliers"] += n
                stats["bounds"][c] = b
                detail[c]["outliers"] += n
                v = s.dropna()
                lo_txt = f"{b[0]:.2g} đến " if (v < b[0]).any() else "tối đa "
                clipped.append(f"{c} ({n} ô, ngưỡng {lo_txt}{b[1]:.2g})")
        if clipped:
            log.append(f"Dữ liệu nhiễu: giới hạn giá trị cực đoan (ngoài {opts['iqr_k']:g} lần IQR) về ngưỡng cho các cột số liên tục: "
                       + ", ".join(clipped))

    # ---- Bước 4: Dữ liệu trùng lặp (xóa dòng trùng sau khi đã chuẩn hóa chữ, số và gom nhãn)
    stats["dup_after_norm"] = int(df.duplicated().sum())
    if opts["dedup"] and stats["dup_after_norm"]:
        n = len(df)
        df = df.drop_duplicates()
        stats["dup_removed"] = n - len(df)
        extra = stats["dup_after_norm"] - stats["dup_before"]
        log.append(f"Dữ liệu trùng lặp: xóa {stats['dup_removed']} dòng trùng"
                   + (f" ({extra} dòng chỉ phát hiện trùng sau khi chuẩn hóa)" if extra > 0 else ""))

    # ---- Bước 5: Xóa dòng thiếu mục tiêu & Điền các ô thiếu còn lại theo đúng vai trò cột
    if target in df.columns and df[target].isna().any():
        n = int(df[target].isna().sum())
        df = df.dropna(subset=[target])
        stats["target_rows_dropped"] = n
        log.append(f"Dữ liệu thiếu: xóa {n} dòng thiếu giá trị cột mục tiêu '{target}' (không điền được đáp án)")

    how = opts["impute"]
    filled = []
    for c in df.columns:
        s = df[c]
        n = int(s.isna().sum())
        if not n:
            continue
        r = role_map.get(c, "categorical")
        if r in ("id", "text", "drop") and c != target:
            stats["unfilled"][c] = n
            continue
        val = None
        if r == "numeric" and _is_num_col(s):
            if how == "median":
                val = s.median()
            elif how == "mean":
                val = s.mean()
            else:
                m = s.mode(dropna=True)
                val = m.iloc[0] if len(m) else None
            if c in int_like and pd.notna(val):
                val = int(round(val))
        else:
            m = s.mode(dropna=True)
            val = m.iloc[0] if len(m) else None
        if val is None or (isinstance(val, float) and np.isnan(val)):
            stats["unfilled"][c] = n
            continue
        df[c] = s.fillna(val)
        stats["filled"] += n
        detail[c]["filled"] = n
        filled.append(f"{c} ({n})")
    if filled:
        log.append(f"Dữ liệu thiếu: điền {stats['filled']} ô còn thiếu (cột số liên tục dùng {IMPUTE_VI[how]}, cột phân loại/ngày giờ dùng "
                   "giá trị phổ biến nhất): " + ", ".join(filled))
    if stats["unfilled"]:
        log.append("Dữ liệu thiếu: giữ nguyên không điền khuyết giả tạo cho các cột ID / văn bản / nên bỏ (thiếu >50%): "
                   + ", ".join(f"{c} ({n} ô, vai trò {ROLE_VI.get(role_map.get(c, ''), '')})" for c, n in stats["unfilled"].items()))

    for c in df.columns:
        if c in int_like and _is_num_col(df[c]) and not df[c].isna().any() and (df[c] == df[c].round()).all():
            df[c] = df[c].astype("int64")

    return df.reset_index(drop=True), log, stats


def quality_remaining(df, stats, target):
    """Đếm lại các lỗi còn sót sau xử lý (để so sánh trước/sau)."""
    role_map = {}
    if stats.get("roles_view") is not None:
        role_map = dict(zip(stats["roles_view"]["column"], stats["roles_view"]["role"]))
    active_cols = [c for c in df.columns if role_map.get(c) not in ("drop", "id", "text") or c == target]
    nan_active = int(df[active_cols].isna().sum().sum()) if active_cols else 0
    out = dict(sentinel=0, text=0, variants=0, outliers=0, dup=int(df.duplicated().sum()), nan=nan_active)
    for c in df.columns:
        s = df[c]
        if c in stats["bounds"]:
            lo, hi = stats["bounds"][c]
            out["outliers"] += int(((s < lo) | (s > hi)).sum())
        if c != target and stats["tokens"]:
            out["sentinel"] += int(sentinel_mask(s, stats["tokens"], allow_numeric=False).sum())
        if is_text(s):
            out["text"] += int((s.map(lambda v: isinstance(v, str)) & (s != s.map(_clean_text_value))).sum())
            if role_map.get(c) == "categorical":
                out["variants"] += merge_variants(s)[1]
    return out


def quality_table(stats, after=None):
    """Bảng tóm tắt 4 nhóm lỗi: phát hiện, cách xử lý, còn lại sau xử lý."""
    rows = [
        ("Dữ liệu thiếu", stats["nan_before"] + stats["sentinel"],
         "Đổi giá trị đánh dấu (-1, ?...) thành ô trống; điền cột số/phân loại, giữ nguyên cột ID/văn bản/nên bỏ",
         after["nan"] if after else ""),
        ("Dữ liệu nhiễu (giá trị cực đoan)", stats["outliers"], "Giới hạn theo IQR, chỉ áp dụng ở cột có vai trò Số liên tục",
         after["outliers"] if after else ""),
        ("Dữ liệu không nhất quán", stats["text_fixed"] + stats["variant_cells"] + stats["bad_numeric"],
         "Bỏ khoảng trắng/ký tự lạ, gom biến thể ở cột phân loại (bảo toàn A+, C#...), chuyển chữ số/tiền tệ sang số",
         (after["text"] + after["variants"]) if after else ""),
        ("Dữ liệu trùng lặp (dòng)", max(stats["dup_before"], stats["dup_after_norm"]),
         "Xóa dòng trùng sau khi chuẩn hóa", after["dup"] if after else ""),
    ]
    return pd.DataFrame(rows, columns=["Nhóm lỗi", "Phát hiện", "Cách xử lý", "Còn lại sau xử lý"]).set_index("Nhóm lỗi")


def quality_detail(stats):
    """Chi tiết theo cột (chỉ các cột có lỗi)."""
    rows = []
    for c, d in stats["detail"].items():
        if d["nan"] or d["sentinel"] or d["text"] or d["variants"] or d["outliers"]:
            rows.append({"cột": c, "ô trống sẵn có": d["nan"], "ô đánh dấu thiếu (-1, ?...)": d["sentinel"],
                         "ô chữ không nhất quán": d["text"] + d["variants"], "ô nhiễu": d["outliers"],
                         "ô đã điền": d["filled"]})
    return pd.DataFrame(rows).set_index("cột") if rows else pd.DataFrame()


LEVEL_RANK = {"Tốt": 0, "Cần chú ý": 1, "Kém": 2}
LEVEL_BG = {"Tốt": "background-color: #D5EAD6", "Cần chú ý": "background-color: #FBEBC8", "Kém": "background-color: #F6D5CC"}


def _dtype_vi(s):
    if pd.api.types.is_bool_dtype(s):
        return "đúng/sai"
    if pd.api.types.is_integer_dtype(s):
        return "số nguyên"
    if pd.api.types.is_float_dtype(s):
        return "số thực"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "ngày giờ"
    return "chữ"


def column_assessment(df_clean, stats, target=None):
    """Đánh giá dữ liệu TỪNG CỘT sau tiền xử lý (tích hợp cả vai trò cột do AI/Luật nhận diện)."""
    n, rows = len(df_clean), []
    role_map = {}
    if stats.get("roles_view") is not None:
        role_map = dict(zip(stats["roles_view"]["column"], stats["roles_view"]["role"]))
    for c in df_clean.columns:
        s = df_clean[c]
        r = role_map.get(c, "")
        d = stats["detail"].get(c, dict(nan=0, sentinel=0, text=0, variants=0, outliers=0, filled=0))
        miss_before = d["nan"] + d["sentinel"]
        miss_ratio = miss_before / max(stats["rows_before"], 1)
        miss_after = int(s.isna().sum())
        touched = min(n, d["text"] + d["variants"] + d["outliers"] + d["filled"])
        ratio = touched / max(n, 1)
        n_nn, n_u = n - miss_after, int(s.nunique(dropna=True))
        if _is_num_col(s) and n_nn:
            summary = f"{s.min():g} / {s.median():g} / {s.max():g}"
        elif n_nn:
            top = s.mode(dropna=True)
            if len(top):
                share = float((s == top.iloc[0]).mean())
                summary = f"{str(top.iloc[0])[:18]} ({share:.0%})"
            else:
                summary = ""
        else:
            summary = ""
        level, notes = "Tốt", []

        def bump(new):
            nonlocal level
            if LEVEL_RANK[new] > LEVEL_RANK[level]:
                level = new

        if n_nn == 0:
            bump("Kém")
            notes.append("toàn bộ ô trống")
        elif miss_after:
            if r == "drop":
                bump("Kém")
            else:
                bump("Cần chú ý")
            notes.append(f"còn {miss_after} ô trống (không điền giả tạo do vai trò {ROLE_VI.get(r, r)})")
        if miss_ratio > MISSING_DROP:
            bump("Kém")
            notes.append(f"thiếu {miss_ratio:.0%} trước xử lý (vai trò Nên bỏ)")
        if n_nn and n_u <= 1:
            bump("Kém")
            notes.append("chỉ có một giá trị, không mang thông tin")
        if r in ("id", "text"):
            notes.append(f"vai trò {ROLE_VI.get(r, r)} (được bảo vệ, không cắt IQR/gom nhãn)")
        if c == target and stats.get("target_rows_dropped"):
            notes.append(f"đã xóa {stats['target_rows_dropped']} dòng thiếu giá trị mục tiêu")
        if ratio >= 0.2:
            bump("Cần chú ý")
            notes.append(f"{ratio:.0%} ô đã được sửa, nên xem lại")
        elif touched and not notes:
            notes.append(f"đã làm sạch ({touched} ô)")
        if not notes:
            notes.append("sạch, không cần sửa")
        rows.append({"cột": c, "vai trò": ROLE_VI.get(r, r), "kiểu": _dtype_vi(s),
                     "thiếu trước": miss_before, "thiếu sau": miss_after,
                     "đổi -1/?...": d["sentinel"], "chữ đã chuẩn hóa/gom": d["text"] + d["variants"],
                     "nhiễu đã giới hạn": d["outliers"], "đã điền": d["filled"], "số giá trị khác nhau": n_u,
                     "tóm tắt giá trị": summary, "mức": level, "nhận xét": "; ".join(notes)})
    out = pd.DataFrame(rows)
    cols = [c for c in out.columns if c not in ("mức", "nhận xét")] + ["mức", "nhận xét"]
    return out[cols].set_index("cột")


@st.cache_data(show_spinner=False)
def quality_preview(df, target, task, opts):
    """Ước tính lỗi của dữ liệu thô để hiện ở Tab 1; chỉ trả về thống kê."""
    return preprocess_data(df, target, task, opts)[2]


def run_preprocess(df, target, task, qopts=None):
    """Chạy toàn bộ luồng tiền xử lý (phân loại cột trước -> xử lý theo vai trò -> giữ lại mọi cột)."""
    qopts = {**DEFAULT_QOPTS, **(qopts or {})}
    clean, log, stats = preprocess_data(df, target, task, qopts)
    if clean.empty:
        raise ValueError("Sau khi làm sạch không còn dòng dữ liệu nào.")
    return dict(file_cleaned=clean, clean_log=log, quality=stats, quality_after=quality_remaining(clean, stats, target),
                column_eval=column_assessment(clean, stats, target), impute=qopts["impute"],
                roles_view=stats["roles_view"], role_src=stats["role_src"])


def ai_available():
    """Có dùng được model AI phân loại cột không. Trả về (có, lý do nếu không)."""
    if not os.path.exists(MODEL_PATH + ".pkl"):
        return False, "chưa có file col_role_model.pkl"
    try:
        import predict_roles  # noqa: F401
    except Exception as e:
        return False, f"chưa dùng được model vai trò cột ({type(e).__name__}: {e})"
    return True, ""


@st.cache_data(show_spinner=False)
def classify_cached(df, target, use_ai, overrides=None):
    return classify_columns(df, use_ai, target, overrides=overrides)


def detect_task(y: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return CLS
    return CLS if y.nunique() <= 10 else REG


# ----------------------------------------------------------------------
# Trực quan hóa thông tin trong file dữ liệu
# ----------------------------------------------------------------------
def is_num(s: pd.Series) -> bool:
    if VIZ_ROLES and s.name in VIZ_ROLES:
        return (
            VIZ_ROLES[s.name] == "numeric"
            and pd.api.types.is_numeric_dtype(s)
            and not pd.api.types.is_bool_dtype(s)
        )
    return (
        pd.api.types.is_numeric_dtype(s)
        and not pd.api.types.is_bool_dtype(s)
        and s.nunique() > 10
    )


def viz_numeric_cols(d: pd.DataFrame):
    if VIZ_ROLES:
        return [c for c in d.columns if is_num(d[c])]
    out = []
    for c in d.columns:
        s = d[c]
        if not is_num(s):
            continue
        if len(d) > 20 and s.nunique() == len(d) and pd.api.types.is_integer_dtype(s):
            continue
        out.append(c)
    return out


def viz_cat_cols(d: pd.DataFrame):
    if VIZ_ROLES:
        return [c for c in d.columns if VIZ_ROLES.get(c) == "categorical" and 2 <= d[c].nunique() <= 30]
    nums = set(viz_numeric_cols(d))
    return [c for c in d.columns if c not in nums and 2 <= d[c].nunique() <= 30]


def make_grid(n, ncols=3, h=3.2):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    return fig, axes[:n], axes[n:]


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def box_by(ax, d, cat, num, top=10):
    order = list(d[cat].value_counts().head(top).index)
    groups = [d.loc[d[cat] == k, num].dropna() for k in order]
    groups = [g if len(g) else pd.Series([np.nan]) for g in groups]
    ax.boxplot(groups, showfliers=False)
    ax.set_xticklabels([str(k) for k in order], rotation=30, ha="right")


def plot_target(df, target, task):
    d = df.dropna(subset=[target])
    kind = "categorical" if task == CLS else "numeric"
    spec = dict(fields=[target], kinds={target: kind}, marks=("bar",), title=f"Phân phối cột mục tiêu: {target}")
    if not draco_grid(d, [spec], ncols=2):
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if task == CLS:
        d[target].value_counts().head(20).plot(kind="bar", ax=ax, color=PRIMARY)
        ax.set_ylabel("Số lượng")
    else:
        ax.hist(d[target], bins=30, color=PRIMARY)
        ax.set_ylabel("Tần suất")
    ax.set_title(f"Phân phối cột mục tiêu: {target}")
    show(fig)


def plot_numeric(df, max_cols=12):
    cols = viz_numeric_cols(df)[:max_cols]
    if not cols:
        st.caption("Không có cột số phù hợp để vẽ.")
        return
    specs = [dict(fields=[c], kinds={c: "numeric"}, marks=("bar",), title=c, key=c) for c in cols]
    cols = [sp["key"] for sp in draco_grid(df, specs, ncols=3)]
    if not cols:
        return
    fig, axes, extra = make_grid(len(cols), ncols=4, h=3)
    for ax, c in zip(axes, cols):
        ax.hist(df[c].dropna(), bins=30, color=PRIMARY)
        ax.set_title(c, fontsize=10)
    for ax in extra:
        ax.axis("off")
    show(fig)


def plot_categorical(df, max_cols=8):
    cols = viz_cat_cols(df)[:max_cols]
    if not cols:
        st.caption("Không có cột phân loại phù hợp để vẽ.")
        return
    specs = [dict(fields=[c], kinds={c: "categorical"}, marks=("bar",), title=c, key=c) for c in cols]
    cols = [sp["key"] for sp in draco_grid(df, specs, ncols=3)]
    if not cols:
        return
    fig, axes, extra = make_grid(len(cols), ncols=4, h=3)
    for ax, c in zip(axes, cols):
        df[c].value_counts().head(10).sort_values().plot(kind="barh", ax=ax, color=PRIMARY)
        ax.set_title(c, fontsize=10)
        ax.set_ylabel("")
    for ax in extra:
        ax.axis("off")
    show(fig)


def plot_corr(df, max_cols=20):
    cols = viz_numeric_cols(df)[:max_cols]
    if len(cols) < 2:
        st.caption("Cần ít nhất 2 cột số để tính tương quan.")
        return
    corr = df[cols].corr()
    size = min(10, max(4, 0.6 * len(corr)))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    im = ax.imshow(corr, cmap="YlOrBr", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    if len(corr) <= 12:
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Ma trận tương quan giữa các cột số")
    show(fig)


def plot_vs_target(df, target, task, max_each=6):
    d = df.dropna(subset=[target]).reset_index(drop=True)
    if len(d) > 5000:
        d = d.sample(5000, random_state=42).reset_index(drop=True)
    if task == CLS:
        classes = list(d[target].value_counts().head(8).index)
        d = d[d[target].isin(classes)]
        codes = d[target].astype("category").cat.codes
    else:
        if not pd.api.types.is_numeric_dtype(d[target]):
            return
        codes = d[target]

    nums = [c for c in viz_numeric_cols(d) if c != target]
    cats = [c for c in viz_cat_cols(d) if c != target][:max_each]
    if nums:
        rank = d[nums].corrwith(codes).abs().dropna().sort_values(ascending=False)
        nums = list(rank.index[:max_each])

    if nums:
        st.markdown("**Các cột số theo cột mục tiêu** (xếp theo mức liên quan)")
        if task == REG:
            specs = [dict(fields=[c, target], kinds={c: "numeric", target: "numeric"}, marks=("point",), max_rows=3000,
                          title=f"{c} so với {target}", key=c) for c in nums]
            nums = [sp["key"] for sp in draco_grid(d, specs, ncols=3)]
    if nums:
        fig, axes, extra = make_grid(len(nums))
        for ax, c in zip(axes, nums):
            try:
                if task == CLS:
                    box_by(ax, d, target, c, top=8)
                    ax.set_ylabel(c)
                    ax.set_title(f"{c} theo {target}", fontsize=10)
                else:
                    ax.scatter(d[c], d[target], s=8, alpha=0.45, color=PRIMARY)
                    ax.set_xlabel(c)
                    ax.set_ylabel(target)
                    ax.set_title(f"{c} so với {target}", fontsize=10)
            except Exception:
                ax.axis("off")
        for ax in extra:
            ax.axis("off")
        show(fig)

    if cats:
        st.markdown("**Các cột phân loại theo cột mục tiêu**")
        fig, axes, extra = make_grid(len(cats))
        for i, (ax, c) in enumerate(zip(axes, cats)):
            try:
                top = d[c].value_counts().head(10).index
                sub = d[d[c].isin(top)]
                if task == CLS:
                    ct = pd.crosstab(sub[c], sub[target], normalize="index")
                    ct.plot(kind="bar", stacked=True, ax=ax, legend=(i == 0), width=0.8)
                    ax.set_ylabel("Tỷ lệ")
                    ax.tick_params(axis="x", rotation=30)
                    ax.set_xlabel("")
                else:
                    box_by(ax, sub, c, target)
                    ax.set_ylabel(target)
                ax.set_title(f"{target} theo {c}", fontsize=10)
            except Exception:
                ax.axis("off")
        for ax in extra:
            ax.axis("off")
        show(fig)


def get_date_cols(df):
    if VIZ_ROLES:
        return [c for c, r in VIZ_ROLES.items() if r == "datetime" and c in df.columns]
    return [
        c for c in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[c]) or looks_like_datetime(df[c])
    ]


def pick_measure(df, target, task):
    """Chọn một cột số làm 'thước đo' để so sánh/xem xu hướng: ưu tiên cột mục tiêu nếu là hồi quy."""
    if task == REG and target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
        return target
    nums = [c for c in viz_numeric_cols(df) if c != target]
    return nums[0] if nums else None


def _parse_datetime_series(s: pd.Series) -> pd.Series:
    """Chuyển Series sang datetime (hỗ trợ cả số nguyên YYYYMMDD như 20240115)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if _is_num_col(s):
        s_int = s.dropna().astype("int64").astype(str)
        parsed = pd.to_datetime(s_int, format="%Y%m%d", errors="coerce")
        return parsed.reindex(s.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce")


def plot_datetime(df, cols, measure=None, max_cols=3):
    """Xu hướng thời gian -> biểu đồ đường/vùng."""
    shown = 0
    for c in cols:
        if shown >= max_cols:
            break
        t_all = _parse_datetime_series(df[c])
        t = t_all.dropna()
        if len(t) < 5:
            continue
        freq = "M" if (t.max() - t.min()).days > 62 else "D"
        unit = "tháng" if freq == "M" else "ngày"
        use_m = (
            measure is not None and measure != c and measure in df.columns
            and pd.api.types.is_numeric_dtype(df[measure])
            and not pd.api.types.is_bool_dtype(df[measure])
        )
        specs = [dict(fields=[c], kinds={c: "datetime"}, marks=("line", "area"),
                      title=f"Số dòng theo {unit}: {c}", kind="count")]
        if use_m:
            specs.append(dict(fields=[c, measure], kinds={c: "datetime", measure: "numeric"}, marks=("line", "area"),
                              title=f"Trung bình {measure} theo {unit}", kind="mean"))
        need = [sp["kind"] for sp in draco_grid(df, specs, ncols=len(specs))]
        shown += 1
        if not need:
            continue
        fig, axes = plt.subplots(1, len(need), figsize=(6 * len(need), 3))
        axes = np.atleast_1d(axes)
        for ax, kind in zip(axes, need):
            if kind == "count":
                counts = t.dt.to_period(freq).value_counts().sort_index()
                ax.plot(counts.index.to_timestamp(), counts.values, color=PRIMARY, marker="o", markersize=3)
                ax.set_title(f"Số dòng theo {unit}: {c}", fontsize=10)
                ax.set_ylabel("Số dòng")
            else:
                tmp = pd.DataFrame({"t": t_all, "v": df[measure]}).dropna()
                if len(tmp):
                    g = tmp.groupby(tmp["t"].dt.to_period(freq))["v"].mean().sort_index()
                    ax.plot(g.index.to_timestamp(), g.values, color="#3B82F6", marker="o", markersize=3)
                    ax.set_title(f"Trung bình {measure} theo {unit}", fontsize=10)
            ax.tick_params(axis="x", rotation=30)
        show(fig)
    if shown == 0:
        st.caption("Không đọc được định dạng ngày của các cột này.")


def plot_datetime_by_group(df, date_col, group_col, measure=None, top=5, other=True):
    """Xu hướng thời gian chia theo nhóm."""
    t = _parse_datetime_series(df[date_col])
    ok = t.notna()
    if ok.sum() < 5:
        st.caption("Không đọc được định dạng ngày của cột này.")
        return
    use_m = (measure not in (None, "(Số dòng)") and measure in df.columns and pd.api.types.is_numeric_dtype(df[measure])
             and not pd.api.types.is_bool_dtype(df[measure]))
    d = pd.DataFrame({"t": t[ok], "g": df.loc[ok, group_col].astype(str)})
    if use_m:
        d["v"] = df.loc[ok, measure]
    freq = "M" if (d["t"].max() - d["t"].min()).days > 62 else "D"
    unit = "tháng" if freq == "M" else "ngày"
    vc = d["g"].value_counts()
    keep = list(vc.head(top).index)
    if other and len(vc) > top:
        d.loc[~d["g"].isin(keep), "g"] = "Khác"
        groups = keep + ["Khác"]
    else:
        d = d[d["g"].isin(keep)]
        groups = keep
    per = d["t"].dt.to_period(freq)
    tab = (d.groupby([per, "g"])["v"].mean() if use_m else d.groupby([per, "g"]).size()).unstack("g").reindex(columns=groups).sort_index()
    if not use_m:
        tab = tab.fillna(0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, g in enumerate(groups):
        ax.plot(tab.index.to_timestamp(), tab[g].values, marker="o", markersize=3, linewidth=2, label=g,
                color="#9CA3AF" if g == "Khác" else PALETTE[i % len(PALETTE)])
    ax.set_title(f"{'Trung bình ' + measure if use_m else 'Số dòng'} theo {unit}, chia theo {group_col}", fontsize=11)
    ax.set_ylabel(f"Trung bình {measure}" if use_m else "Số dòng")
    ax.legend(title=group_col, ncol=min(len(groups), 5), fontsize=8)
    ax.tick_params(axis="x", rotation=30)
    show(fig)


def plot_boxplots(df, max_cols=12):
    """Phân phối -> boxplot (đi cùng histogram)."""
    cols = viz_numeric_cols(df)[:max_cols]
    if not cols:
        return
    fig, axes, extra = make_grid(len(cols), ncols=4, h=2.2)
    for ax, c in zip(axes, cols):
        ax.boxplot(df[c].dropna(), vert=False, flierprops=dict(markersize=2))
        ax.set_title(c, fontsize=10)
        ax.set_yticks([])
    for ax in extra:
        ax.axis("off")
    show(fig)


def plot_compare(df, measure, max_cols=4):
    """So sánh -> biểu đồ cột: giá trị trung bình của một cột số theo từng nhóm."""
    if measure is None:
        st.caption("Cần ít nhất một cột số để so sánh giữa các nhóm.")
        return
    cats = [c for c in viz_cat_cols(df) if c != measure][:max_cols]
    if not cats:
        st.caption("Không có cột phân loại phù hợp để so sánh.")
        return
    specs = [dict(fields=[c, measure], kinds={c: "categorical", measure: "numeric"}, marks=("bar",), agg="mean",
                  title=f"Trung bình {measure} theo {c}", key=c) for c in cats]
    cats = [sp["key"] for sp in draco_grid(df, specs, ncols=2)]
    if not cats:
        return
    fig, axes, extra = make_grid(len(cats), ncols=2, h=3.2)
    for ax, c in zip(axes, cats):
        g = df.groupby(c)[measure].mean().sort_values(ascending=False).head(10)
        g.plot(kind="bar", ax=ax, color=PRIMARY)
        ax.set_title(f"Trung bình {measure} theo {c}", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    for ax in extra:
        ax.axis("off")
    show(fig)


def plot_composition(df, max_cols=4):
    """Cấu trúc thành phần -> donut, chỉ khi có tối đa PIE_MAX hạng mục."""
    cols = [c for c in viz_cat_cols(df) if 2 <= df[c].nunique() <= PIE_MAX][:max_cols]
    if not cols:
        st.caption(
            f"Không có cột phân loại nào có tối đa {PIE_MAX} hạng mục. Theo quy ước, biểu đồ tròn/donut "
            "chỉ dùng khi ít hạng mục; với nhiều hạng mục hãy xem biểu đồ cột ở mục So sánh."
        )
        return
    fig, axes, extra = make_grid(len(cols), ncols=4, h=3)
    for ax, c in zip(axes, cols):
        vc = df[c].value_counts()
        ax.pie(vc.values, labels=[str(i) for i in vc.index], autopct="%1.0f%%", startangle=90,
               wedgeprops=dict(width=0.45), textprops=dict(fontsize=8))
        ax.set_title(c, fontsize=10)
    for ax in extra:
        ax.axis("off")
    show(fig)


def plot_scatter_pairs(df, max_pairs=6, max_cols=20):
    """Mối quan hệ -> biểu đồ phân tán cho các cặp cột số tương quan mạnh nhất."""
    cols = viz_numeric_cols(df)[:max_cols]
    if len(cols) < 2:
        return
    d = df[cols] if len(df) <= 3000 else df[cols].sample(3000, random_state=42)
    corr = d.corr()
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r):
                pairs.append((abs(r), r, cols[i], cols[j]))
    pairs.sort(reverse=True)
    pairs = pairs[:max_pairs]
    if not pairs:
        return
    specs = [dict(fields=[a, b], kinds={a: "numeric", b: "numeric"}, marks=("point",), max_rows=3000,
                  title=f"{a} và {b} (r = {r:.2f})", pair=(r, a, b)) for _, r, a, b in pairs]
    left = [sp["pair"] for sp in draco_grid(d, specs, ncols=3)]
    if not left:
        return
    fig, axes, extra = make_grid(len(left), ncols=3, h=3.2)
    for ax, (r, a, b) in zip(axes, left):
        ax.scatter(d[a], d[b], s=8, alpha=0.45, color=PRIMARY)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.set_title(f"{a} và {b} (r = {r:.2f})", fontsize=10)
    for ax in extra:
        ax.axis("off")
    show(fig)


def column_kind(df, col):
    """Kiểu cột (numeric/categorical/datetime) để báo cho Draco."""
    if VIZ_ROLES and col in VIZ_ROLES:
        r = VIZ_ROLES[col]
        if r == "numeric":
            return "numeric"
        if r == "datetime":
            return "datetime"
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(df[col]) or (is_text(df[col]) and looks_like_datetime(df[col])):
        return "datetime"
    return "numeric" if is_num(df[col]) else "categorical"


def png_ready():
    try:
        import vl_convert  # noqa: F401

        return True
    except Exception:
        return False


def _png_bytes(chart, width_px):
    import json
    import vl_convert as vlc

    chart = style_altair(chart)
    spec = None
    for build in (lambda: chart.properties(width=width_px).to_dict(), lambda: chart.to_dict()):
        try:
            spec = build()
            break
        except Exception:
            continue
    if spec is None:
        return None
    cache = st.session_state.setdefault("_png_cache", {})
    if len(cache) > 80:
        cache.clear()
    key = hashlib.md5(json.dumps(spec, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    if key not in cache:
        cache[key] = vlc.vegalite_to_png(spec, scale=2)
    return cache[key]


def show_altair(chart, ncols=1):
    if st.session_state.get("draco_png", True) and png_ready():
        try:
            png = _png_bytes(chart, max(220, int(980 / max(ncols, 1)) - 90))
        except Exception:
            png = None
        if png:
            for kw in ({"width": "stretch"}, {"use_container_width": True}, {}):
                try:
                    st.image(png, **kw)
                    return True
                except Exception:
                    continue
    for kw in ({"width": "stretch", "theme": None}, {"use_container_width": True, "theme": None},
               {"use_container_width": True}, {}):
        try:
            st.altair_chart(chart, **kw)
            return True
        except Exception:
            continue
    return False


def draco_ready():
    if "_draco_ready" not in st.session_state:
        try:
            from draco_charts import check_draco
            st.session_state["_draco_ready"] = check_draco() if alt is not None else (False, "chưa cài altair")
        except ImportError as e:
            st.session_state["_draco_ready"] = (False, f"thiếu file draco_charts.py ({e})")
    return st.session_state["_draco_ready"]


def style_altair(chart, title=None):
    try:
        if title:
            chart = chart.properties(title=title)
        chart = (chart.configure_view(strokeWidth=0)
                 .configure_axis(labelFontSize=11, titleFontSize=12, gridColor="#F3F4F6", domainColor="#9CA3AF")
                 .configure_title(fontSize=13, anchor="start")
                 .configure_mark(color=PRIMARY))
    except Exception:
        pass
    return chart


def _df_key(df):
    try:
        h = int(pd.util.hash_pandas_object(df.head(200), index=False).sum())
    except Exception:
        h = 0
    return (df.shape, tuple(map(str, df.columns)), h)


def draco_chart(df, spec):
    if not draco_ready()[0]:
        return None
    from draco_charts import recommend_charts
    cache = st.session_state.setdefault("_draco_cache", {})
    key = (_df_key(df), tuple(spec["fields"]), tuple(sorted(spec["kinds"].items())), spec.get("task", "summary"),
           spec.get("marks"), spec.get("agg"), spec.get("max_rows", 20000))
    if key not in cache:
        try:
            recs = recommend_charts(df, spec["fields"], kinds=spec["kinds"], task=spec.get("task", "summary"), n=1,
                                    max_rows=spec.get("max_rows", 20000), marks=spec.get("marks"), agg=spec.get("agg"))
            chart = recs[0]["chart"] if recs else None
        except Exception:
            chart = None
        cache[key] = chart
    chart = cache[key]
    if chart is not None and spec.get("title"):
        try:
            chart = chart.properties(title=spec["title"])
        except Exception:
            pass
    return chart


def draco_grid(df, specs, ncols=3):
    if not specs:
        return []
    ok = draco_ready()[0]
    charts, failed = [], []
    with st.spinner("Draco đang chọn biểu đồ..." if ok else "Đang vẽ..."):
        for sp in specs:
            c = draco_chart(df, sp) if ok else None
            if c is None:
                failed.append(sp)
            else:
                charts.append((sp, c))
    for i in range(0, len(charts), ncols):
        cols = st.columns(ncols)
        for col, (sp, c) in zip(cols, charts[i:i + ncols]):
            with col:
                if not show_altair(c, ncols):
                    failed.append(sp)
    return failed


def render_ai_insight_button(
    btn_label: str, state_key: str, chart_type: str, summary_fn, api_key: str, model_name: str, domain_context: dict = None
):
    """Hiển thị nút bấm gọi Gemini API và khung kết quả Insight ngay dưới biểu đồ."""
    from llm_insights import query_chart_insight
    c_btn, _ = st.columns([1.2, 3])
    if c_btn.button(f"✨ {btn_label}", key=f"btn_{state_key}"):
        with st.spinner("AI đang phân tích ý nghĩa thực tế và xu hướng từ biểu đồ..."):
            summary_data = summary_fn()
            st.session_state[state_key] = query_chart_insight(
                chart_type=chart_type,
                summary_data=summary_data,
                api_key=api_key,
                model_name=model_name,
                domain_context=domain_context,
            )
    if state_key in st.session_state and st.session_state[state_key]:
        st.markdown(f'<div class="ai-insight-box">{st.session_state[state_key]}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Giao diện chính
# ----------------------------------------------------------------------
def main():
    st.title("AutoML Data Assistant")

    with st.sidebar:
        st.header("1. Dữ liệu")
        uploaded = st.file_uploader("Chọn file CSV / Excel", type=["csv", "xlsx", "xls"])

    if uploaded is None:
        st.info("Hãy tải một file dữ liệu ở thanh bên trái để bắt đầu.")
        st.stop()

    try:
        df = read_file(uploaded.getvalue(), uploaded.name)
    except Exception as e:
        st.error(f"Lỗi đọc file: {e}")
        st.stop()

    ok_ai, why_ai = ai_available()

    with st.sidebar:
        st.header("2. Bài toán")
        target = st.selectbox("Cột cần dự đoán (target)", df.columns, index=len(df.columns) - 1)
        auto_task = detect_task(df[target].dropna())
        task = st.radio(
            "Loại bài toán", [CLS, REG], index=[CLS, REG].index(auto_task),
            help=f"Hệ thống tự đoán: {auto_task}. Bạn có thể đổi lại.",
        )
        target_ok = not (task == REG and not pd.api.types.is_numeric_dtype(df[target]))
        if not target_ok:
            st.error("Bài toán hồi quy cần cột target là số. Hãy chọn lại cột hoặc loại bài toán.")

        st.header("3. Phân loại cột & Tiền xử lý")
        if ok_ai:
            cls_mode = st.radio(
                "Bộ phân loại vai trò cột", [AI_MODE, RULE_MODE], index=0,
                help="Phân loại vai trò từng cột (ID, số liên tục, phân loại, ngày giờ, văn bản, nên bỏ) để định hướng bước tiền xử lý và vẽ biểu đồ.",
            )
            use_ai = cls_mode == AI_MODE
        else:
            use_ai = False
            st.caption("Đang phân loại cột bằng luật: " + why_ai)

        with st.expander("Tùy chỉnh vai trò cột (tùy chọn)", expanded=False):
            st.caption("Nếu muốn ghi đè vai trò của một số cột cụ thể trước khi tiền xử lý:")
            init_roles, _ = classify_cached(df, target, use_ai)
            init_map = dict(zip(init_roles["column"], init_roles["role"]))
            override_cols = st.multiselect("Chọn cột muốn đổi vai trò", list(df.columns))
            role_overrides = {}
            for oc in override_cols:
                cur_vi = ROLE_VI.get(init_map.get(oc, "categorical"), "Phân loại")
                role_vi_list = list(ROLE_VI.values())
                chosen_vi = st.selectbox(
                    f"Vai trò của '{oc}'", role_vi_list,
                    index=role_vi_list.index(cur_vi) if cur_vi in role_vi_list else 0,
                    key=f"ovr_{oc}",
                )
                role_overrides[oc] = VI_TO_ROLE[chosen_vi]

        with st.expander("Xử lý chất lượng dữ liệu", expanded=True):
            q_missing = st.checkbox("Đổi giá trị đánh dấu thiếu (-1, ?, N/A...) thành ô trống", value=True)
            q_tokens = st.text_input("Giá trị được coi là thiếu (cách nhau bằng dấu phẩy)", value=MISSING_TOKENS,
                                     disabled=not q_missing)
            q_auto = st.checkbox("Tự động phát hiện giá trị đánh dấu thiếu (không cần liệt kê)", value=True,
                                 disabled=not q_missing)
            auto_found = auto_detect(df, target, task) if (q_missing and q_auto) else []
            auto_labels = {f"{a['col']} = {a['value']}  ({a['n']} ô)": (a["col"], a["value"]) for a in auto_found}
            auto_chosen = st.multiselect("Giá trị tự phát hiện sẽ đổi thành ô trống (bỏ chọn nếu đó là dữ liệu thật)",
                                         list(auto_labels), default=list(auto_labels)) if auto_labels else []
            q_impute = st.selectbox("Điền ô thiếu của cột số liên tục bằng", ["median", "mean", "mode"],
                                    format_func=lambda k: IMPUTE_VI[k].capitalize())
            q_text = st.checkbox("Chuẩn hóa chữ, tách tiền tệ/phần trăm & gom biến thể nhãn", value=True)
            q_noise = st.checkbox("Xử lý dữ liệu nhiễu theo IQR (chỉ ở cột Số liên tục)", value=True)
            q_k = st.slider("Hệ số IQR (càng lớn càng chỉ bắt giá trị cực đoan)", 1.5, 5.0, 3.0, 0.5,
                            disabled=not q_noise)
            q_dedup = st.checkbox("Xóa dòng trùng lặp (sau khi chuẩn hóa)", value=True)

        st.header("4. AI Insights (Tùy chọn)")
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            value=os.environ.get("GEMINI_API_KEY", ""),
            help="Nhập Gemini API Key để phân tích và rút ra nhận xét tự động dưới từng biểu đồ ở Tab 3.",
        )
        llm_model = st.selectbox(
            "Mô hình Gemini",
            ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro", "gemini-3.8-pro", "Tự nhập tên model..."],
            index=0,
            help="Nếu gemini-3.8-flash bị quá tải tạm thời (503), hệ thống sẽ tự động thử lại và chuyển sang gemini-3.5-flash-lite hoặc gemini-3.1-pro.",
        )
        if llm_model == "Tự nhập tên model...":
            llm_model = st.text_input("Nhập mã model Gemini", value="gemini-3.8-flash").strip() or "gemini-3.8-flash"

        qopts = dict(
            fix_missing=q_missing, tokens=parse_tokens(q_tokens), auto_missing=q_auto,
            auto_values=tuple(auto_labels[k] for k in auto_chosen), impute=q_impute, normalize_text=q_text,
            outliers=q_noise, iqr_k=float(q_k), dedup=q_dedup, use_ai=use_ai,
            role_overrides=tuple(sorted(role_overrides.items())),
        )
        prep_btn = st.button("Tiền xử lý dữ liệu", type="primary", disabled=not target_ok)

    sig = (uploaded.name, hashlib.md5(uploaded.getvalue()).hexdigest(), target, task, tuple(sorted(qopts.items())))

    if prep_btn:
        try:
            with st.spinner("Đang phân loại cột và tiền xử lý dữ liệu..."):
                prep_new = run_preprocess(df, target, task, qopts)
            prep_new["sig"] = sig
            st.session_state["prep"] = prep_new
            # Xóa cache insight cũ khi chạy lại tiền xử lý
            for k in list(st.session_state.keys()):
                if str(k).startswith("ins_"):
                    st.session_state.pop(k, None)
            st.toast("Tiền xử lý xong!")
        except Exception as e:
            st.error(f"Có lỗi khi tiền xử lý: {e}")

    prep = st.session_state.get("prep")
    prep_ready = prep is not None and prep["sig"] == sig

    tab1, tab2, tab3 = st.tabs(
        ["1. Khám phá dữ liệu", "2. Dữ liệu đã tiền xử lý", "3. Trực quan hóa & AI Insights"]
    )

    # ---- Tab 1: khám phá dữ liệu ----
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số dòng", f"{len(df):,}")
        c2.metric("Số cột", df.shape[1])
        c3.metric("Ô thiếu dữ liệu", f"{int(df.isnull().sum().sum()):,}")
        c4.metric("Dòng trùng lặp", int(df.duplicated().sum()))

        st.subheader("Xem trước dữ liệu")
        st.dataframe(df.head(20))

        st.subheader("Chất lượng dữ liệu")
        qprev = quality_preview(df, target, task, qopts)
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("Ô trống sẵn có", qprev["nan_before"])
        q2.metric("Ô đánh dấu thiếu (-1, ?...)", qprev["sentinel"])
        q3.metric("Ô nhiễu (cột số liên tục)", qprev["outliers"])
        q4.metric("Ô chữ không nhất quán", qprev["text_fixed"] + qprev["variant_cells"] + qprev["bad_numeric"])
        q5.metric("Dòng trùng (sau chuẩn hóa)", max(qprev["dup_before"], qprev["dup_after_norm"]))
        if auto_found:
            st.markdown("**Giá trị nghi là dữ liệu thiếu (hệ thống tự phát hiện):**")
            st.dataframe(pd.DataFrame(
                [{"cột": a["col"], "giá trị": str(a["value"]), "số ô": a["n"], "lý do": a["reason"]} for a in auto_found]
            ).set_index("cột"))
        _qd = quality_detail(qprev)
        if len(_qd):
            st.dataframe(_qd)
        st.caption("Số liệu ước tính trên dữ liệu thô (đã tính theo vai trò từng cột). Bấm 'Tiền xử lý dữ liệu' ở thanh bên để áp dụng.")

        st.subheader("Thống kê mô tả")
        st.dataframe(df.describe(include="all").T.astype(str))

    # ---- Tab 2: dữ liệu đã tiền xử lý ----
    with tab2:
        if not prep:
            st.info("Chọn cột target rồi bấm **'Tiền xử lý dữ liệu'** ở thanh bên trái để bắt đầu.")
        else:
            if not prep_ready:
                st.warning("Dữ liệu hoặc cấu hình đã thay đổi. Bấm **'Tiền xử lý dữ liệu'** để cập nhật kết quả.")
            df_clean = prep["file_cleaned"]
            stats = prep["quality"]

            st.subheader("1. Các bước xử lý đã thực hiện (theo vai trò cột)")
            for s in prep["clean_log"]:
                st.write("- " + s)

            st.subheader("2. Báo cáo chất lượng dữ liệu (trước và sau xử lý)")
            st.dataframe(quality_table(stats, prep["quality_after"]))
            _qd2 = quality_detail(stats)
            if len(_qd2):
                with st.expander("Chi tiết lỗi theo từng cột"):
                    st.dataframe(_qd2)

            st.subheader("3. Đánh giá dữ liệu & Vai trò theo từng cột (sau tiền xử lý)")
            ev = prep["column_eval"]
            e1, e2, e3 = st.columns(3)
            e1.metric("Cột tốt", int((ev["mức"] == "Tốt").sum()))
            e2.metric("Cột cần chú ý", int((ev["mức"] == "Cần chú ý").sum()))
            e3.metric("Cột kém", int((ev["mức"] == "Kém").sum()))
            st.dataframe(ev.style.apply(lambda col: [LEVEL_BG.get(v, "") for v in col], subset=["mức"]))
            st.caption("Tốt: sạch hoặc chỉ sửa ít. Cần chú ý: còn ô trống (ở cột ID/văn bản), hoặc sửa từ 20% số ô trở lên. "
                       "Kém: toàn ô trống, chỉ có một giá trị hoặc thiếu hơn 50% trước xử lý (vai trò Nên bỏ). Tất cả các cột đều được giữ lại.")

            st.subheader("4. Dữ liệu sau tiền xử lý")
            st.caption(f"**{df_clean.shape[0]:,} dòng** x **{df_clean.shape[1]} cột** "
                       f"(ban đầu {stats['rows_before']:,} dòng x {stats['cols_before']} cột; giữ nguyên toàn bộ các cột).")
            st.dataframe(df_clean.head(50))
            st.download_button(
                label="Tải file_cleaned.csv",
                data=df_clean.to_csv(index=False).encode("utf-8-sig"),
                file_name="file_cleaned.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

    # ---- Tab 3: trực quan hóa thông tin & AI Insights ----
    with tab3:
        if not prep:
            st.info(
                "💡 Vui lòng cấu hình ở thanh bên trái và bấm **'Tiền xử lý dữ liệu'**"
                " trước khi xem trực quan hóa."
            )
        else:
            if not prep_ready:
                st.warning(
                    "⚠️ Dữ liệu hoặc cấu hình đã thay đổi. Bấm lại **'Tiền xử lý dữ"
                    " liệu'** để cập nhật biểu đồ."
                )

            import importlib
            import llm_insights
            importlib.reload(llm_insights)
            from llm_insights import (
                detect_dataset_domain,
                extract_categorical_summary,
                extract_corr_summary,
                extract_numeric_summary,
                extract_target_summary,
                extract_time_summary,
            )

            df_clean = prep["file_cleaned"]
            roles_view = prep.get("roles_view")
            if roles_view is None:
                roles_view, _ = classify_cached(df_clean, target, use_ai)
            roles_after = dict(zip(roles_view["column"], roles_view["role"]))
            df_viz = df_clean[[c for c in df_clean.columns if roles_after.get(c) != "drop" or c == target]]
            VIZ_ROLES.clear()
            VIZ_ROLES.update({c: roles_after[c] for c in df_viz.columns if c in roles_after})

            st.subheader("Phân loại cột (đồng bộ với bước Tiền xử lý)")
            def _ve(c, r):
                if r == "drop" and c != target:
                    return "Không (nên bỏ)"
                return "Không (mã định danh/văn bản)" if r in ("id", "text") else "Có"

            st.dataframe(pd.DataFrame(
                {
                    "vai trò": roles_view["role"].map(ROLE_VI).values,
                    "độ tin cậy": roles_view["confidence"].values,
                    "vai trò (luật cố định)": roles_view["rule_role"].map(ROLE_VI).values,
                    "điều chỉnh": roles_view["dieu_chinh"].values if "dieu_chinh" in roles_view.columns else "",
                    "dùng để vẽ": [_ve(c, r) for c, r in zip(roles_view["column"], roles_view["role"])],
                },
                index=roles_view["column"].values,
            ).style.format({"độ tin cậy": "{:.0%}"}, na_rep="-"))
            _gone = [c for c in df_clean.columns if c not in df_viz.columns]
            st.caption("Biểu đồ vẽ trên dữ liệu đã tiền xử lý."
                       + (" Cột bị loại khỏi biểu đồ (vai trò 'nên bỏ'): " + ", ".join(_gone) if _gone else ""))

            _ok, _why = draco_ready()
            if not _ok:
                st.info(
                    f"Chưa dùng được Draco ({_why}). Toàn bộ biểu đồ tạm vẽ bằng"
                    " matplotlib."
                )

            # Tự động phân loại lĩnh vực / chủ đề của file CSV để định hướng AI Insights sát thực tế
            domain_ctx = detect_dataset_domain(df_clean, file_name=uploaded.name, target=target)
            kw_txt = (", ".join(domain_ctx["matched_keywords"])) if domain_ctx["matched_keywords"] else "phân tích cấu trúc cột"
            st.markdown(
                f'<div class="ai-insight-box">📂 <b>Phân loại lĩnh vực dữ liệu tự động:</b> {domain_ctx["domain"]} '
                f'<br><span style="font-size:0.9em;color:#4B5563;">Dấu hiệu nhận diện ({kw_txt}) — AI sẽ phân tích biểu đồ theo hướng <i>{domain_ctx["focus"]}</i>.</span></div>',
                unsafe_allow_html=True,
            )

            num_opts, cat_opts, dt_opts = viz_numeric_cols(df_viz), viz_cat_cols(df_viz), get_date_cols(df_viz)
            measure = pick_measure(df_viz, target, task)

            # 1. Cột mục tiêu + AI Insight
            if target_ok and target in df_viz.columns:
                st.subheader("Cột mục tiêu")
                plot_target(df_viz, target, task)
                render_ai_insight_button(
                    btn_label="Phân tích cột mục tiêu bằng AI",
                    state_key="ins_target",
                    chart_type=f"Phân phối cột mục tiêu '{target}' ({task})",
                    summary_fn=lambda: extract_target_summary(df_viz, target, task, CLS),
                    api_key=api_key_input,
                    model_name=llm_model,
                    domain_context=domain_ctx,
                )

            # 2. Phân phối (Histogram & Boxplot) + AI Insight
            st.subheader("Phân phối (histogram và boxplot)")
            plot_numeric(df_viz)
            plot_boxplots(df_viz)
            if num_opts:
                render_ai_insight_button(
                    btn_label="Phân tích phân phối cột số bằng AI",
                    state_key="ins_num",
                    chart_type="Phân phối Histogram và Boxplot của các cột số liên tục",
                    summary_fn=lambda: extract_numeric_summary(df_viz, num_opts, target=target),
                    api_key=api_key_input,
                    model_name=llm_model,
                    domain_context=domain_ctx,
                )

            # 3. So sánh & Cấu trúc thành phần + AI Insight
            st.subheader("So sánh (biểu đồ cột)")
            plot_categorical(df_viz)
            plot_compare(df_viz, measure)

            st.subheader("Cấu trúc thành phần (donut)")
            plot_composition(df_viz)
            if cat_opts:
                render_ai_insight_button(
                    btn_label="Phân tích các nhóm phân loại bằng AI",
                    state_key="ins_cat",
                    chart_type="Biểu đồ so sánh nhóm và cấu trúc thành phần (cột phân loại)",
                    summary_fn=lambda: extract_categorical_summary(df_viz, cat_opts, measure, target=target),
                    api_key=api_key_input,
                    model_name=llm_model,
                    domain_context=domain_ctx,
                )

            # 4. Mối quan hệ & Tương quan + AI Insight
            st.subheader("Mối quan hệ (biểu đồ phân tán)")
            plot_corr(df_viz)
            plot_scatter_pairs(df_viz)
            if target_ok and target in df_viz.columns:
                st.markdown("**Mối quan hệ với cột mục tiêu**")
                plot_vs_target(df_viz, target, task)
            if len(num_opts) >= 2:
                render_ai_insight_button(
                    btn_label="Phân tích tương quan & mối quan hệ bằng AI",
                    state_key="ins_corr",
                    chart_type="Ma trận tương quan, biểu đồ phân tán và liên hệ với cột mục tiêu",
                    summary_fn=lambda: extract_corr_summary(df_viz, num_opts, target, task, CLS),
                    api_key=api_key_input,
                    model_name=llm_model,
                    domain_context=domain_ctx,
                )

            # 5. Xu hướng thời gian + AI Insight
            if dt_opts:
                st.subheader("Xu hướng thời gian (biểu đồ đường)")
                plot_datetime(df_viz, dt_opts, measure=measure)
                render_ai_insight_button(
                    btn_label="Phân tích xu hướng thời gian bằng AI",
                    state_key="ins_time",
                    chart_type=f"Biểu đồ xu hướng chuỗi thời gian ({dt_opts[0]})",
                    summary_fn=lambda: extract_time_summary(df_viz, dt_opts[0], measure, target=target),
                    api_key=api_key_input,
                    model_name=llm_model,
                    domain_context=domain_ctx,
                )

            if dt_opts and cat_opts:
                st.subheader("Xu hướng thời gian theo nhóm")
                st.caption("Mỗi nhóm của một cột phân loại là một đường.")
                g1, g2, g3 = st.columns(3)
                d_col = g1.selectbox("Cột ngày", dt_opts)
                g_opts = [c for c in cat_opts if c != d_col]
                if g_opts:
                    g_col = g2.selectbox("Chia theo nhóm của cột", g_opts)
                    m_col = g3.selectbox("Giá trị theo dõi", ["(Số dòng)"] + num_opts)
                    g4, g5 = st.columns(2)
                    top_n = g4.slider("Số nhóm hiển thị", 2, 10, 5)
                    other = g5.checkbox("Gộp các nhóm còn lại thành 'Khác'", value=True)
                    plot_datetime_by_group(df_viz, d_col, g_col, m_col, top_n, other)
                else:
                    st.caption("Chưa có cột phân loại khác để chia nhóm.")


if __name__ == "__main__":
    main()