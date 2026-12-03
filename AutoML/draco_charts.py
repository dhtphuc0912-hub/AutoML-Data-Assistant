"""
Gợi ý biểu đồ bằng Draco 2 (engine gợi ý biểu đồ mã nguồn mở của nhóm nghiên cứu CMU/UW), chạy chung
môi trường Python 3.11 với PyCaret và Streamlit.

Cài đặt (đúng thứ tự):
    pip install draco==2.0.1
    pip install clingo==5.7.1      # draco 2.0.1 lỗi với clingo 5.8, nên ghim lại bản 5.7.1

Cách dùng:
    from draco_charts import check_draco, recommend_charts
    ok, msg = check_draco()
    charts = recommend_charts(df, ["Age", "Fare"], kinds={"Age": "numeric", "Fare": "numeric"})
    for c in charts: st.altair_chart(c["chart"]); st.caption(c["mo_ta"])
"""
import warnings

import pandas as pd

MARK_VI = {
    "point": "Biểu đồ điểm / phân tán",
    "tick": "Biểu đồ vạch (strip plot)",
    "bar": "Biểu đồ cột",
    "line": "Biểu đồ đường",
    "area": "Biểu đồ vùng",
    "rect": "Biểu đồ nhiệt (heatmap)",
    "text": "Bảng chữ",
}
AGG_VI = {"count": "đếm số dòng", "mean": "trung bình", "sum": "tổng", "median": "trung vị",
          "min": "nhỏ nhất", "max": "lớn nhất", "stdev": "độ lệch chuẩn"}
CHANNEL_VI = {"x": "trục x", "y": "trục y", "color": "màu", "size": "kích thước", "shape": "hình dạng",
              "text": "chữ", "detail": "chi tiết"}

_cache = {}


def check_draco():
    """Trả về (dùng được không, thông báo lỗi)."""
    try:
        import clingo
        import draco  # noqa: F401
    except ImportError as e:
        return False, f"chưa cài thư viện ({e.name}). Chạy: pip install draco==2.0.1 rồi pip install clingo==5.7.1"
    major_minor = tuple(int(x) for x in clingo.__version__.split(".")[:2])
    if major_minor >= (5, 8):
        return False, "phiên bản clingo quá mới so với draco 2.0.1. Chạy: pip install clingo==5.7.1"
    return True, ""


def _engine():
    if "d" not in _cache:
        from draco import Draco
        from draco.renderer import AltairRenderer

        _cache["d"] = Draco()
        _cache["r"] = AltairRenderer()
    return _cache["d"], _cache["r"]


MAX_CATS = 15   # cột phân loại có nhiều nhóm hơn thì chỉ giữ các nhóm phổ biến nhất


def _prepare(df, fields, kinds):
    """Chuẩn bị dữ liệu cho Draco.
    - Ép kiểu theo vai trò cột.
    - Cột ngày: gom theo tháng (hoặc ngày) trước, vì vẽ từng ngày riêng lẻ không đọc được.
      Một mình cột ngày -> số dòng theo thời gian; ngày + cột số -> trung bình cột số theo thời gian.
    - Cột phân loại quá nhiều nhóm: chỉ giữ MAX_CATS nhóm phổ biến nhất.
    Trả về (data, names, ghi_chu, temporal): names ánh xạ tên kỹ thuật c0, c1... về tên hiển thị;
    temporal cho biết trường nào là thời gian đã gom ('M' theo tháng, 'D' theo ngày)."""
    fields = list(fields)
    sub = df[fields].copy()
    notes = []
    for f in fields:
        kind = kinds.get(f, "numeric" if pd.api.types.is_numeric_dtype(sub[f]) else "categorical")
        if kind == "numeric":
            sub[f] = pd.to_numeric(sub[f], errors="coerce")
        elif kind == "datetime":
            sub[f] = pd.to_datetime(sub[f], errors="coerce")
        else:
            sub[f] = sub[f].astype(str)
    date_f = [f for f in fields if kinds.get(f) == "datetime"]
    if date_f:
        d0 = date_f[0]
        other = [f for f in fields if f != d0]
        sub = sub.dropna(subset=[d0])
        if len(sub) < 5:
            return sub.iloc[0:0], {}, notes, {}
        freq = "M" if (sub[d0].max() - sub[d0].min()).days > 62 else "D"
        unit = "tháng" if freq == "M" else "ngày"
        period = sub[d0].dt.to_period(freq).dt.to_timestamp()
        num = [f for f in other if kinds.get(f) == "numeric"]
        if not other:
            agg = sub.groupby(period).size().rename("Số dòng").reset_index()
            agg.columns = [d0, "Số dòng"]
            notes.append(f"Cột ngày được gom theo {unit} và đếm số dòng.")
            names = {"c0": d0, "c1": "Số dòng"}
            agg.columns = ["c0", "c1"]
            return agg, names, notes, {"c0": freq}
        if num:
            agg = sub.groupby(period)[num[0]].mean().reset_index()
            agg.columns = ["c0", "c1"]
            notes.append(f"Cột ngày được gom theo {unit}, giá trị là trung bình của {num[0]}.")
            return agg, {"c0": d0, "c1": f"Trung bình {num[0]}"}, notes, {"c0": freq}
    for f in fields:
        if kinds.get(f, "categorical") not in ("numeric", "datetime") and sub[f].nunique() > MAX_CATS:
            top = sub[f].value_counts().head(MAX_CATS).index
            sub = sub[sub[f].isin(top)]
            notes.append(f"Cột '{f}' có nhiều nhóm, chỉ hiện {MAX_CATS} nhóm phổ biến nhất.")
    sub = sub.dropna()
    names = {f"c{i}": f for i, f in enumerate(fields)}
    inv = {v: k for k, v in names.items()}
    return sub.rename(columns=inv), names, notes, {}


def _retitle(vl, names):
    """Đổi tên trường kỹ thuật (c0, c1...) về tên cột thật và việt hóa tiêu đề trục/chú giải."""
    if isinstance(vl, dict):
        field = vl.get("field")
        if "title" not in vl:
            agg = vl.get("aggregate")
            if agg == "count":
                vl["title"] = "Số dòng"
            elif field in names and agg in AGG_VI:
                vl["title"] = f"{AGG_VI[agg].capitalize()} {names[field]}"
            elif field in names and vl.get("bin"):
                vl["title"] = f"{names[field]} (chia khoảng)"
            elif field in names:
                vl["title"] = names[field]
        for v in vl.values():
            _retitle(v, names)
    elif isinstance(vl, list):
        for v in vl:
            _retitle(v, names)


def _fix_temporal(vl, temporal):
    """Cột thời gian đã gom theo tháng/ngày: hiện nhãn ngắn (MM/YYYY) thay vì cả mốc giờ.
    Giá trị đã gom (c1) luôn là số liên tục, tránh Draco coi là nhóm rời rạc."""
    if not temporal:
        return
    if isinstance(vl, dict):
        f = vl.get("field")
        if f == "c1" and "type" in vl:
            vl["type"] = "quantitative"
            vl.pop("bin", None)
        if f in temporal and "type" in vl:
            by_month = temporal[f] == "M"
            vl["type"] = "ordinal"
            vl["timeUnit"] = "yearmonth" if by_month else "yearmonthdate"
            vl["axis"] = {"format": "%m/%Y" if by_month else "%d/%m/%Y", "labelAngle": -45}
        for v in vl.values():
            _fix_temporal(v, temporal)
    elif isinstance(vl, list):
        for v in vl:
            _fix_temporal(v, temporal)


def _with_height(chart, h):
    """Đặt chiều cao để biểu đồ không bị bẹp. Biểu đồ nhiều ô (facet) không có tham số height
    (Altair chỉ báo lỗi lúc vẽ chứ không báo ngay), nên bỏ qua loại này."""
    import altair as alt

    if isinstance(chart, alt.FacetChart):
        return chart
    return chart.properties(height=h)


def _describe(spec, names):
    try:
        mark = spec["view"][0]["mark"][0]
    except (KeyError, IndexError):
        return "Biểu đồ"
    parts = []
    for e in mark.get("encoding", []):
        ch = CHANNEL_VI.get(e.get("channel"), e.get("channel"))
        field = names.get(e.get("field"))
        agg = AGG_VI.get(e.get("aggregate"))
        if e.get("binning"):
            parts.append(f"{field} chia khoảng ({ch})")
        elif agg and field:
            parts.append(f"{agg} {field} ({ch})")
        elif agg:
            parts.append(f"{agg} ({ch})")
        elif field:
            parts.append(f"{field} ({ch})")
    return f"{MARK_VI.get(mark.get('type'), mark.get('type'))}: " + ", ".join(parts)


def recommend_charts(df, fields, kinds=None, task="summary", n=3, max_rows=20000, marks=None, agg=None):
    """Gợi ý n biểu đồ tốt nhất (chi phí thấp nhất) cho 1 hoặc 2 cột.

    kinds: {tên cột: 'numeric' | 'categorical' | 'datetime'} (lấy từ vai trò cột do AI nhận diện).
    task:  'summary' (nhìn tổng quan/phân phối) hoặc 'value' (đọc giá trị từng điểm).
    marks: chỉ cho phép các loại mark này (vd ("line", "area") cho xu hướng thời gian, ("bar",) cho so sánh/phân phối,
           ("point",) cho mối quan hệ), để biểu đồ đúng quy ước theo mục đích. None = Draco tự do chọn.
    agg:   chỉ cho phép phép tổng hợp này (vd "mean") ngoài "count". None = Draco tự do chọn.
    Mỗi kết quả: {chart, mo_ta, chi_phi, mark, ghi_chu}.
    """
    import altair as alt
    from draco import answer_set_to_dict, dict_to_facts, schema_from_dataframe

    kinds = kinds or {}
    fields = list(dict.fromkeys(fields))
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    data, names, notes, temporal = _prepare(df, fields, kinds)
    if len(data) < 3 or not names:
        return []
    # Draco không nhận cột chỉ có một giá trị (entropy bằng 0): không có gì để vẽ
    if any(data[c].nunique() < 2 for c in data.columns):
        return []

    d, renderer = _engine()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        facts = dict_to_facts(schema_from_dataframe(data))
    ids = list(names)
    has_num_or_date = any(kinds.get(f) in ("numeric", "datetime") for f in fields)
    spec = list(facts) + ["entity(view,root,v0).", "entity(mark,v0,m0).", f"attribute(task,root,{task})."]
    for i, c in enumerate(ids):
        spec += [f"entity(encoding,m0,e{i}).", f"attribute((encoding,field),e{i},{c})."]
    spec += [f"allowed({c})." for c in ids]
    spec += [
        ":- attribute((encoding,field),_,F), not allowed(F).",    # chỉ dùng các cột đã chọn
        # số kênh mã hóa tối đa: 2 cột cần 2 kênh, riêng hai cột phân loại cho thêm 1 kênh để biểu diễn số lượng
        f":- #count {{ E : entity(encoding,m0,E) }} > {3 if (len(ids) == 2 and not has_num_or_date) else 2}.",
        ":- attribute((encoding,channel),_,row).",                # không chia nhiều ô nhỏ (facet), khó đọc
        ":- attribute((encoding,channel),_,column).",
        ":- attribute((encoding,channel),_,facet).",
        ":- #count { M : entity(mark,v0,M) } > 1.",               # chỉ một lớp biểu đồ
        ":- attribute((mark,type),_,tick).",                      # biểu đồ vạch/strip: khó đọc, hay thành dải mờ
        ":- attribute((mark,type),_,text).",
    ]
    spec += ["used(F) :- attribute((encoding,field),_,F).", ":- allowed(F), not used(F)."]   # phải dùng đủ các cột đã chọn
    if marks:
        spec += [f":- attribute((mark,type),_,{m})." for m in ("point", "bar", "line", "area", "rect") if m not in marks]
    if agg:
        spec += [f":- attribute((encoding,aggregate),_,A), A != {agg}, A != count."]
    has_date = any(kinds.get(f) == "datetime" for f in fields)
    if len(ids) == 1 or has_date:
        # một cột: phải là biểu đồ tổng hợp (đếm, chia khoảng); có cột ngày: không vẽ từng điểm rời rạc
        # mà dùng đường/vùng/cột để thấy xu hướng theo thời gian
        spec += [":- attribute((mark,type),_,point)."]

    out = []
    for m in d.complete_spec(spec, n):
        sp = answer_set_to_dict(m.answer_set)
        chart = renderer.render(spec=sp, data=data)
        vl = chart.to_dict()
        _retitle(vl, names)
        _fix_temporal(vl, temporal)
        # Tái tạo biểu đồ từ dict rồi gán lại trực tiếp dataframe, để dữ liệu luôn đi kèm biểu đồ
        # (một số phiên bản Altair làm mất dữ liệu nhúng sau from_dict)
        final_chart = alt.Chart.from_dict(vl)
        final_chart.data = data
        out.append({
            "chart": _with_height(final_chart, 260),
            "mo_ta": _describe(sp, names),
            "chi_phi": m.cost[0] if isinstance(m.cost, (list, tuple)) else m.cost,
            "mark": sp["view"][0]["mark"][0].get("type"),
            "ghi_chu": notes,
        })
    return out