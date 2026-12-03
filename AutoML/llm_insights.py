"""
Module tự động phân loại lĩnh vực của file CSV (Domain Classification), trích xuất số liệu tóm tắt
từ từng biểu đồ và gọi Gemini API để sinh nhận xét thực tiễn (Business & Real-world Insights).

Cài đặt thư viện:
    pip install google-genai
"""
import json
import os
import re
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D").lower()


# ----------------------------------------------------------------------
# 1. Tự động phân loại lĩnh vực / chủ đề của file CSV (Dataset Domain Classifier)
# ----------------------------------------------------------------------

DOMAIN_RULES = [
    # 1. Nông nghiệp, lâm nghiệp và thủy sản
    (
        "Nông nghiệp, Lâm nghiệp & Thủy sản (Agriculture / Forestry / Fisheries)",
        {
            "agriculture", "agricultural", "farm", "farmer", "crop", "crop_yield",
            "yield", "harvest", "seed", "fertilizer", "irrigation", "soil",
            "livestock", "cattle", "poultry", "pig", "cow", "animal",
            "fish", "fishery", "aquaculture", "seafood", "shrimp",
            "forest", "forestry", "tree", "timber", "wood", "pesticide",
            "nongnghiep", "trongtrot", "caytrong", "nangsuat", "mua",
            "hatgiong", "phanbon", "tuoi", "dat", "chan nuoi", "channuoi",
            "gia suc", "giasuc", "gia cam", "giacam", "thuysan",
            "nuoitrong", "thuhoach", "lamnghiep", "rung", "go",
        },
        "tập trung vào năng suất cây trồng/vật nuôi, điều kiện canh tác, "
        "sản lượng thu hoạch, dịch bệnh nông nghiệp và tối ưu hóa tài nguyên",
    ),

    # 2. Khai khoáng và dầu khí
    (
        "Khai khoáng & Dầu khí (Mining / Oil / Gas / Geology)",
        {
            "mining", "mine", "mineral", "ore", "coal", "copper", "gold",
            "iron", "lithium", "drilling", "well", "oil", "petroleum",
            "gas", "crude", "reservoir", "geology", "geological",
            "exploration", "extraction", "excavation", "blast",
            "mineral_grade", "ore_grade", "depth", "pressure", "rig",
            "khaikhoang", "khoangsan", "quang", "than", "dong", "vang",
            "daukhi", "dau_tho", "khidott", "gieng_khoan", "di_chat",
            "thamdo", "khaithac", "hammo", "trul uong", "truluong",
        },
        "tập trung vào trữ lượng tài nguyên, chất lượng quặng, hiệu suất khai thác, "
        "đặc điểm địa chất và an toàn vận hành",
    ),

    # 3. Công nghiệp chế biến, chế tạo
    (
        "Công nghiệp chế biến & Chế tạo (Manufacturing / Industrial)",
        {
            "manufacturing", "factory", "production", "product_line",
            "machine", "machinery", "equipment", "assembly", "component",
            "material", "raw_material", "batch", "process", "throughput",
            "defect", "defective", "quality", "inspection", "scrap",
            "downtime", "maintenance", "cycle_time", "capacity",
            "semiconductor", "electronics", "automotive", "textile",
            "garment", "steel", "plastic", "chemical", "food_processing",
            "sanxuat", "chetao", "nhamay", "maymoc", "thietbi",
            "nguyenlieu", "quytrinh", "congdoan", "loisanpham",
            "hangloi", "kiemtra", "chatluong", "baotri", "nangsuat",
            "thoigian_chuky", "dungmay", "linhkien", "daychuyen",
        },
        "tập trung vào năng suất sản xuất, tỷ lệ lỗi, chất lượng sản phẩm, "
        "thời gian dừng máy, hiệu suất thiết bị và tối ưu hóa quy trình",
    ),

    # 4. Năng lượng và điện lực
    (
        "Năng lượng & Điện lực (Energy / Electricity / Renewables)",
        {
            "energy", "electricity", "electric", "power", "voltage",
            "current", "watt", "kilowatt", "kwh", "consumption",
            "generation", "power_plant", "solar", "wind_power",
            "renewable", "turbine", "panel", "photovoltaic", "battery",
            "storage", "grid", "transformer", "load", "demand",
            "outage", "voltage_level", "frequency", "hydropower",
            "nangluong", "dien", "dienap", "dongdien", "congsuat",
            "tieuthu_dien", "sanluong_dien", "nhamay_dien",
            "dienmat troi", "dienmattroi", "diengio", "thuydien",
            "pin", "luutru", "luoitien", "trambienap", "matdien",
        },
        "tập trung vào nhu cầu tiêu thụ năng lượng, hiệu suất phát điện, "
        "dự báo phụ tải, hiệu quả năng lượng tái tạo và độ tin cậy của lưới điện",
    ),

    # 5. Cấp nước và xử lý chất thải
    (
        "Cấp nước & Xử lý chất thải (Water / Wastewater / Recycling)",
        {
            "water", "wastewater", "sewage", "treatment", "water_quality",
            "ph", "turbidity", "chlorine", "chloride", "dissolved_oxygen",
            "bod", "cod", "waste", "garbage", "recycling", "recycle",
            "landfill", "disposal", "solid_waste", "flow_rate",
            "water_level", "contamination", "filtration", "purification",
            "capnuoc", "nuocthai", "xulynuoc", "nuocsach", "chatthai",
            "rac", "taiche", "baibac", "luuluong", "mucnuoc",
            "chatluongnuoc", "locnuoc", "xulychatthai", "onuoc",
        },
        "tập trung vào chất lượng nguồn nước, hiệu quả xử lý, lưu lượng, "
        "mức độ ô nhiễm, lượng chất thải và hiệu suất tái chế",
    ),

    # 6. Xây dựng và kiến trúc
    (
        "Xây dựng & Kiến trúc (Construction / Architecture / Civil Engineering)",
        {
            "construction", "building", "architecture", "architect",
            "contractor", "project", "blueprint", "floor", "foundation",
            "concrete", "cement", "steel", "beam", "column", "structure",
            "material_cost", "labor_cost", "construction_cost",
            "project_duration", "completion", "progress", "safety",
            "site", "renovation", "bridge", "road_construction",
            "xaydung", "kientruc", "congtrinh", "nhathau", "duan",
            "san", "mong", "betong", "ximang", "ketcau", "vattu",
            "chiphi_xaydung", "tiendo", "hoanthanh", "antoan",
            "cau", "duong", "dutoan", "nghiemthu", "dientich_san",
        },
        "tập trung vào chi phí và tiến độ công trình, chất lượng vật liệu, "
        "an toàn lao động, hiệu quả dự án và dự báo chậm tiến độ",
    ),

    # 7. Bất động sản
    (
        "Bất động sản & Nhà ở (Real Estate / Housing / Property)",
        {
            "real_estate", "property", "house", "housing", "home",
            "apartment", "condo", "bedroom", "bathroom", "garage",
            "lot", "sqft", "square_feet", "living_area", "floor_area",
            "land_area", "house_price", "sale_price", "rent", "rental",
            "mortgage", "neighborhood", "zipcode", "property_type",
            "year_built", "renovation_year", "listing", "latitude",
            "longitude", "batdongsan", "nha", "canho", "phongngu",
            "phongtam", "dientich", "giaban", "giathue", "giadat",
            "giatrinha", "thechap", "khuvuc", "phuong", "quan",
            "namxaydung", "loaibatdongsan", "vitri",
        },
        "tập trung vào định giá nhà đất, ảnh hưởng của vị trí và tiện ích, "
        "xu hướng giá, nhu cầu thuê/mua và hiệu quả đầu tư bất động sản",
    ),

    # 8. Thương mại, bán hàng và bán lẻ
    (
        "Kinh doanh, Bán hàng & Thương mại điện tử (Sales / E-commerce / Retail)",
        {
            "price", "gia", "revenue", "doanhthu", "sales", "order",
            "donhang", "invoice", "hoadon", "product", "sanpham",
            "item", "quantity", "soluong", "discount", "giamgia",
            "profit", "loinhuan", "cost", "chiphi", "store", "cuahang",
            "shop", "cart", "shipping", "payment", "amount", "total",
            "customer", "khachhang", "brand", "category", "sku",
            "retail", "wholesale", "inventory", "stock_level",
            "refund", "return", "basket", "purchase", "transaction",
            "sell", "seller", "buyer", "unit_price", "order_date",
            "baonhiu", "hangton", "tonkho", "banle", "banbuon",
            "nhaphang", "xuatkho", "donhang", "giavon",
        },
        "tập trung vào hiệu quả doanh thu, hành vi mua sắm, sản phẩm chủ lực, "
        "giá bán, tỷ suất lợi nhuận và tối ưu hóa tồn kho",
    ),

    # 9. Vận tải và logistics
    (
        "Vận tải & Logistics (Transportation / Logistics / Supply Chain)",
        {
            "transportation", "transport", "logistics", "shipment",
            "shipping", "delivery", "carrier", "freight", "cargo",
            "warehouse", "fleet", "vehicle", "truck", "driver",
            "route", "distance", "travel_time", "arrival_time",
            "departure_time", "delay", "fuel", "fuel_consumption",
            "load_weight", "capacity", "package", "parcel",
            "tracking", "dispatch", "supply_chain", "lead_time",
            "vantai", "giaohang", "vanchuyen", "khohang", "khoiluong",
            "tuyenduong", "quangduong", "thoigian_giao", "trehen",
            "nhienlieu", "laixe", "phuongtien", "donvanchuyen",
            "chuoicungung", "thoigian_vanchuyen",
        },
        "tập trung vào thời gian giao hàng, chi phí vận chuyển, tối ưu tuyến đường, "
        "quản lý đội xe, dự báo chậm trễ và hiệu quả chuỗi cung ứng",
    ),

    # 10. Du lịch, khách sạn và nhà hàng
    (
        "Du lịch, Khách sạn & Nhà hàng (Tourism / Hospitality / Restaurant)",
        {
            "tourism", "tourist", "travel", "destination", "hotel",
            "booking", "reservation", "checkin", "checkout", "guest",
            "room_type", "occupancy", "cancellation", "restaurant",
            "menu", "dish", "food", "meal", "table", "waiter",
            "wait_time", "tip", "review", "rating", "hospitality",
            "tour", "itinerary", "visitor", "seasonality",
            "dulich", "khachsan", "datphong", "luutru", "khach",
            "nhahang", "monan", "thucdon", "dichvu", "huyphong",
            "congsuat_phong", "luotkhach", "diemden", "chitieu",
            "thoigian_cho", "danhgia",
        },
        "tập trung vào nhu cầu du lịch, công suất phòng, tỷ lệ hủy đặt chỗ, "
        "mức chi tiêu, chất lượng dịch vụ và sự hài lòng của khách",
    ),

    # 11. Tài chính, ngân hàng và bảo hiểm
    (
        "Tài chính, Ngân hàng & Đầu tư (Finance / Banking / Stock / Insurance)",
        {
            "stock", "cophieu", "open", "close", "high", "low", "volume",
            "loan", "vay", "credit", "tindung", "debit", "balance",
            "sodu", "interest", "laisuat", "tax", "thue", "income",
            "thunhap", "asset", "taisan", "debt", "no", "default",
            "claim", "baohiem", "insurance", "premium", "dividend",
            "market", "portfolio", "currency", "exchange", "bank",
            "transaction", "fraud", "risk", "payment", "mortgage",
            "deposit", "withdrawal", "cashflow", "profit", "return",
            "interest_rate", "credit_score", "policy", "investment",
            "giaodich", "giaodich_gianlan", "rro", "taichinh",
            "nganhang", "chungkhoan", "laisuat", "khoanvay",
            "no_xau", "tiengui", "ruttien", "dongtien", "dautu",
        },
        "tập trung vào dòng tiền, rủi ro tín dụng, gian lận giao dịch, "
        "hiệu quả đầu tư, khả năng sinh lời và hành vi tài chính",
    ),

    # 12. Kế toán, kiểm toán và thuế
    (
        "Kế toán, Kiểm toán & Thuế (Accounting / Auditing / Tax)",
        {
            "accounting", "account", "ledger", "journal", "bookkeeping",
            "balance_sheet", "income_statement", "cash_flow_statement",
            "debit", "credit", "accounts_payable", "accounts_receivable",
            "expense", "revenue", "reconciliation", "audit", "auditor",
            "tax", "tax_rate", "tax_return", "vat", "invoice",
            "payable", "receivable", "fiscal_year", "budget",
            "financial_report", "compliance", "variance",
            "ketoan", "kiemtoan", "thue", "so_cai", "buttoan",
            "bangcandoi", "baocaotaichinh", "chiphiketoan",
            "congno", "phaithu", "phaitra", "doichieu",
            "quyettoanthue", "ngansach", "namtaichinh",
        },
        "tập trung vào tính chính xác của báo cáo, biến động chi phí, "
        "công nợ, phát hiện giao dịch bất thường và tuân thủ thuế",
    ),

    # 13. Quản trị và phân tích kinh doanh
    (
        "Quản trị & Phân tích doanh nghiệp (Business Management / BI)",
        {
            "business", "company", "organization", "department",
            "strategy", "kpi", "okr", "performance", "productivity",
            "operation", "operational", "efficiency", "objective",
            "target", "forecast", "budget", "cost_center", "workflow",
            "process", "revenue", "profit", "margin", "growth",
            "market_share", "business_unit", "benchmark", "dashboard",
            "quantri", "doanhnghiep", "tochuc", "phongban",
            "chienluoc", "hieusuat", "nangsuat", "muctieu",
            "danhgia", "vanhanh", "tangtruong", "thitruong",
            "thiphan", "quytrinh", "hieuqua", "chitieukinhdoanh",
        },
        "tập trung vào hiệu suất vận hành, KPI, tăng trưởng, cơ cấu chi phí, "
        "lợi nhuận và hỗ trợ ra quyết định kinh doanh",
    ),

    # 14. Marketing và quảng cáo
    (
        "Marketing & Quảng cáo (Marketing / Advertising / Campaign Analytics)",
        {
            "marketing", "campaign", "chiendich", "advertising",
            "advertisement", "ad", "quangcao", "impression", "click",
            "clicks", "ctr", "cpc", "cpm", "cpa", "conversion",
            "conversions", "lead", "leads", "funnel", "reach",
            "engagement", "roas", "roi", "acquisition", "attribution",
            "keyword", "seo", "sem", "organic", "paid", "budget",
            "marketing_channel", "landing_page", "email_open",
            "tylechuyendoi", "ngansachquangcao", "luotnhap",
            "luot_hienthi", "khachhangtiemnang", "tiep_thi",
            "tiep_can", "hieusuat_chiendich",
        },
        "tập trung vào hiệu quả chiến dịch, chi phí thu hút khách hàng, "
        "tỷ lệ chuyển đổi, lợi tức quảng cáo và phân bổ ngân sách",
    ),

    # 15. Bán hàng, CRM và chăm sóc khách hàng
    (
        "Bán hàng & Chăm sóc khách hàng (Sales / CRM / Customer Service)",
        {
            "crm", "customer", "customer_id", "client", "account_manager",
            "salesperson", "sales_rep", "sales_stage", "pipeline",
            "opportunity", "lead", "prospect", "deal", "quota",
            "sales_target", "close_date", "win", "lost", "churn",
            "retention", "loyalty", "satisfaction", "nps", "csat",
            "support_ticket", "ticket", "complaint", "response_time",
            "resolution_time", "call_center", "contact",
            "khachhang", "nhanvienbanhang", "tuvan", "chotdon",
            "cohoi_banhang", "tiem_nang", "khieunai",
            "hotrokhachhang", "hailong", "giuchan", "roibo",
            "thoigian_phanhoi", "thoigian_xuly",
        },
        "tập trung vào tỷ lệ chốt đơn, giá trị khách hàng, giữ chân khách hàng, "
        "chất lượng dịch vụ và tối ưu hóa quy trình bán hàng",
    ),

    # 16. Nhân sự và tuyển dụng
    (
        "Nhân sự & Tuyển dụng (HR / Human Resources / Recruitment)",
        {
            "employee", "employee_id", "nhanvien", "salary", "luong",
            "wage", "attrition", "nghiviec", "turnover", "department",
            "phongban", "job", "congviec", "role", "performance",
            "hieusuat", "promotion", "employee_satisfaction",
            "engagement", "tenure", "hire_date", "termination_date",
            "recruitment", "candidate", "applicant", "resume",
            "education", "experience", "training", "attendance",
            "overtime", "absence", "headcount", "benefit", "bonus",
            "payroll", "work_hours", "retirement", "hiring",
            "tuyendung", "ungvien", "kinhnghiem", "hocvan",
            "thamnien", "ngayvaolam", "ngaynghiviec", "tangluong",
            "thuong", "phucloi", "chamcong", "tangca", "nghiphep",
        },
        "tập trung vào năng suất lao động, tuyển dụng, chế độ đãi ngộ, "
        "mức độ gắn bó, nghỉ việc và hiệu quả đào tạo nhân viên",
    ),

    # 17. Giáo dục và đào tạo
    (
        "Giáo dục & Đào tạo (Education / Academic / E-learning)",
        {
            "student", "sinhvien", "hocsinh", "school", "truong",
            "class", "lop", "grade", "diem", "score", "exam", "thi",
            "gpa", "teacher", "giaovien", "education", "hocvan",
            "degree", "course", "monhoc", "training", "daotao",
            "assignment", "homework", "attendance", "absent",
            "enrollment", "graduation", "dropout", "completion",
            "learning", "semester", "tuition", "scholarship",
            "study_hours", "test_score", "pass", "fail",
            "diemthi", "diemtrungbinh", "chuyencan", "dethi",
            "ketqua_hoc_tap", "totnghiep", "bohoc", "hoanthanh_khoahoc",
            "thoigianhoctap", "hocluc", "hanhkiem",
        },
        "tập trung vào kết quả học tập, nguy cơ bỏ học, mức độ chuyên cần, "
        "hiệu quả đào tạo và các yếu tố liên quan đến thành tích học sinh",
    ),

    # 18. Y tế và chăm sóc sức khỏe
    (
        "Y tế & Chăm sóc sức khỏe (Healthcare / Medical / Clinical)",
        {
            "patient", "benhnhan", "disease", "benh", "diagnosis",
            "chandoan", "treatment", "dieutri", "drug", "thuoc",
            "dose", "lieuluong", "blood", "mau", "heart", "tim",
            "bmi", "glucose", "cholesterol", "symptom", "trieuchung",
            "survival", "hospital", "benhvien", "clinic", "cancer",
            "ungthu", "tumor", "injury", "chanthuong", "health",
            "suckhoe", "mortality", "blood_pressure", "heart_rate",
            "temperature", "oxygen", "spo2", "diagnosis_code",
            "admission", "discharge", "medical_record", "icu",
            "lab_result", "test_result", "prescription", "vital_sign",
            "benh_an", "ngaynhapvien", "ngayravien", "xetnghiem",
            "huyetap", "nhiptim", "duonghuyet", "donthuoc",
        },
        "tập trung vào đặc điểm bệnh nhân, chất lượng dịch vụ y tế, "
        "yếu tố nguy cơ và kết quả điều trị; kết quả dự đoán cần được "
        "chuyên gia y tế đánh giá",
    ),

    # 19. Dược phẩm và công nghệ sinh học
    (
        "Dược phẩm & Công nghệ sinh học (Pharmaceutical / Biotechnology / Genomics)",
        {
            "pharma", "pharmaceutical", "drug", "compound", "molecule",
            "molecular", "chemical_structure", "smiles", "inchi",
            "assay", "bioassay", "potency", "toxicity", "pharmacology",
            "pharmacokinetics", "pharmacodynamics", "dose_response",
            "gene", "genome", "genomics", "transcriptome", "protein",
            "amino_acid", "sequence", "dna", "rna", "mirna", "mutation",
            "variant", "expression", "cell", "cell_line", "culture",
            "biomarker", "biotechnology", "clinical_trial", "compound_id",
            "pubchem", "chembl", "pmid", "usubjid", "adsl", "subjid",
            "duocpham", "hoatchat", "phan_tu", "doc_tinh", "sinhhoc",
            "gen", "dotbien", "trinh_tu", "protein", "tebao",
            "sinhphantu", "thunghiem_lamsang", "sinhkhau",
        },
        "tập trung vào hoạt tính hợp chất, đặc tính sinh học, độc tính, "
        "biomarker, dữ liệu gene và hỗ trợ nghiên cứu/phát triển thuốc",
    ),

    # 20. Công nghệ thông tin và phần mềm
    (
        "Công nghệ thông tin & Phần mềm (IT / Software / Cybersecurity)",
        {
            "software", "application", "app", "system", "server",
            "computer", "cpu", "memory", "ram", "disk", "storage",
            "latency", "throughput", "uptime", "downtime", "error",
            "exception", "bug", "defect", "test_case", "test_result",
            "build", "deployment", "release", "version", "api",
            "request", "response", "http_status", "log", "event",
            "timestamp", "network", "ip_address", "port", "bandwidth",
            "packet_loss", "security", "vulnerability", "malware",
            "intrusion", "incident", "authentication", "authorization",
            "developer", "commit", "repository", "pull_request",
            "phanmem", "hethong", "maychu", "bo_nho", "loi",
            "nhatky", "mang", "baomat", "lohong", "truycap",
            "kiemthu", "phienban", "trienkhai", "yeucau_api",
        },
        "tập trung vào hiệu suất hệ thống, độ ổn định, lỗi phần mềm, "
        "chất lượng kiểm thử, độ tin cậy dịch vụ và phát hiện bất thường",
    ),

    # 21. AI, Machine Learning và khoa học dữ liệu
    (
        "AI, Machine Learning & Khoa học dữ liệu (AI / ML / Data Science)",
        {
            "machine_learning", "deep_learning", "artificial_intelligence",
            "model", "algorithm", "feature", "features", "target", "label",
            "prediction", "predict", "classification", "regression",
            "clustering", "embedding", "vector", "probability",
            "confidence", "accuracy", "precision", "recall", "f1",
            "auc", "roc", "rmse", "mae", "mse", "r2", "loss",
            "training", "validation", "testing", "dataset", "dataframe",
            "sample", "instance", "observation", "dimension",
            "hyperparameter", "epoch", "batch_size", "inference",
            "overfitting", "underfitting", "cross_validation",
            "data_science", "data_mining", "neural_network",
            "transformer", "token", "nlp", "computer_vision",
            "khoahocdulieu", "hoctmay", "tritue_nhantao",
            "du_doan", "phanloai", "hoiquy", "phan_cum",
            "nhan", "dac_trung", "danhgia_mohinh", "tap_huan_luyen",
        },
        "tập trung vào đặc trưng dữ liệu, chất lượng nhãn, lựa chọn mô hình, "
        "đánh giá hiệu năng, phát hiện rò rỉ dữ liệu và khả năng tổng quát hóa",
    ),

    # 22. Viễn thông và mạng truyền thông
    (
        "Viễn thông & Mạng truyền thông (Telecommunications / Networking)",
        {
            "telecom", "telecommunication", "network", "network_id",
            "cell_id", "tower", "base_station", "signal", "signal_strength",
            "rsrp", "rsrq", "sinr", "rssi", "bandwidth", "latency",
            "jitter", "packet_loss", "throughput", "5g", "4g", "lte",
            "gsm", "wifi", "wifi_signal", "call", "call_drop",
            "dropped_call", "handover", "roaming", "subscriber",
            "sim", "imei", "data_usage", "internet", "isp",
            "vien_thong", "song", "songdien", "tramphat", "tramsong",
            "cuocgoi", "roi_cuoc", "thuebao", "luongdulieu",
            "tocdomang", "chatluongmang", "matgoi", "do_tre",
        },
        "tập trung vào chất lượng kết nối, lưu lượng mạng, vùng phủ sóng, "
        "sự cố kết nối, mức độ sử dụng và trải nghiệm thuê bao",
    ),

    # 23. Truyền thông, báo chí và xuất bản
    (
        "Truyền thông, Báo chí & Xuất bản (Media / Journalism / Publishing)",
        {
            "media", "news", "news_article", "article", "headline",
            "title", "author", "journalist", "publisher", "publication",
            "newspaper", "magazine", "editor", "editorial", "source",
            "press", "broadcast", "television", "radio", "podcast",
            "website", "page_view", "unique_visitors", "read_time",
            "sentiment", "topic", "keyword", "language", "fake_news",
            "misinformation", "fact_check", "circulation", "subscription",
            "baochi", "tintuc", "tieude", "tacgia", "nhaxuatban",
            "bientap", "truyenthong", "luotdoc", "luotxem",
            "ngonngu", "chude", "tincay", "giatintuc",
        },
        "tập trung vào mức độ tiếp cận nội dung, chủ đề được quan tâm, "
        "tương tác độc giả, phân tích cảm xúc và xu hướng truyền thông",
    ),

    # 24. Giải trí, nghệ thuật, thể thao và trò chơi
    (
        "Giải trí, Nghệ thuật, Thể thao & Games (Entertainment / Sports / Gaming)",
        {
            "episode", "tap", "season", "mua", "movie", "phim", "film",
            "song", "baihat", "track", "artist", "nghesi", "album",
            "billboard", "player", "cauthu", "team", "doibong",
            "match", "trandau", "game", "winner", "champion", "award",
            "giaithuong", "viewer", "rating", "genre", "director",
            "box_office", "stream", "streaming", "watch_time",
            "score", "goal", "assist", "tournament", "league",
            "rank", "ranking", "win", "loss", "draw", "fps",
            "kills", "deaths", "elo", "mmr", "player_id",
            "thethao", "giaitri", "vanhoa", "luotxem", "luotnghe",
            "diemso", "banthang", "giaidau", "xephang",
            "luongnguoi_xem", "thoigian_choi", "nguoichoi",
        },
        "tập trung vào mức độ hấp dẫn khán giả, thành tích thi đấu, "
        "xếp hạng, hành vi người chơi và xu hướng giải trí",
    ),

    # 25. Pháp luật và dịch vụ pháp lý
    (
        "Pháp luật & Dịch vụ pháp lý (Legal / Law / Compliance)",
        {
            "legal", "law", "lawyer", "attorney", "court", "judge",
            "case", "case_id", "lawsuit", "litigation", "contract",
            "clause", "statute", "regulation", "legislation",
            "jurisdiction", "verdict", "sentence", "ruling",
            "plaintiff", "defendant", "claim", "dispute", "evidence",
            "filing_date", "hearing_date", "compliance", "violation",
            "fine", "penalty", "legal_document", "court_order",
            "phapluat", "luat", "luatsu", "toaan", "vuviec",
            "hopdong", "dieu_khoan", "tranhchap", "bangchung",
            "banan", "phat", "vipham", "hoso_phaply",
        },
        "tập trung vào phân loại hồ sơ pháp lý, thời gian xử lý vụ việc, "
        "điều khoản hợp đồng, mức độ tuân thủ và quản lý rủi ro pháp lý",
    ),

    # 26. Chính phủ và hành chính công
    (
        "Chính phủ & Hành chính công (Government / Public Administration)",
        {
            "government", "public", "administration", "citizen",
            "resident", "population", "census", "municipality",
            "province", "district", "ward", "commune", "public_service",
            "permit", "license", "application_status", "case_number",
            "benefit", "welfare", "public_budget", "expenditure",
            "revenue", "taxpayer", "election", "policy", "program",
            "service_request", "processing_time", "complaint",
            "chinhphu", "hanhchinh", "congdan", "dancu", "danso",
            "tinh", "huyen", "xa", "phuong", "dichvucong",
            "giayphep", "hosohanhchinh", "ngansachcong",
            "chinh_sach", "phuc_loi", "thutuchanhchinh",
            "thoigian_xuly", "phananh", "khieunai",
        },
        "tập trung vào chất lượng dịch vụ công, thời gian giải quyết hồ sơ, "
        "phân bổ ngân sách, nhu cầu dân cư và hiệu quả chính sách",
    ),

    # 27. An ninh, an toàn và quản lý rủi ro
    (
        "An ninh, An toàn & Quản lý rủi ro (Security / Safety / Risk)",
        {
            "security", "safety", "risk", "incident", "threat",
            "vulnerability", "fraud", "anomaly", "alert", "alarm",
            "severity", "likelihood", "impact", "risk_score",
            "loss_event", "accident", "hazard", "injury", "workplace",
            "compliance", "breach", "intrusion", "attack", "phishing",
            "malware", "fire", "emergency", "response_time",
            "security_event", "insurance_claim", "incident_type",
            "anninh", "antoan", "ruiro", "sucod", "canhbao",
            "sucothongtin", "tainan", "tainanlaodong", "mucdo",
            "mucdo_nghiemtrong", "nguyco", "sukien_baomat",
            "xamnhap", "luilua", "gianlan", "phishing",
        },
        "tập trung vào nhận diện nguy cơ, phân tích sự cố, mức độ nghiêm trọng, "
        "phát hiện bất thường và ưu tiên biện pháp giảm thiểu rủi ro",
    ),

    # 28. Môi trường, khí hậu và thời tiết
    (
        "Môi trường, Khí hậu & Thời tiết (Environment / Climate / Weather)",
        {
            "temp", "temperature", "nhietdo", "humidity", "doam",
            "wind", "gio", "rain", "mua", "precip", "precipitation",
            "weather", "thoitiet", "climate", "khihau", "air",
            "khongkhi", "pollution", "onhiem", "co2", "emission",
            "soil", "dat", "species", "loai", "forest", "rung",
            "habitat", "biodiversity", "ecosystem", "water_quality",
            "pm25", "pm10", "aqi", "ozone", "no2", "so2",
            "carbon", "greenhouse_gas", "sea_level", "drought",
            "flood", "storm", "hurricane", "wildfire", "earthquake",
            "moi_truong", "luongmua", "tocdogio", "chatluongkhongkhi",
            "khihau", "phathai", "nuocbien", "hanhan", "lut",
            "baoso", "chayrung", "thientai", "sinhthai",
        },
        "tập trung vào biến đổi khí hậu, dự báo thời tiết, chất lượng không khí/nước, "
        "phát thải, thiên tai và các yếu tố ảnh hưởng đến hệ sinh thái",
    ),

    # 29. Khoa học và nghiên cứu
    (
        "Khoa học, Nghiên cứu & Phát triển (Science / Research / R&D)",
        {
            "research", "experiment", "experimental", "study", "scientific",
            "measurement", "observation", "sample_id", "specimen",
            "laboratory", "lab", "hypothesis", "variable", "control_group",
            "treatment_group", "result", "outcome", "replicate",
            "standard_deviation", "variance", "mean", "median",
            "correlation", "significance", "p_value", "confidence_interval",
            "physics", "chemistry", "mathematics", "astronomy",
            "geology", "material_science", "publication", "citation",
            "researcher", "instrument", "calibration", "protocol",
            "nghiencuu", "thunghiem", "khoahoc", "quan_sat",
            "mauthunghiem", "ketqua", "bien_so", "do_luong",
            "saiso", "do_lech_chuan", "tuongquan", "y_nghia_thong_ke",
            "quytrinh_thunghiem", "hieu_chuan",
        },
        "tập trung vào phân tích thực nghiệm, quan hệ giữa các biến, "
        "độ tin cậy của phép đo, kiểm định giả thuyết và khả năng tái lập kết quả",
    ),

    # 30. Dịch vụ cá nhân và lĩnh vực khác
    (
        "Dịch vụ cá nhân & Các lĩnh vực khác (Personal Services / Other)",
        {
            "personal_service", "service", "appointment", "booking",
            "repair", "maintenance", "technician", "customer_rating",
            "beauty", "salon", "hair", "spa", "cleaning", "laundry",
            "household", "home_service", "service_type", "service_cost",
            "duration", "wait_time", "satisfaction", "complaint",
            "nonprofit", "charity", "volunteer", "donation",
            "community", "membership", "event", "subscription",
            "dichvu", "suachua", "baoduong", "lichhen", "datlich",
            "lamdep", "salon", "giatui", "vesinh", "giadinh",
            "chiphidichvu", "thoigianphucvu", "hai_long",
            "phucvucongdong", "thiennguyen", "quyengop",
        },
        "tập trung vào nhu cầu sử dụng dịch vụ, thời gian phục vụ, "
        "chi phí, mức độ hài lòng, chất lượng vận hành và xu hướng sử dụng dịch vụ",
    ),
    (
    "Thực phẩm, Đồ ăn & Đồ uống (Food / Beverage / Culinary / Nutrition)",
    {
        # Thực phẩm và nguyên liệu
        "food", "foods", "food_item", "food_name", "dish", "dishes",
        "meal", "meals", "recipe", "recipes", "ingredient", "ingredients",
        "food_product", "food_category", "cuisine", "cuisine_type",
        "vegetable", "fruit", "meat", "beef", "pork", "chicken",
        "fish", "seafood", "egg", "milk", "cheese", "rice", "noodle",
        "bread", "flour", "sugar", "salt", "oil", "spice", "herb",
        "snack", "dessert", "soup", "salad", "sauce",

        # Dinh dưỡng và thành phần
        "calorie", "calories", "nutrition", "nutrient", "protein",
        "carbohydrate", "carbs", "fat", "fiber", "fibre",
        "sodium", "cholesterol", "vitamin", "mineral",
        "serving_size", "portion", "kcal", "energy_kcal",
        "nutrition_value", "dietary", "allergen", "allergy",
        "ingredient_count", "food_composition",

        # Đồ uống
        "beverage", "beverages", "drink", "drinks", "coffee",
        "tea", "juice", "smoothie", "water", "soft_drink",
        "soda", "milk_tea", "bubble_tea", "beverage_type",

        # Chế biến và an toàn thực phẩm
        "cooking", "cooking_time", "prep_time", "preparation_time",
        "cook_time", "temperature_cooking", "food_safety",
        "food_quality", "freshness", "shelf_life", "expiry_date",
        "expiration_date", "food_contamination", "pathogen",
        "microbial", "food_waste", "food_storage",
        "preservation", "fermentation", "pasteurization",

        # Nhà hàng và dịch vụ ăn uống
        "restaurant", "menu", "menu_item", "food_order",
        "food_delivery", "takeaway", "food_price", "menu_price",
        "serving", "table_order", "meal_type",

        # Tên cột tiếng Việt không dấu
        "thucpham", "doan", "monan", "tenmon", "ten_thucpham",
        "nguyenlieu", "congthuc", "dinhduong", "calo", "nangluong",
        "dam", "chatdam", "chatbeo", "tinhbot", "chatxo",
        "duong", "muoi", "vitamin", "khoangchat", "khauphan",
        "khauh an", "douong", "nuocuong", "trasua", "caphe",
        "banh", "keo", "thit", "rau", "cu", "qua", "gao",
        "sua", "trung", "ca", "tom", "gia_vi", "han_su_dung",
        "hansudung", "antoanthucpham", "chatluong_thucpham",
        "thoigian_chebien", "luong_thuc_an", "giathanh_mon",
        "thucdon", "gia_mon", "donhang_doan",
    },
    "tập trung vào thành phần và giá trị dinh dưỡng, phân loại món ăn, "
    "nguyên liệu, chi phí chế biến, chất lượng và độ tươi, hạn sử dụng, "
    "an toàn thực phẩm, xu hướng tiêu dùng và tối ưu hóa thực đơn",
),
]



def detect_dataset_domain(
    df: pd.DataFrame, file_name: str = "", target: str = ""
) -> dict:
  """Nhận diện chính xác 30 lĩnh vực dữ liệu bằng cơ chế đối sánh từ đơn + từ ghép tiếng Việt."""
  # Chuẩn hóa tên cột, tên file và cột mục tiêu về dạng không dấu
  raw_parts = [file_name, target] + [str(c) for c in df.columns]
  clean_text_joined = " ".join(_strip_accents(p) for p in raw_parts)

  # Tập từ đơn
  tokens = set(re.findall(r"[a-z0-9]+", clean_text_joined))
  # Chuỗi liền không khoảng trắng (phục vụ bắt từ ghép tiếng Việt như channuoi, dienmattroi)
  compact_joined = re.sub(r"\s+", "", clean_text_joined)

  best_domain = "Dữ liệu Đa lĩnh vực / Thống kê Thực nghiệm"
  best_focus = "tập trung vào ý nghĩa thực tiễn của các con số, quy luật vận hành và giải pháp tối ưu hóa"
  best_matched = []
  max_score = 0.0

  for domain_name, kw_set, focus_desc in DOMAIN_RULES:
    matched = []
    current_score = 0.0

    for kw in kw_set:
      kw_clean = _strip_accents(kw).strip()
      kw_compact = re.sub(r"[\s_]+", "", kw_clean)

      # 1. Khớp từ đơn chính xác
      if kw_clean in tokens:
        matched.append(kw)
        current_score += (
            3.0
            if len(kw_clean) >= 6
            and kw_clean
            not in {"status", "amount", "number", "id", "date", "type"}
            else 1.0
        )
      # 2. Khớp từ ghép (ví dụ: "channuoi", "noxau", "dienmattroi")
      elif len(kw_compact) >= 5 and kw_compact in compact_joined:
        matched.append(kw)
        current_score += 3.5

    if current_score > max_score:
      max_score = current_score
      best_domain = domain_name
      best_focus = focus_desc
      best_matched = list(dict.fromkeys(matched))[:6]

  return {
      "domain": best_domain,
      "focus": best_focus,
      "matched_keywords": best_matched,
      "file_name": file_name or "du_lieu.csv",
      "n_rows": int(len(df)),
      "n_cols": int(df.shape[1]),
      "target": target,
      "columns_preview": [str(c) for c in df.columns[:15]],
  }

def get_gemini_client(api_key: str = None):
    """Khởi tạo client Gemini (hỗ trợ cả SDK google-genai mới và google-generativeai cũ)."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return None, None
    try:
        from google import genai
        return genai.Client(api_key=key), "new"
    except ImportError:
        try:
            import google.generativeai as legacy_genai
            legacy_genai.configure(api_key=key)
            return legacy_genai, "legacy"
        except ImportError:
            return None, "missing_pkg"


DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash-lite",
    "gemini-3.8-pro",
]


def query_chart_insight(
    chart_type: str,
    summary_data: dict,
    api_key: str = None,
    model_name: str = "gemini-3.8-flash",
    domain_context: dict = None,
) -> str:
    """Gửi bản tóm tắt số liệu của biểu đồ + ngữ cảnh lĩnh vực file CSV đến Gemini API để rút ra bài học thực tế."""
    if not summary_data:
        return "⚠️ Không đủ số liệu thống kê trên biểu đồ này để phân tích."

    client, mode = get_gemini_client(api_key)
    if mode == "missing_pkg":
        return "⚠️ Chưa cài đặt thư viện Gemini. Hãy chạy lệnh: `pip install google-genai`"
    if client is None:
        return "⚠️ Chưa có Gemini API Key. Vui lòng nhập API Key ở mục **4. AI Insights** tại thanh bên trái."

    domain_info = domain_context or {}
    domain_name = domain_info.get("domain", "Dữ liệu thực tế")
    domain_focus = domain_info.get("focus", "tập trung vào ý nghĩa thực tiễn trong đời sống và nghiệp vụ")
    file_name = domain_info.get("file_name", "du_lieu.csv")
    cols_preview = ", ".join(domain_info.get("columns_preview", [])) or "Các cột trong bảng"

    prompt = f"""Bạn là một Chuyên gia Phân tích Dữ liệu & Tư vấn Chiến lược Thực tiễn.
Mục tiêu cốt lõi của bạn là giúp người dùng hiểu được **từ dữ liệu trên rút ra được điều gì trong thực tế đời sống / nghiệp vụ**, tuyệt đối không dùng thuật ngữ học máy khô khan mà phải gắn liền với bối cảnh thực tế của bộ dữ liệu.

- Tên file dữ liệu: {file_name}
- Phân loại lĩnh vực dữ liệu: **{domain_name}** ({domain_focus})
- Các cột có trong bảng dữ liệu: {cols_preview}
- Biểu đồ đang phân tích: **{chart_type}**
- Số liệu thống kê thực tế trích xuất từ biểu đồ (JSON):
{json.dumps(summary_data, ensure_ascii=False, indent=2)}

Yêu cầu trả lời (bằng tiếng Việt, ngắn gọn, súc tích, dễ hiểu, bám sát con số thật trong JSON):
1. **Phát hiện chính**: Nêu đặc điểm nổi bật nhất trên biểu đồ (nhóm chiếm ưu thế, mức trung bình/chênh lệch, hoặc mối liên hệ thực tế giữa các yếu tố kèm theo con số cụ thể từ JSON).
2. **Thông tin rút ra được từ dữ liệu & Xu hướng tổng thể**: Giải thích từ những con số trên, chúng ta rút ra được bài học hay thực trạng gì trong thực tế ({domain_name})? Xu hướng này phản ánh bức tranh chung như thế nào đối với toàn thể file dữ liệu?
3. **Khuyến nghị hành động**: Đánh giá/dự báo xu hướng có thể diễn ra trong tương lai dựa trên dữ liệu này, và đề xuất các hành động cải thiện cụ thể, thiết thực trong thực tế.

Lưu ý: Tuyệt đối KHÔNG tự bịa ra con số không có trong JSON. Trình bày đúng 3 mục rõ ràng như trên.
"""

    candidates = [model_name] + [m for m in DEFAULT_MODELS if m != model_name]
    last_err = None
    for m_name in candidates:
        for attempt in range(2):
            try:
                if mode == "new":
                    response = client.models.generate_content(
                        model=m_name,
                        contents=prompt,
                    )
                    return response.text
                else:
                    model = client.GenerativeModel(m_name)
                    response = model.generate_content(prompt)
                    return response.text
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str or "no longer available" in err_str:
                    break
                if "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower() or "high demand" in err_str.lower():
                    if attempt == 0:
                        time.sleep(1.5)
                        continue
                    break
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    break
                return f"❌ Lỗi khi gọi Gemini API ({m_name}): {e}"
    return f"❌ Máy chủ Gemini hiện đang quá tải ở tất cả các model dự phòng. Vui lòng bấm lại sau vài giây (Chi tiết: {last_err})"


# ----------------------------------------------------------------------
# 2. Các hàm trích xuất số liệu tóm tắt từ từng nhóm biểu đồ (kèm bối cảnh toàn file)
# ----------------------------------------------------------------------
def _overall_dataset_snapshot(df: pd.DataFrame, target: str = None) -> dict:
    """Tóm tắt ngắn gọn bức tranh tổng thể của toàn bộ file dữ liệu để LLM liên hệ xu hướng chung."""
    snap = {"tổng_số_dòng_toàn_file": int(len(df)), "tổng_số_cột": int(df.shape[1])}
    if target and target in df.columns:
        s = df[target].dropna()
        if not s.empty:
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 10:
                snap[f"tổng_quan_mục_tiêu_{target}"] = f"Trung bình = {s.mean():.2f}, Trung vị = {s.median():.2f}, Khoảng = [{s.min():.2f}, {s.max():.2f}]"
            else:
                vc = s.value_counts(normalize=True).head(3)
                snap[f"tổng_quan_mục_tiêu_{target}"] = ", ".join(f"{k} ({v:.1%})" for k, v in vc.items())
    return snap


def extract_target_summary(df: pd.DataFrame, target: str, task: str, cls_label: str = "Phân loại") -> dict:
    """Trích xuất số liệu phân phối của cột mục tiêu (Target)."""
    if target not in df.columns:
        return {}
    s = df[target].dropna()
    if s.empty:
        return {}
    base = _overall_dataset_snapshot(df, target)
    if task == cls_label:
        vc = s.value_counts(normalize=True)
        top_classes = {str(k): f"{v:.1%} ({int(s.value_counts()[k])} dòng)" for k, v in vc.head(8).items()}
        imbalance_ratio = float(vc.iloc[0] / max(vc.iloc[-1], 1e-6)) if len(vc) > 1 else 1.0
        base.update({
            "cột_mục_tiêu": target,
            "loại_bài_toán": "Phân loại nhóm (Classification)",
            "số_lượng_nhóm": int(s.nunique()),
            "tỷ_lệ_các_nhóm": top_classes,
            "độ_chênh_lệch_nhóm_lớn_nhất_so_với_nhỏ_nhất": f"{imbalance_ratio:.2f} lần",
        })
        return base
    s_num = pd.to_numeric(s, errors="coerce").dropna()
    if s_num.empty:
        return {}
    base.update({
        "cột_mục_tiêu": target,
        "loại_bài_toán": "Dự báo giá trị liên tục (Regression)",
        "nhỏ_nhất_min": round(float(s_num.min()), 4),
        "phân_vị_25_q1": round(float(s_num.quantile(0.25)), 4),
        "trung_vị_median": round(float(s_num.median()), 4),
        "trung_bình_mean": round(float(s_num.mean()), 4),
        "phân_vị_75_q3": round(float(s_num.quantile(0.75)), 4),
        "lớn_nhất_max": round(float(s_num.max()), 4),
        "độ_lệch_chuẩn_std": round(float(s_num.std()), 4),
        "độ_lệch_phân_phối_skewness": round(float(s_num.skew()), 3) if len(s_num) > 2 else 0.0,
    })
    return base


def extract_numeric_summary(df: pd.DataFrame, num_cols: list, target: str = None, max_cols: int = 8) -> dict:
    """Trích xuất thống kê phân phối (Histogram & Boxplot) của các cột số liên tục."""
    cols = [c for c in num_cols if c in df.columns][:max_cols]
    if not cols:
        return {}
    info = {}
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) < 3:
            continue
        info[c] = {
            "nhỏ_nhất": round(float(s.min()), 3),
            "trung_vị": round(float(s.median()), 3),
            "trung_bình": round(float(s.mean()), 3),
            "lớn_nhất": round(float(s.max()), 3),
            "độ_lệch_chuẩn": round(float(s.std()), 3),
            "xu_hướng_phân_bố": (
                "Tập trung ở mức thấp, có một số ít giá trị cao vượt trội (lệch phải)"
                if s.skew() > 0.75
                else ("Tập trung ở mức cao, kéo đuôi về phía thấp (lệch trái)" if s.skew() < -0.75 else "Phân bố khá cân đối quanh mức trung bình")
            ),
        }
    out = _overall_dataset_snapshot(df, target)
    out.update({"số_cột_định_lượng_phân_tích": len(info), "chi_tiết_từng_chỉ_số": info})
    return out


def extract_categorical_summary(df: pd.DataFrame, cat_cols: list, measure: str = None, target: str = None, max_cols: int = 6) -> dict:
    """Trích xuất thống kê cho biểu đồ So sánh & Cấu trúc thành phần (cột phân loại)."""
    cols = [c for c in cat_cols if c in df.columns][:max_cols]
    if not cols:
        return {}
    info = {}
    has_measure = measure and measure in df.columns and pd.api.types.is_numeric_dtype(df[measure])
    for c in cols:
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts(normalize=True).head(5)
        item = {
            "số_nhóm": int(s.nunique()),
            "tỷ_trọng_các_nhóm_hàng_đầu": {k: f"{v:.1%}" for k, v in vc.items()},
        }
        if has_measure and c != measure:
            g = df.groupby(c)[measure].mean().sort_values(ascending=False).head(5)
            item[f"trung_bình_{measure}_theo_nhóm"] = {str(k): round(float(v), 3) for k, v in g.items() if pd.notna(v)}
        info[c] = item
    out = _overall_dataset_snapshot(df, target)
    out.update({"chỉ_số_đối_chiếu": measure, "cơ_cấu_và_so_sánh_nhóm": info})
    return out


def extract_corr_summary(df: pd.DataFrame, num_cols: list, target: str = None, task: str = None, cls_label: str = "Phân loại") -> dict:
    """Trích xuất các cặp tương quan mạnh nhất và mức độ ảnh hưởng tới cột mục tiêu."""
    cols = [c for c in num_cols if c in df.columns]
    if len(cols) < 2:
        return {}
    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    corr = sub.corr()
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r):
                chieu = "tỷ lệ thuận (cùng tăng/cùng giảm)" if r > 0 else "tỷ lệ nghịch (yếu tố này tăng thì yếu tố kia giảm)"
                pairs.append((abs(float(r)), f"r = {float(r):.3f} ({chieu})", cols[i], cols[j]))
    pairs.sort(reverse=True)
    top_pairs = [{f"{a} & {b}": desc} for _, desc, a, b in pairs[:8]]

    out = _overall_dataset_snapshot(df, target)
    out["các_cặp_yếu_tố_tác_động_qua_lại_mạnh_nhất"] = top_pairs
    if target and target in df.columns:
        d_valid = df.dropna(subset=[target])
        if task == cls_label:
            codes = d_valid[target].astype("category").cat.codes
        else:
            codes = pd.to_numeric(d_valid[target], errors="coerce")
        feat_cols = [c for c in cols if c != target]
        if feat_cols and len(codes.dropna()) > 5:
            tc = d_valid[feat_cols].apply(pd.to_numeric, errors="coerce").corrwith(codes).dropna()
            tc_sorted = tc.reindex(tc.abs().sort_values(ascending=False).index).head(6)
            out[f"các_yếu_tố_ảnh_hưởng_mạnh_nhất_đến_{target}"] = {str(k): round(float(v), 3) for k, v in tc_sorted.items()}
    return out


def extract_time_summary(df: pd.DataFrame, date_col: str, measure: str = None, target: str = None) -> dict:
    """Trích xuất xu hướng biến động theo thời gian."""
    if date_col not in df.columns:
        return {}
    s = df[date_col]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        s_int = s.dropna().astype("int64").astype(str)
        t = pd.to_datetime(s_int, format="%Y%m%d", errors="coerce").reindex(s.index)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = pd.to_datetime(s, errors="coerce")
    ok = t.notna()
    if ok.sum() < 5:
        return {}
    t_valid = t[ok]
    freq = "M" if (t_valid.max() - t_valid.min()).days > 62 else "D"
    unit = "tháng" if freq == "M" else "ngày"
    per = t_valid.dt.to_period(freq)
    counts = per.value_counts().sort_index()
    out = _overall_dataset_snapshot(df, target)
    out.update({
        "cột_thời_gian": date_col,
        "đơn_vị_thời_gian": unit,
        "giai_đoạn": f"Từ {counts.index[0]} đến {counts.index[-1]} ({len(counts)} {unit})",
        "giai_đoạn_cao_điểm_nhất_về_số_lượng": f"{counts.idxmax()} ({int(counts.max())} bản ghi)",
        "giai_đoạn_thấp_nhất_về_số_lượng": f"{counts.idxmin()} ({int(counts.min())} bản ghi)",
        "xu_hướng_số_lượng_bản_ghi": "Tăng dần về cuối kỳ" if counts.iloc[-1] > counts.iloc[0] else ("Giảm về cuối kỳ" if counts.iloc[-1] < counts.iloc[0] else "Ổn định"),
    })
    if measure and measure in df.columns and pd.api.types.is_numeric_dtype(df[measure]):
        g = df.loc[ok].groupby(per)[measure].mean().dropna().sort_index()
        if len(g) >= 2:
            pct_change = ((g.iloc[-1] - g.iloc[0]) / max(abs(g.iloc[0]), 1e-6)) * 100
            out[f"diễn_biến_trung_bình_{measure}_theo_{unit}"] = {
                "đầu_kỳ": round(float(g.iloc[0]), 3),
                "cuối_kỳ": round(float(g.iloc[-1]), 3),
                "thay_đổi_đầu_cuối": f"{pct_change:+.1f}%",
                "đạt_đỉnh_tại": f"{g.idxmax()} (trung bình {round(float(g.max()), 3)})",
                "chạm_đáy_tại": f"{g.idxmin()} (trung bình {round(float(g.min()), 3)})",
                "xu_hướng_chủ_đạo": "Tăng trưởng" if g.iloc[-1] > g.iloc[0] else ("Suy giảm" if g.iloc[-1] < g.iloc[0] else "Đi ngang"),
            }
    return out