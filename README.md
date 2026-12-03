# AutoML Data Assistant

Ứng dụng web (Streamlit) hỗ trợ **tiền xử lý và trực quan hóa dữ liệu dạng bảng**. Ứng dụng nhận diện vai trò của từng cột (id, numeric, categorical, datetime, text, drop), từ đó quyết định cách làm sạch dữ liệu và gợi ý biểu đồ phù hợp. Đồ án môn Machine Learning, <ghi rõ: đồ án cá nhân hay nhóm, và phần việc của bạn>.

## Ảnh chụp màn hình

![Trang chủ](docs/screenshots/TrangChu.png)

![Tiền xử lý](docs/screenshots/TienXuLy.png)

![Khám phá dữ liệu](docs/screenshots/KhamPhaDL.png)

![Trực quan hóa](docs/screenshots/TrucQuan.png)

## Tính năng

- Đọc dữ liệu từ file CSV và Excel (`.xls`, `.xlsx`)
- Nhận diện vai trò từng cột: id, numeric, categorical, datetime, text, drop. <ghi rõ: ứng dụng mặc định dùng bộ luật hay model, và có cho đổi không>
- Phát hiện và xử lý giá trị thiếu, kể cả các mã thiếu viết bằng ký hiệu như `-1`, `?`, `N/A`
- Gợi ý và vẽ biểu đồ dựa trên Draco (Altair)
- AI Insights (tùy chọn): nhận xét tự động cho biểu đồ bằng Gemini API

## Cấu trúc thư mục

```
AutoML-Data-Assistant/
├── AutoML/                      Ứng dụng Streamlit
│   ├── app_v2.py                Giao diện chính
│   ├── draco_charts.py          Gợi ý và vẽ biểu đồ bằng Draco
│   ├── llm_insights.py          AI Insights bằng Gemini
│   ├── predict_roles.py         Dự đoán vai trò cột bằng model
│   ├── column_features.py       Tính đặc trưng của cột
│   ├── col_role_model.pkl       Model vai trò cột
│   └── .streamlit/config.toml   Giao diện (màu sắc)
├── build_label_sheet.py         Tạo bảng đặc trưng, mỗi cột là một dòng để gán nhãn
├── train_col_role.py            Huấn luyện model vai trò cột (PyCaret)
├── column_features.py           Bản dùng cho huấn luyện (giống bản trong AutoML)
├── columns_to_label.csv         Bảng đặc trưng và nhãn vai trò đã gán tay
├── col_role_model.pkl           Model sau huấn luyện
├── requirements.txt             Thư viện cần cài
├── requirements-lock.txt        Phiên bản đã kiểm chứng chạy được
└── docs/                        Tài liệu, danh sách bộ dữ liệu, ảnh chụp màn hình
```

## Cài đặt và chạy

Yêu cầu **Python 3.11** (PyCaret 3.3.2 không hỗ trợ Python 3.12 trở lên) trên Windows.

```powershell
git clone https://github.com/dhtphuc0912-hub/AutoML-Data-Assistant.git
cd AutoML-Data-Assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run AutoML\app_v2.py
```

Nếu PowerShell chặn `Activate.ps1`, chạy `Set-ExecutionPolicy -Scope Process Bypass` rồi kích hoạt lại. Muốn cài đúng từng phiên bản đã kiểm chứng, dùng `pip install -r requirements-lock.txt`.

**Gemini API (tùy chọn).** Chỉ cần cho tính năng AI Insights. Lấy khóa tại Google AI Studio, rồi đặt trước khi chạy ứng dụng (hoặc nhập trực tiếp vào ô trong giao diện):

```powershell
$env:GEMINI_API_KEY = "khóa-của-bạn"
```

Không lưu khóa vào mã nguồn hay đưa lên Git.

## Huấn luyện lại model

```powershell
python train_col_role.py columns_to_label.csv
```

Lệnh in kết quả đánh giá và lưu `col_role_model.pkl` ở thư mục hiện tại. Để ứng dụng dùng model mới, chép file đó vào thư mục `AutoML`. Hai script huấn luyện cần `column_features.py` nằm cùng thư mục.

## Dữ liệu

Model vai trò cột được huấn luyện trên bảng đặc trưng của các cột lấy từ **70 bộ dữ liệu thật** thuộc **49 gói R** (danh sách ở `docs/datasets.txt`). Dữ liệu gốc không đi kèm repo; mỗi bộ thuộc về gói R tương ứng và theo giấy phép riêng của gói đó. Bảng đặc trưng và nhãn nằm trong `columns_to_label.csv` (cột `samples` trích vài giá trị mẫu của từng cột), đủ để huấn luyện lại model.

## Kết quả

| Cách nhận diện vai trò cột | Độ chính xác |
|---|---|
| Bộ luật cố định | 95,2% |
| Model PyCaret | 93,2% |

Đánh giá hiện chỉ dựa trên một lần chia tập huấn luyện và kiểm tra. **Model chưa vượt bộ luật cố định.** Lớp `id` còn bị bỏ sót nhiều (recall khoảng 36%) và lớp `text` có rất ít mẫu.

## Hạn chế và hướng phát triển

- Dữ liệu huấn luyện được tập hợp nhanh trong thời gian đồ án, số mẫu chưa nhiều và chưa cân bằng giữa các lớp (nhãn `text` và `id` ít). Nhãn gán thủ công nên có thể còn sai sót.
- Model chưa tốt hơn bộ luật, cần thêm dữ liệu, cân bằng lớp và đánh giá bằng cross-validation thay vì một lần chia.
- Các script tải và gộp dữ liệu gốc (`download_datasets.py`, `merge_label_sheets.py`) không còn trong repo, nên chưa tạo lại `data_csv` tự động được. Muốn làm lại, tải các bộ trong `docs/datasets.txt` từ gói R tương ứng, rồi chạy `build_label_sheet.py`.

## Công nghệ

Python 3.11, [Streamlit](https://streamlit.io), [PyCaret](https://pycaret.org), [Draco](https://github.com/cmudig/draco2), Altair, scikit-learn, Gemini API (`google-genai`).
