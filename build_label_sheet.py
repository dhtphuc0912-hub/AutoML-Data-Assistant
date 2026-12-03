"""
Bước 1: quét một thư mục chứa nhiều file CSV/Excel, mỗi CỘT thành một dòng để bạn gán nhãn.

    python build_label_sheet.py D:\\du_lieu_csv
    -> tạo columns_to_label.csv

Mở file bằng Excel, điền cột 'role' cho từng dòng bằng một trong:
    id, numeric, categorical, datetime, text, drop
Cột 'goi_y' chỉ là gợi ý bằng luật, KHÔNG phải đáp án. Xem cột 'samples' để quyết định.
Lưu lại (giữ định dạng CSV) với tên columns_labeled.csv rồi chạy train_col_role.py.
"""
import os
import sys

import pandas as pd
from column_features import (META_COLS, FEATURE_KEYS, column_features, read_table,
                             sample_values, suggest_role)

OUT = "columns_to_label.csv"
SKIP = {"columns_to_label.csv", "columns_labeled.csv", "sherlock_ket_qua.csv", "temporary.csv"}  # file do chính các script tạo ra


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Cách dùng: python build_label_sheet.py <thư_mục_chứa_file_csv>")
    target = sys.argv[1]
    if os.path.isfile(target):                       # cho phép đưa thẳng một file
        folder, paths = os.path.dirname(target) or ".", [target]
    elif os.path.isdir(target):
        folder, paths = target, []
        for root, _, names in os.walk(target):
            for n in names:
                if n.lower().endswith((".csv", ".xlsx", ".xls")) and n not in SKIP:
                    paths.append(os.path.join(root, n))
    else:
        raise SystemExit(f"Không tìm thấy đường dẫn: {target}")
    if not paths:
        raise SystemExit("Không tìm thấy file .csv/.xlsx/.xls nào trong thư mục này.")

    rows, ok = [], 0
    for p in sorted(paths):
        try:
            df = read_table(p)
        except Exception as e:
            print(f"Bỏ qua {p}: {e}")
            continue
        ok += 1
        rel = os.path.relpath(p, folder)
        for c in df.columns:
            f = column_features(df[c], c)
            row = {"file": rel, "column": c, "samples": sample_values(df[c]),
                   "goi_y": suggest_role(f), "role": ""}
            row.update(f)
            rows.append(row)

    out = pd.DataFrame(rows)[[c for c in META_COLS if c != "n_rows"] + FEATURE_KEYS]
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Đã đọc {ok}/{len(paths)} file, {len(out)} cột -> {OUT}")
    print("Việc tiếp theo: điền cột 'role' rồi lưu thành columns_labeled.csv")


if __name__ == "__main__":
    main()