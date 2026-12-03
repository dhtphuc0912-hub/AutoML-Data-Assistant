"""
Bước 2: train bộ phân loại vai trò cột bằng PyCaret từ file đã gán nhãn.

    python train_col_role.py columns_to_label.csv
    -> in kết quả đánh giá, lưu model vào col_role_model.pkl

Hai điểm quan trọng:
1) Các cột của CÙNG MỘT file rất giống nhau, nên mọi cách chia train/test đều chia theo FILE.
2) Model nhận thêm "gợi ý bằng luật" (cột rule_role) làm một đặc trưng, nên nó học đúng những
   chỗ luật hay sai. Model cuối là Random Forest (cho xác suất tin cậy có ý nghĩa; cây quyết
   định đơn lẻ chỉ cho xác suất 0 hoặc 1).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from column_features import MODEL_FEATURES, ROLES, suggest_role

warnings.filterwarnings("ignore")
MODEL_NAME = "col_role_model"
MIN_PER_ROLE = 8
N_REPEATS = 20


def load_labeled(path):
    """Chỉ lấy cột file/column/role từ bảng đã gán nhãn, còn đặc trưng lấy lại từ
    columns_to_label.csv. Nhờ vậy dù Excel lưu lại với dấu ';' hay dấu ',' thập phân
    (hay gặp khi Windows đặt vùng Việt Nam) cũng không làm hỏng số liệu."""
    lab = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python", dtype=str)
    lab.columns = [c.strip() for c in lab.columns]
    for c in ("file", "column", "role"):
        if c not in lab.columns:
            raise SystemExit(f"File đã gán nhãn thiếu cột '{c}'. Đừng xóa hay đổi tên các cột.")
    lab = lab[["file", "column", "role"]].drop_duplicates(["file", "column"])
    base = os.path.join(os.path.dirname(os.path.abspath(path)), "columns_to_label.csv")
    if not os.path.exists(base):
        raise SystemExit("Không thấy columns_to_label.csv cạnh file đã gán nhãn "
                         "(file này chứa đặc trưng số liệu, hãy để chung một thư mục).")
    feats = pd.read_csv(base, encoding="utf-8-sig").drop(columns=["role"], errors="ignore")
    feats["column"] = feats["column"].astype(str)
    df = feats.drop_duplicates(["file", "column"]).merge(lab, on=["file", "column"], how="inner")
    lost = len(lab) - len(df)
    if lost:
        print(f"Cảnh báo: {lost} dòng không ghép được với columns_to_label.csv "
              "(tên file/cột bị Excel sửa?). Các dòng này bị bỏ qua.\n")
    df["role"] = df["role"].astype(str).str.strip().str.lower()
    df = df[df["role"].isin(ROLES)].reset_index(drop=True)
    # gợi ý bằng luật, tính lại từ chính các đặc trưng (không phụ thuộc cột goi_y trong bảng)
    df["rule_role"] = [suggest_role(r) for r in df.to_dict("records")]
    return df


def evaluate_repeated(df):
    """Chia theo file N lần, so sánh: chỉ dùng luật / Random Forest / Random Forest + luật."""
    from sklearn.ensemble import RandomForestClassifier
    X1 = df[MODEL_FEATURES].values
    X2 = np.hstack([X1, np.column_stack([(df["rule_role"].values == r).astype(float) for r in ROLES])])
    y, g, rule = df["role"].values, df["file"].values, df["rule_role"].values
    res = {"Chỉ dùng luật gợi ý": [], "Random Forest": [], "Random Forest + luật": []}
    idr = {k: [] for k in res}
    wins = 0
    for tr, te in GroupShuffleSplit(n_splits=N_REPEATS, test_size=0.2, random_state=1).split(X1, y, g):
        is_id = y[te] == "id"
        preds = {"Chỉ dùng luật gợi ý": rule[te]}
        for name, X in (("Random Forest", X1), ("Random Forest + luật", X2)):
            m = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(X[tr], y[tr])
            preds[name] = m.predict(X[te])
        for k, p in preds.items():
            res[k].append(float((p == y[te]).mean()))
            idr[k].append(float((p[is_id] == "id").mean()) if is_id.sum() else np.nan)
        wins += res["Random Forest + luật"][-1] > res["Chỉ dùng luật gợi ý"][-1]
    print(f"Đánh giá lặp {N_REPEATS} lần, mỗi lần chia ngẫu nhiên 20% số FILE làm tập test:")
    print(f"{'':26s}{'độ chính xác':>20s}{'recall của id':>16s}")
    for k in res:
        print(f"{k:26s}{np.mean(res[k]):>12.1%} ± {np.std(res[k]):<5.1%}{np.nanmean(idr[k]):>14.0%}")
    print(f"Random Forest + luật thắng luật ở {wins}/{N_REPEATS} lần chia.\n")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Cách dùng: python train_col_role.py columns_to_label.csv")
    df = load_labeled(sys.argv[1])

    counts = df["role"].value_counts()
    print("Số cột đã gán nhãn theo vai trò:")
    print(counts.to_string(), "\n")
    few = [r for r in ROLES if counts.get(r, 0) < MIN_PER_ROLE]
    if few:
        raise SystemExit(
            f"Vai trò quá ít mẫu (<{MIN_PER_ROLE}): {few}. Hãy thêm file/gán nhãn thêm, "
            "hoặc bỏ hẳn vai trò đó khỏi dữ liệu."
        )
    n_files = df["file"].nunique()
    if n_files < 10:
        raise SystemExit(f"Mới có {n_files} file, cần ít nhất ~10 file để chia train/test theo file.")

    evaluate_repeated(df)

    # Một lần chia cụ thể để huấn luyện bằng PyCaret và xem chi tiết từng cột
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(df, groups=df["file"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    print(f"Train: {len(train)} cột / {train['file'].nunique()} file | "
          f"Test: {len(test)} cột / {test['file'].nunique()} file\n")
    meta_test = test[[c for c in ("file", "column", "samples") if c in test.columns]].reset_index(drop=True)
    base_acc = float((test["rule_role"] == test["role"]).mean())

    from pycaret.classification import ClassificationExperiment
    keep = ["file", "role", "rule_role"] + MODEL_FEATURES
    train, test = train[keep], test[keep].copy()
    test.index = range(len(train), len(train) + len(test))   # PyCaret yêu cầu chỉ số hàng không trùng nhau

    exp = ClassificationExperiment()
    exp.setup(
        data=train, test_data=test, target="role",
        data_split_shuffle=False, data_split_stratify=False,
        fold_strategy="groupkfold", fold_groups="file",
        fold=min(5, train["file"].nunique()),
        ignore_features=["file"], categorical_features=["rule_role"], session_id=42,
        verbose=False, html=False, system_log=False, log_experiment=False,
    )
    exp.compare_models(sort="F1", include=["lr", "dt", "rf", "et", "knn", "nb", "gbc"],
                       n_select=1, verbose=False)
    print("Bảng so sánh các thuật toán (cross-validation theo file):")
    print(exp.pull().to_string(), "\n")

    model = exp.create_model("rf", verbose=False)    # model cuối: Random Forest
    pred = exp.predict_model(model)
    y_true, y_pred = pred["role"], pred["prediction_label"]
    print("Đánh giá Random Forest trên một lần chia (các file chưa từng thấy):")
    print(f"Độ chính xác của model: {float((y_true == y_pred).mean()):.1%}")
    print(f"Độ chính xác của luật gợi ý trên cùng tập test: {base_acc:.1%}")
    print("(Một lần chia chỉ có vài trăm cột nên dao động vài %. Xem bảng đánh giá lặp ở trên.)\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    wrong = (y_true.values != y_pred.values)
    labels = [r for r in ROLES if r in set(y_true) | set(y_pred)]
    print("Ma trận nhầm lẫn (hàng = thật, cột = đoán):")
    print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                       index=labels, columns=labels).to_string(), "\n")

    all_groups = pd.concat([train["file"], test["file"]])
    final = exp.finalize_model(model, groups=all_groups)       # train lại trên toàn bộ dữ liệu
    exp.save_model(final, MODEL_NAME, verbose=False)
    print(f"Đã lưu model: {MODEL_NAME}.pkl")


if __name__ == "__main__":
    main()