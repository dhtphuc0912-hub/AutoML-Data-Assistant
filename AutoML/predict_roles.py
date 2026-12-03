"""
Dùng model đã train để đoán vai trò từng cột của một file.

    python predict_roles.py duong_dan\\file.csv

Hoặc dùng trong code (ví dụ trong app.py):
    from predict_roles import predict_roles
    roles = predict_roles(df)      # DataFrame: column, role, confidence
"""
import sys
import warnings

import pandas as pd

from column_features import MODEL_FEATURES, read_table, table_features

warnings.filterwarnings("ignore")
MODEL_NAME = "col_role_model"
_model = None


def predict_roles(df: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.DataFrame:
    global _model
    from pycaret.classification import load_model, predict_model
    if _model is None:
        _model = load_model(model_name, verbose=False)
    X = table_features(df)
    X["file"] = ""                      # cột 'file' bị bỏ qua khi train nhưng pipeline vẫn cần có
    pred = predict_model(_model, data=X[["file", "rule_role"] + MODEL_FEATURES])
    out = pd.DataFrame({
        "column": X["column"].values,
        "role": pred["prediction_label"].values,
        "confidence": pred["prediction_score"].values,
        "rule_role": X["rule_role"].values,   # gợi ý bằng luật, để đối chiếu
    })
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Cách dùng: python predict_roles.py file.csv")
    print(predict_roles(read_table(sys.argv[1])).to_string(index=False))