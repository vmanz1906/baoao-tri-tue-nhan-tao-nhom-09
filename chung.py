"""Phần dùng chung cho cả nhóm: đọc dữ liệu, tiền xử lý, chia tập, đánh giá."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "ket_qua"
OUT.mkdir(exist_ok=True)
COLS = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
SITES = ["cleveland", "hungarian", "switzerland", "va"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def load():
    df = pd.concat([pd.read_csv(HERE / "data" / f"processed.{s}.data", names=COLS,
                                na_values="?").assign(site=s) for s in SITES],
                   ignore_index=True)
    df = df.drop_duplicates(subset=COLS).reset_index(drop=True)
    # Huyết áp, cholesterol bằng 0 là vô lý => coi là dữ liệu thiếu
    df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)
    df["target"] = (df["num"] > 0).astype(int)
    return df


def split():
    df = load()
    return train_test_split(df[NUM + CAT], df["target"], test_size=0.2,
                            stratify=df["target"], random_state=42)


def preprocess(kind="median_mode"):
    num_i = list(range(len(NUM)))
    cat_i = list(range(len(NUM), len(NUM) + len(CAT)))
    num_steps = [("scale", StandardScaler())]
    cat_steps = [("onehot", OneHotEncoder(handle_unknown="ignore"))]
    if kind != "knn":
        num_steps.insert(0, ("impute", SimpleImputer(strategy="median",
                                                     add_indicator=(kind == "indicator"))))
        cat_steps.insert(0, ("impute", SimpleImputer(strategy="most_frequent")))
    enc = ColumnTransformer([("num", Pipeline(num_steps), num_i),
                             ("cat", Pipeline(cat_steps), cat_i)])
    if kind == "knn":  # k=1 để biến phân loại vẫn nhận giá trị hợp lệ
        return Pipeline([("mm", MinMaxScaler()), ("knn", KNNImputer(n_neighbors=1)),
                         ("enc", enc)])
    return enc


def tune(model, grid, Xtr, ytr):
    pipe = Pipeline([("pre", preprocess()), ("clf", model)])
    return GridSearchCV(pipe, grid, cv=CV, scoring="roc_auc", n_jobs=-1,
                        return_train_score=True).fit(Xtr, ytr)


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(model, X, y):
    p = model.predict(X)
    return {"Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p),
            "Recall": recall_score(y, p), "F1": f1_score(y, p),
            "ROC-AUC": roc_auc_score(y, scores(model, X))}


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180)
    plt.close()
