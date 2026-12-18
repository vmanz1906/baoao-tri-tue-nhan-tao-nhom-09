"""SV5 - Ứng dụng demo. Chạy: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from chung import CAT, NUM, preprocess, split

st.set_page_config(page_title="Dự đoán nguy cơ bệnh tim", layout="wide")


@st.cache_resource
def train():
    Xtr, _, ytr, _ = split()
    return Pipeline([("pre", preprocess()),
                     ("clf", LogisticRegression(C=0.1, max_iter=5000))]).fit(Xtr, ytr)


def pick(col, label, options):
    names = ["Không rõ"] + list(options)
    v = col.selectbox(label, names, index=1)
    return np.nan if v == "Không rõ" else options[v]


st.title("Dự đoán nguy cơ bệnh tim")
st.caption("Sản phẩm bài tập, chỉ phục vụ học tập. Không dùng để chẩn đoán.")
a, b, c = st.columns(3)
x = {
    "age": a.number_input("Tuổi", 20, 90, 55),
    "sex": pick(a, "Giới tính", {"Nam": 1, "Nữ": 0}),
    "cp": pick(a, "Loại đau ngực", {"Đau thắt điển hình": 1, "Không điển hình": 2,
                                   "Không do tim": 3, "Không triệu chứng": 4}),
    "trestbps": a.number_input("Huyết áp lúc nghỉ (mm Hg)", 80, 220, value=130),
    "chol": b.number_input("Cholesterol (mg/dl), để trống nếu không rõ", 80, 650, value=None),
    "fbs": pick(b, "Đường huyết đói > 120 mg/dl", {"Không": 0, "Có": 1}),
    "restecg": pick(b, "Điện tâm đồ lúc nghỉ", {"Bình thường": 0, "Bất thường ST-T": 1,
                                                "Phì đại thất trái": 2}),
    "thalach": b.number_input("Nhịp tim tối đa", 60, 220, value=150),
    "exang": pick(c, "Đau ngực khi gắng sức", {"Không": 0, "Có": 1}),
    "oldpeak": c.number_input("Độ chênh ST (oldpeak)", -3.0, 7.0, value=1.0, step=0.1),
    "slope": pick(c, "Độ dốc đoạn ST", {"Đi lên": 1, "Nằm ngang": 2, "Đi xuống": 3}),
    "ca": pick(c, "Số mạch máu chính (ca)", {"0": 0, "1": 1, "2": 2, "3": 3}),
    "thal": pick(c, "Xạ hình thallium (thal)", {"Bình thường": 3, "Khiếm khuyết cố định": 6,
                                                "Khiếm khuyết hồi phục": 7}),
}
if st.button("Dự đoán", type="primary"):
    row = pd.DataFrame([x])[NUM + CAT].astype(float)
    p = train().predict_proba(row)[0, 1]
    st.metric("Xác suất mô hình ước lượng", f"{p:.0%}")
    if p >= 0.5:
        st.error("Mô hình xếp vào nhóm CÓ nguy cơ mắc bệnh tim.")
    else:
        st.success("Mô hình xếp vào nhóm nguy cơ THẤP.")
