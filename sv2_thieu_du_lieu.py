"""SV2 - Phân tích và xử lý dữ liệu thiếu."""
from chung import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = load()
miss = (df[NUM + CAT].isna().groupby(df.site).mean() * 100).T[SITES]
miss["tat_ca"] = df[NUM + CAT].isna().mean() * 100
miss = miss[miss.tat_ca > 0].sort_values("tat_ca", ascending=False)
print("Tỉ lệ thiếu (%):")
print(miss.round(1).to_string())
miss.tat_ca.plot(kind="bar", figsize=(7, 4), rot=45)
plt.ylabel("Tỉ lệ thiếu (%)")
save("h_thieu.png")

Xtr, Xte, ytr, yte = split()
models = {"Logistic Regression": LogisticRegression(max_iter=5000), "SVM": SVC(),
          "Decision Tree": DecisionTreeClassifier(random_state=42),
          "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42)}
kinds = {"median_mode": "Trung vị / mode", "indicator": "Thêm cờ thiếu", "knn": "KNN (k=1)"}
res = pd.DataFrame({label: {n: cross_val_score(Pipeline([("pre", preprocess(k)), ("clf", m)]),
                                               Xtr, ytr, cv=CV, scoring="roc_auc").mean()
                            for n, m in models.items()}
                    for k, label in kinds.items()})
print("\nROC-AUC (5-fold CV, tham số mặc định):")
print(res.round(3).to_string())
res.to_csv(OUT / "dien_khuyet.csv", encoding="utf-8-sig")
res.plot(kind="bar", figsize=(7.5, 4), rot=0, ylim=(0.6, 1.0))
plt.ylabel("ROC-AUC"); plt.legend(loc="upper center", ncol=3)
save("h_dienkhuyet.png")
