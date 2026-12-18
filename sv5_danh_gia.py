"""SV5 - Đánh giá, so sánh 4 mô hình."""
from chung import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

Xtr, Xte, ytr, yte = split()
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1, 10]}),
    "SVM": (SVC(), {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=42),
                      {"clf__max_depth": [3, 4, 5, 7, None], "clf__min_samples_leaf": [1, 5, 10, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=42),
                      {"clf__max_depth": [4, 6, None], "clf__min_samples_leaf": [1, 3, 5]}),
}
fitted, rows = {}, {}
for name, (m, grid) in MODELS.items():
    g = tune(m, grid, Xtr, ytr)
    fitted[name] = g.best_estimator_
    rows[name] = {"CV AUC": g.best_score_,
                  "CV std": g.cv_results_["std_test_score"][g.best_index_],
                  **evaluate(g.best_estimator_, Xte, yte)}
res = pd.DataFrame(rows).T
print("Số mẫu test:", len(yte))
print(res.round(3).to_string())
res.to_csv(OUT / "so_sanh.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, m in fitted.items():
    RocCurveDisplay.from_predictions(yte, scores(m, Xte), name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1)
save("h_roc.png")
fig, axes = plt.subplots(2, 2, figsize=(8, 7))
for ax, (name, m) in zip(axes.flat, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(m, Xte, yte, ax=ax, colorbar=False,
                                          display_labels=["Không", "Có"])
    ax.set_title(name); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
save("h_nhamlan.png")

df = load()
best = res["CV AUC"].idxmax()
print(f"\nBỏ một nơi ra làm test - mô hình {best}:")
for s in SITES:
    a, b = df.site != s, df.site == s
    m = fitted[best].fit(df[a][NUM + CAT], df[a].target)
    print(f"  {s:12s} n={b.sum():3d} tỉ lệ bệnh={df[b].target.mean():.2f} "
          f"AUC={roc_auc_score(df[b].target, scores(m, df[b][NUM + CAT])):.3f} "
          f"Acc={accuracy_score(df[b].target, m.predict(df[b][NUM + CAT])):.3f}")
