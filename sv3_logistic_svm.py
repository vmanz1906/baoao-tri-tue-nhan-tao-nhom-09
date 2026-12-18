"""SV3 - Logistic Regression và SVM."""
from chung import *
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

Xtr, Xte, ytr, yte = split()
lr = tune(LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1, 10]}, Xtr, ytr)
svm = tune(SVC(), {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}, Xtr, ytr)
for name, g in [("Logistic Regression", lr), ("SVM (RBF)", svm)]:
    print(f"== {name}")
    print("Tham số tốt nhất:", g.best_params_)
    print(f"ROC-AUC CV: {g.best_score_:.3f}")
    print("Test: " + "  ".join(f"{k} {v:.3f}" for k, v in evaluate(g.best_estimator_, Xte, yte).items()))

r = pd.DataFrame(lr.cv_results_)
plt.figure(figsize=(7, 4))
plt.semilogx(r.param_clf__C.astype(float), r.mean_train_score, "o-", label="Huấn luyện")
plt.semilogx(r.param_clf__C.astype(float), r.mean_test_score, "o-", label="Kiểm định chéo")
plt.xlabel("C"); plt.ylabel("ROC-AUC"); plt.legend()
save("h_lr_C.png")

pipe = lr.best_estimator_
ct = pipe["pre"]
cats = ct.named_transformers_["cat"]["onehot"].get_feature_names_out(CAT)
coef = pd.Series(pipe["clf"].coef_[0], index=NUM + list(cats)).sort_values(key=abs).tail(12)
coef.plot(kind="barh", figsize=(7, 4.5))
plt.xlabel("Hệ số (dương: tăng khả năng có bệnh)")
save("h_lr_heso.png")
