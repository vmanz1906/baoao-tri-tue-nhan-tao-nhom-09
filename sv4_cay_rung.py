"""SV4 - Decision Tree và Random Forest."""
from chung import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import validation_curve
from sklearn.tree import DecisionTreeClassifier, plot_tree

Xtr, Xte, ytr, yte = split()
dt = tune(DecisionTreeClassifier(random_state=42),
          {"clf__max_depth": [3, 4, 5, 7, None], "clf__min_samples_leaf": [1, 5, 10, 20]},
          Xtr, ytr)
rf = tune(RandomForestClassifier(n_estimators=300, random_state=42),
          {"clf__max_depth": [4, 6, None], "clf__min_samples_leaf": [1, 3, 5]}, Xtr, ytr)
for name, g in [("Decision Tree", dt), ("Random Forest", rf)]:
    print(f"== {name}")
    print("Tham số tốt nhất:", g.best_params_)
    print(f"ROC-AUC CV: {g.best_score_:.3f}")
    print("Test: " + "  ".join(f"{k} {v:.3f}" for k, v in evaluate(g.best_estimator_, Xte, yte).items()))

depths = list(range(1, 16))
tr, va = validation_curve(Pipeline([("pre", preprocess()),
                                    ("clf", DecisionTreeClassifier(random_state=42))]),
                          Xtr, ytr, param_name="clf__max_depth", param_range=depths,
                          cv=CV, scoring="roc_auc")
plt.figure(figsize=(7, 4))
plt.plot(depths, tr.mean(1), "o-", label="Huấn luyện")
plt.plot(depths, va.mean(1), "o-", label="Kiểm định chéo")
plt.xlabel("Độ sâu tối đa"); plt.ylabel("ROC-AUC"); plt.legend()
save("h_dosau.png")

pipe = dt.best_estimator_
cats = pipe["pre"].named_transformers_["cat"]["onehot"].get_feature_names_out(CAT)
plt.figure(figsize=(10, 5.5))
plot_tree(pipe["clf"], max_depth=2, feature_names=NUM + list(cats), filled=True,
          class_names=["Không", "Có"], fontsize=10, impurity=False)
save("h_cay.png")

imp = permutation_importance(rf.best_estimator_, Xte, yte, scoring="roc_auc",
                             n_repeats=20, random_state=42, n_jobs=-1)
s = pd.Series(imp.importances_mean, index=NUM + CAT).sort_values()
print("\n5 thuộc tính quan trọng nhất (Random Forest):")
print(s.tail(5).iloc[::-1].round(4).to_string())
s.plot(kind="barh", figsize=(7, 4.5))
plt.xlabel("Mức giảm ROC-AUC khi xáo trộn thuộc tính")
save("h_quantrong.png")
