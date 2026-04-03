# =============================================================
#  实验六：多模型比较 + 逻辑回归
#  数据集：Titanic.xlsx（多模型）+ LogisticRegression_*.csv
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve,
                              confusion_matrix, ConfusionMatrixDisplay,
                              classification_report)

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ╔══════════════════════════════════════════════════════════╗
#  PART A：多模型比较（Titanic 数据集）
# ╚══════════════════════════════════════════════════════════╝
print("=" * 60)
print("实验六 Part A：多模型比较")
print("=" * 60)

# ── 1. 数据准备（与实验四相同）──────────────────────────────
df = pd.read_excel("Titanic.xlsx")
df_clean = df.drop(columns=["Name","Ticket Number","Cabin","Life Boat"], errors="ignore")
df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median())
df_clean["Passenger Fare"] = df_clean["Passenger Fare"].fillna(df_clean["Passenger Fare"].median())
df_clean["Port of Embarkation"] = df_clean["Port of Embarkation"].fillna(
    df_clean["Port of Embarkation"].mode()[0])
df_clean["Survived"] = (df_clean["Survived"].astype(str).str.strip() == "Yes").astype(int)
class_map = {"First": 1, "Second": 2, "Third": 3}
df_clean["Passenger Class"] = df_clean["Passenger Class"].map(class_map).fillna(3).astype(int)
df_clean["Sex"] = (df_clean["Sex"].astype(str).str.strip() == "Male").astype(int)
le = LabelEncoder()
df_clean["Port of Embarkation"] = le.fit_transform(df_clean["Port of Embarkation"].astype(str))

target = "Survived"
feature_cols = [c for c in df_clean.columns if c != target]
X = df_clean[feature_cols].astype(float)
y = df_clean[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"  训练集: {X_train.shape[0]}, 测试集: {X_test.shape[0]}")

# ── 2. 定义模型 ──────────────────────────────────────────────
models = {
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Naive Bayes":         GaussianNB(),
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)":           SVC(probability=True, random_state=42),
}
need_scale = {"Logistic Regression", "KNN (k=5)", "SVM (RBF)"}

# ── 3. 训练 & 评估 ───────────────────────────────────────────
print(f"\n【2】各模型评估结果")
print(f"{'模型':<22} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'AUC':>7}")
print("-" * 60)

results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    Xtr = X_train_sc if name in need_scale else X_train.values
    Xte = X_test_sc  if name in need_scale else X_test.values
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    results[name] = dict(Accuracy=acc, Precision=prec, Recall=rec,
                         F1=f1, AUC=auc, model=model,
                         y_pred=y_pred, y_prob=y_prob, scaled=(name in need_scale))
    print(f"  {name:<20} {acc:>7.4f} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f} {auc:>7.4f}")

best_name = max(results, key=lambda k: results[k]["AUC"])
print(f"\n  最佳模型 (AUC): {best_name}  AUC={results[best_name]['AUC']:.4f}")

# ── 4. 交叉验证 ──────────────────────────────────────────────
print(f"\n【3】5折交叉验证（准确率）")
cv_results = {}
for name, model in models.items():
    Xdata = pd.DataFrame(StandardScaler().fit_transform(X), columns=feature_cols) \
            if name in need_scale else X
    scores = cross_val_score(model, Xdata, y, cv=skf, scoring="accuracy")
    cv_results[name] = scores
    print(f"  {name:<22}: {scores.mean():.4f} ± {scores.std():.4f}")

# ╔══════════════════════════════════════════════════════════╗
#  PART B：逻辑回归详细分析
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "=" * 60)
print("实验六 Part B：逻辑回归详细分析（心脏病数据集）")
print("=" * 60)

lr_train = pd.read_csv("LogisticRegression_Training.csv")
lr_score = pd.read_csv("LogisticRegression_Scoring.csv")

print(f"\n【4】数据概况  训练集{lr_train.shape}  评分集{lr_score.shape}")
print(lr_train.head())
print(lr_train.dtypes)

# 预处理：编码所有字符串列
lr_target = "2nd_Heart_Attack"
le2 = LabelEncoder()
lr_clean = lr_train.copy()
for col in lr_clean.select_dtypes(include=["object","string"]).columns:
    lr_clean[col] = le2.fit_transform(lr_clean[col].astype(str))
lr_features = [c for c in lr_clean.columns if c != lr_target]
X_lr = lr_clean[lr_features].astype(float)
y_lr = lr_clean[lr_target].astype(int)

lr_score_clean = lr_score.copy()
for col in lr_score_clean.select_dtypes(include=["object","string"]).columns:
    lr_score_clean[col] = le2.fit_transform(lr_score_clean[col].astype(str))

sc_lr = StandardScaler()
X_lr_sc = sc_lr.fit_transform(X_lr)

X_lr_tr, X_lr_te, y_lr_tr, y_lr_te = train_test_split(
    X_lr_sc, y_lr, test_size=0.2, random_state=42, stratify=y_lr)

print(f"\n  目标变量分布:\n{y_lr.value_counts()}")
print(f"  阳性率（二次心脏病发作）: {y_lr.mean():.2%}")

# ── 训练逻辑回归 ─────────────────────────────────────────────
print(f"\n【5】训练逻辑回归模型")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_lr_tr, y_lr_tr)
y_lr_pred = lr_model.predict(X_lr_te)
y_lr_prob = lr_model.predict_proba(X_lr_te)[:, 1]

lr_coef = pd.DataFrame({
    "Feature": lr_features,
    "Coefficient": lr_model.coef_[0],
    "Odds Ratio": np.exp(lr_model.coef_[0])
}).sort_values("Coefficient", key=abs, ascending=False)
print(f"\n  特征系数 & 优势比 (Odds Ratio):")
print(lr_coef.to_string(index=False))

lr_acc  = accuracy_score(y_lr_te, y_lr_pred)
lr_prec = precision_score(y_lr_te, y_lr_pred, zero_division=0)
lr_rec  = recall_score(y_lr_te, y_lr_pred, zero_division=0)
lr_f1   = f1_score(y_lr_te, y_lr_pred, zero_division=0)
lr_auc  = roc_auc_score(y_lr_te, y_lr_prob)
print(f"\n【6】评估指标")
print(f"  准确率: {lr_acc:.4f}  精确率: {lr_prec:.4f}  召回率: {lr_rec:.4f}")
print(f"  F1    : {lr_f1:.4f}  AUC   : {lr_auc:.4f}")
print(f"\n  分类报告:")
print(classification_report(y_lr_te, y_lr_pred))
lr_cv = cross_val_score(LogisticRegression(max_iter=1000, random_state=42),
                         X_lr_sc, y_lr, cv=5, scoring="accuracy")
print(f"  5折交叉验证: {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")

# ── 可视化 ───────────────────────────────────────────────────
names = list(results.keys())
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle("Exp6: Multi-Model Comparison & Logistic Regression",
             fontsize=14, fontweight="bold")

gold = ["gold" if n == best_name else "steelblue" for n in names]

# 8.1 准确率对比
accs = [results[n]["Accuracy"] for n in names]
axes[0,0].bar(range(len(names)), accs, color=gold)
axes[0,0].set_xticks(range(len(names)))
axes[0,0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
axes[0,0].set_ylim(0.65, 1.0); axes[0,0].set_title("Accuracy Comparison")
axes[0,0].set_ylabel("Accuracy"); axes[0,0].grid(alpha=0.3, axis="y")

# 8.2 AUC 对比
aucs = [results[n]["AUC"] for n in names]
axes[0,1].bar(range(len(names)), aucs, color=gold)
axes[0,1].set_xticks(range(len(names)))
axes[0,1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
axes[0,1].set_ylim(0.65, 1.0); axes[0,1].set_title("AUC Comparison")
axes[0,1].set_ylabel("AUC"); axes[0,1].grid(alpha=0.3, axis="y")

# 8.3 所有模型 ROC
colors_r = plt.cm.tab10(np.linspace(0, 1, len(names)))
for i, name in enumerate(names):
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
    axes[0,2].plot(fpr, tpr, lw=1.5, color=colors_r[i],
                   label=f"{name[:12]} ({results[name]['AUC']:.2f})")
axes[0,2].plot([0,1],[0,1],"k--")
axes[0,2].set_title("ROC Curves - All Models")
axes[0,2].set_xlabel("FPR"); axes[0,2].set_ylabel("TPR")
axes[0,2].legend(fontsize=6); axes[0,2].grid(alpha=0.3)

# 8.4 交叉验证箱线图
cv_data = [cv_results[n] for n in names]
axes[1,0].boxplot(cv_data, labels=[n[:10] for n in names])
axes[1,0].set_title("Cross-Validation Accuracy Distribution")
axes[1,0].set_ylabel("Accuracy")
axes[1,0].tick_params(axis='x', rotation=30); axes[1,0].grid(alpha=0.3, axis="y")

# 8.5 雷达图
metrics = ["Accuracy","Precision","Recall","F1","AUC"]
N = len(metrics)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]
ax_r = fig.add_subplot(3, 3, 5, polar=True)
for i, name in enumerate(names):
    vals = [results[name][m] for m in metrics] + [results[name][metrics[0]]]
    ax_r.plot(angles, vals, "o-", lw=1.5, color=colors_r[i], label=name, markersize=3)
    ax_r.fill(angles, vals, alpha=0.04, color=colors_r[i])
ax_r.set_xticks(angles[:-1]); ax_r.set_xticklabels(metrics, fontsize=8)
ax_r.set_ylim(0.5, 1.0); ax_r.set_title("Radar Chart", pad=15)
ax_r.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.5, 1.1))

# 8.6 最佳模型混淆矩阵
best_res = results[best_name]
ConfusionMatrixDisplay(confusion_matrix(y_test, best_res["y_pred"]),
    display_labels=["No","Yes"]).plot(ax=axes[1,2], colorbar=False, cmap="Blues")
axes[1,2].set_title(f"Best Model CM: {best_name}")

# 8.7 逻辑回归 ROC
fpr_lr, tpr_lr, _ = roc_curve(y_lr_te, y_lr_prob)
axes[2,0].plot(fpr_lr, tpr_lr, color="darkorange", lw=2, label=f"LR (AUC={lr_auc:.3f})")
axes[2,0].plot([0,1],[0,1],"k--"); axes[2,0].fill_between(fpr_lr, tpr_lr, alpha=0.1, color="darkorange")
axes[2,0].set_title("Logistic Regression ROC (Heart Attack)")
axes[2,0].set_xlabel("FPR"); axes[2,0].set_ylabel("TPR")
axes[2,0].legend(); axes[2,0].grid(alpha=0.3)

# 8.8 逻辑回归系数
lr_s = lr_coef.sort_values("Coefficient")
bar_c = ["#e74c3c" if v > 0 else "#3498db" for v in lr_s["Coefficient"]]
axes[2,1].barh(lr_s["Feature"], lr_s["Coefficient"], color=bar_c)
axes[2,1].axvline(0, color="black", lw=0.8)
axes[2,1].set_title("Logistic Regression Coefficients")
axes[2,1].grid(alpha=0.3, axis="x")

# 8.9 逻辑回归混淆矩阵
ConfusionMatrixDisplay(confusion_matrix(y_lr_te, y_lr_pred),
    display_labels=["No 2nd Attack","2nd Attack"]).plot(
    ax=axes[2,2], colorbar=False, cmap="Oranges")
axes[2,2].set_title("Logistic Regression CM (Heart Attack)")

plt.tight_layout()
plt.savefig("exp6_multimodel_logistic.png", dpi=120, bbox_inches="tight")
print(f"\n  图表已保存: exp6_multimodel_logistic.png")

# 汇总表
summary = pd.DataFrame(
    {name: {m: round(results[name][m], 4) for m in ["Accuracy","Precision","Recall","F1","AUC"]}
     for name in names}).T
print(f"\n【汇总对比表】\n{summary.to_string()}")
summary.to_csv("model_comparison_summary.csv")
print(f"\n  汇总表已保存: model_comparison_summary.csv")
print("\n实验六完成 ✓")
