# =============================================================
#  实验四 + 五：分类分析（决策树）+ 模型评价
#  数据集：Titanic.xlsx
#  目标：预测泰坦尼克乘客生还情况，评估模型性能
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve,
                              confusion_matrix, ConfusionMatrixDisplay,
                              classification_report)

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("实验四+五：决策树分类 & 模型评价")
print("=" * 60)

# ── 1. 读取数据 ──────────────────────────────────────────────
df = pd.read_excel("Titanic.xlsx")
print(f"\n【1】原始数据")
print(f"  行数: {df.shape[0]}, 列数: {df.shape[1]}")
print(f"  列名: {df.columns.tolist()}")
print(df.head())

# ── 2. 数据预处理 ────────────────────────────────────────────
print(f"\n【2】数据预处理")
df_clean = df.copy()

# 删除无用列
drop_cols = ["Name", "Ticket Number", "Cabin", "Life Boat"]
df_clean = df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns])

# 缺失值处理
missing = df_clean.isnull().sum()
print(f"  缺失情况:\n{missing[missing > 0]}")
df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median())
if "Port of Embarkation" in df_clean.columns:
    df_clean["Port of Embarkation"] = df_clean["Port of Embarkation"].fillna(
        df_clean["Port of Embarkation"].mode()[0])

# 目标变量: Yes/No → 1/0
df_clean["Survived"] = (df_clean["Survived"].astype(str).str.strip() == "Yes").astype(int)

# Passenger Class: First/Second/Third → 1/2/3
class_map = {"First": 1, "Second": 2, "Third": 3}
df_clean["Passenger Class"] = df_clean["Passenger Class"].map(class_map).fillna(3).astype(int)

# Sex: Female/Male → 0/1
df_clean["Sex"] = (df_clean["Sex"].astype(str).str.strip() == "Male").astype(int)

# Port of Embarkation
le = LabelEncoder()
df_clean["Port of Embarkation"] = le.fit_transform(df_clean["Port of Embarkation"].astype(str))

print(f"\n  预处理后数据预览:")
print(df_clean.head())

# ── 3. 特征选择 ──────────────────────────────────────────────
target = "Survived"
feature_cols = [c for c in df_clean.columns if c != target]
print(f"\n【3】特征: {feature_cols}")
print(f"  生还率: {df_clean[target].mean():.2%}")

X = df_clean[feature_cols].astype(float)
y = df_clean[target].astype(int)

# ── 4. 数据集划分 ────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\n【4】训练集: {X_train.shape[0]}，测试集: {X_test.shape[0]}")

# ── 5. 训练决策树（寻找最优深度）────────────────────────────
print(f"\n【5】寻找最优深度")
depths = range(2, 11)
train_accs, test_accs = [], []
for d in depths:
    dt_tmp = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt_tmp.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, dt_tmp.predict(X_train)))
    test_accs.append(accuracy_score(y_test, dt_tmp.predict(X_test)))
    print(f"  depth={d}: train={train_accs[-1]:.4f}, test={test_accs[-1]:.4f}")

best_d = list(depths)[np.argmax(test_accs)]
print(f"\n  最优深度 = {best_d}")

dt = DecisionTreeClassifier(max_depth=best_d, random_state=42,
                             criterion="gini", min_samples_split=5)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
y_prob = dt.predict_proba(X_test)[:, 1]

# ── 6. 决策树规则 ────────────────────────────────────────────
print(f"\n【6】决策树规则 (深度≤3):")
print(export_text(dt, feature_names=list(feature_cols), max_depth=3))

# ── 7. 特征重要性 ────────────────────────────────────────────
importance_df = pd.DataFrame({
    "Feature": feature_cols, "Importance": dt.feature_importances_
}).sort_values("Importance", ascending=False)
print(f"【7】特征重要性:")
print(importance_df.to_string(index=False))

# ── 8. 评价指标 ──────────────────────────────────────────────
print(f"\n{'='*60}\n实验五：模型评价\n{'='*60}")
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)
auc  = roc_auc_score(y_test, y_prob)
print(f"\n  准确率 (Accuracy) : {acc:.4f} ({acc*100:.2f}%)")
print(f"  精确率 (Precision): {prec:.4f}")
print(f"  召回率 (Recall)   : {rec:.4f}")
print(f"  F1 Score          : {f1:.4f}")
print(f"  AUC-ROC           : {auc:.4f}")
print(f"\n  分类报告:")
print(classification_report(y_test, y_pred, target_names=["Not Survived", "Survived"]))

# ── 9. 交叉验证 ──────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(dt, X, y, cv=skf, scoring="accuracy")
print(f"\n【9】5折交叉验证")
print(f"  各折: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  均值: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 10. 可视化 ───────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Exp4+5: Decision Tree Classification & Evaluation",
             fontsize=14, fontweight="bold")

# 10.1 深度 vs 准确率
ax1 = fig.add_subplot(3, 3, 1)
ax1.plot(list(depths), train_accs, "bo-", label="Train")
ax1.plot(list(depths), test_accs,  "ro-", label="Test")
ax1.axvline(x=best_d, color="green", linestyle="--", label=f"Best={best_d}")
ax1.set_title("Depth vs Accuracy")
ax1.set_xlabel("Max Depth"); ax1.set_ylabel("Accuracy")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

# 10.2 混淆矩阵
ax2 = fig.add_subplot(3, 3, 2)
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
    display_labels=["Not Survived", "Survived"]).plot(ax=ax2, colorbar=False, cmap="Blues")
ax2.set_title("Confusion Matrix")

# 10.3 ROC 曲线
ax3 = fig.add_subplot(3, 3, 3)
fpr, tpr, _ = roc_curve(y_test, y_prob)
ax3.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC={auc:.3f})")
ax3.plot([0,1],[0,1],"k--"); ax3.fill_between(fpr, tpr, alpha=0.1, color="darkorange")
ax3.set_title("ROC Curve"); ax3.set_xlabel("FPR"); ax3.set_ylabel("TPR")
ax3.legend(fontsize=9); ax3.grid(alpha=0.3)

# 10.4 特征重要性
ax4 = fig.add_subplot(3, 3, 4)
imp = importance_df.sort_values("Importance")
colors_imp = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(imp)))
ax4.barh(imp["Feature"], imp["Importance"], color=colors_imp)
ax4.set_title("Feature Importance"); ax4.set_xlabel("Importance"); ax4.grid(alpha=0.3, axis="x")

# 10.5 交叉验证
ax5 = fig.add_subplot(3, 3, 5)
bars = ax5.bar(range(1,6), cv_scores, color="mediumseagreen", alpha=0.8, edgecolor="white")
ax5.axhline(cv_scores.mean(), color="red", linestyle="--", label=f"Mean={cv_scores.mean():.3f}")
for bar, s in zip(bars, cv_scores):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002, f"{s:.3f}", ha="center", fontsize=8)
ax5.set_title("5-Fold Cross Validation"); ax5.set_xlabel("Fold"); ax5.set_ylabel("Accuracy")
ax5.set_ylim(0.65, 1.0); ax5.legend(fontsize=9); ax5.grid(alpha=0.3, axis="y")

# 10.6 生还率按性别
ax6 = fig.add_subplot(3, 3, 6)
surv_sex = df.groupby("Sex")["Survived"].apply(
    lambda x: (x.astype(str).str.strip() == "Yes").mean() * 100)
bars2 = ax6.bar(surv_sex.index, surv_sex.values, color=["#e74c3c","#3498db"], width=0.5)
for bar, val in zip(bars2, surv_sex.values):
    ax6.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f"{val:.1f}%", ha="center", fontsize=10)
ax6.set_title("Survival Rate by Sex"); ax6.set_ylabel("Survival Rate (%)"); ax6.set_ylim(0,100)
ax6.grid(alpha=0.3, axis="y")

# 10.7 生还率按客舱等级
ax7 = fig.add_subplot(3, 3, 7)
surv_class = df.groupby("Passenger Class")["Survived"].apply(
    lambda x: (x.astype(str).str.strip() == "Yes").mean() * 100)
bars3 = ax7.bar(surv_class.index, surv_class.values, color=["#f1c40f","#95a5a6","#cd7f32"], width=0.5)
for bar, val in zip(bars3, surv_class.values):
    ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f"{val:.1f}%", ha="center", fontsize=10)
ax7.set_title("Survival Rate by Passenger Class"); ax7.set_ylabel("Survival Rate (%)")
ax7.set_ylim(0,100); ax7.grid(alpha=0.3, axis="y")

# 10.8 年龄分布
ax8 = fig.add_subplot(3, 3, 8)
survived_mask = df_clean["Survived"] == 1
df_clean.loc[survived_mask,"Age"].hist(bins=20, ax=ax8, alpha=0.65, color="#2ecc71", label="Survived", density=True)
df_clean.loc[~survived_mask,"Age"].hist(bins=20, ax=ax8, alpha=0.65, color="#e74c3c", label="Not Survived", density=True)
ax8.set_title("Age Distribution by Survival"); ax8.set_xlabel("Age"); ax8.set_ylabel("Density")
ax8.legend(fontsize=9); ax8.grid(alpha=0.3)

# 10.9 决策树可视化
ax9 = fig.add_subplot(3, 3, 9)
plot_tree(dt, max_depth=3, feature_names=list(feature_cols),
          class_names=["No","Yes"], filled=True, ax=ax9, fontsize=7, rounded=True, impurity=False)
ax9.set_title("Decision Tree (depth ≤ 3)")

plt.tight_layout()
plt.savefig("exp4_5_classification_evaluation.png", dpi=120, bbox_inches="tight")
print(f"\n  图表已保存: exp4_5_classification_evaluation.png")
print("\n实验四+五完成 ✓")
