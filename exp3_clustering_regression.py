# =============================================================
#  实验三：聚类分析 + 线性回归
#  聚类数据集：ClusterAndDiscriminantAnalysis.csv (Weight, Cholesterol, Gender)
#  线性回归数据集：LinearRegression_Training.csv / _Scoring.csv
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ╔══════════════════════════════════════════════════════════╗
#  PART A：K-Means 聚类分析
# ╚══════════════════════════════════════════════════════════╝
print("=" * 60)
print("实验三 Part A：K-Means 聚类分析")
print("=" * 60)

# ── 1. 读取聚类数据 ──────────────────────────────────────────
df = pd.read_csv("ClusterAndDiscriminantAnalysis.csv")
print(f"\n【1】数据概况")
print(f"  行数: {df.shape[0]}, 列数: {df.shape[1]}")
print(f"  列名: {df.columns.tolist()}")
print(df.describe())
print(f"\n  Gender 分布:\n{df['Gender'].value_counts()}")

# ── 2. 特征预处理 ────────────────────────────────────────────
print(f"\n【2】特征预处理")
# Gender 编码
df["Gender_code"] = (df["Gender"] == "Male").astype(int)
features = ["Weight", "Cholesterol", "Gender_code"]
X = df[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"  特征标准化完成: {features}")

# ── 3. 肘部法确定最优 K ──────────────────────────────────────
print(f"\n【3】肘部法 (Elbow Method) 确定最优 K")
inertias = []
K_range = range(1, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    print(f"  K={k}: Inertia={km.inertia_:.2f}")

# ── 4. 使用 K=3 建模 ─────────────────────────────────────────
print(f"\n【4】K=3 聚类结果")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 聚类结果分析
cluster_summary = df.groupby("Cluster")[["Weight", "Cholesterol"]].mean().round(2)
cluster_summary["Count"] = df.groupby("Cluster").size()
cluster_summary["Male%"] = df.groupby("Cluster")["Gender_code"].mean().round(3) * 100
print(cluster_summary)

# 给聚类打标签
labels = {0: "Cluster-0", 1: "Cluster-1", 2: "Cluster-2"}
# 根据均值自动命名
means = df.groupby("Cluster")["Cholesterol"].mean()
sorted_clusters = means.sort_values().index.tolist()
label_map = {sorted_clusters[0]: "Low-Risk", 
             sorted_clusters[1]: "Mid-Risk", 
             sorted_clusters[2]: "High-Risk"}
df["ClusterLabel"] = df["Cluster"].map(label_map)
print(f"\n  聚类标签分配: {label_map}")
print(df["ClusterLabel"].value_counts())

# ╔══════════════════════════════════════════════════════════╗
#  PART B：线性回归
# ╚══════════════════════════════════════════════════════════╝
print("\n" + "=" * 60)
print("实验三 Part B：线性回归分析")
print("=" * 60)

# ── 5. 读取线性回归数据 ──────────────────────────────────────
train = pd.read_csv("LinearRegression_Training.csv")
score = pd.read_csv("LinearRegression_Scoring.csv")

print(f"\n【5】数据概况")
print(f"  训练集: {train.shape}, 评分集: {score.shape}")
print(f"  列名: {train.columns.tolist()}")
print(train.head())
print(train.describe())

# ── 6. 特征与标签 ────────────────────────────────────────────
print(f"\n【6】相关性分析")
print(train.corr().round(3))

target = "Heating_Oil"
feature_cols = [c for c in train.columns if c != target]
print(f"\n  目标变量: {target}")
print(f"  特征变量: {feature_cols}")

X_train = train[feature_cols]
y_train = train[target]
X_score = score[feature_cols] if target in score.columns else score
y_score = score[target] if target in score.columns else None

# ── 7. 训练线性回归模型 ──────────────────────────────────────
print(f"\n【7】训练线性回归模型")
model = LinearRegression()
model.fit(X_train, y_train)

print(f"  截距 (intercept): {model.intercept_:.4f}")
coef_df = pd.DataFrame({"Feature": feature_cols, "Coefficient": model.coef_})
coef_df["Abs_Coef"] = coef_df["Coefficient"].abs()
coef_df = coef_df.sort_values("Abs_Coef", ascending=False)
print(f"\n  各特征系数:")
print(coef_df[["Feature", "Coefficient"]].to_string(index=False))

# ── 8. 模型评估（在训练集上）────────────────────────────────
y_pred_train = model.predict(X_train)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train  = mean_absolute_error(y_train, y_pred_train)
r2_train   = r2_score(y_train, y_pred_train)

print(f"\n【8】训练集评估指标")
print(f"  R² (决定系数)      : {r2_train:.4f}")
print(f"  RMSE (均方根误差)  : {rmse_train:.4f}")
print(f"  MAE  (平均绝对误差): {mae_train:.4f}")

# 在评分集预测
y_pred_score = model.predict(X_score)
if y_score is not None:
    rmse_score = np.sqrt(mean_squared_error(y_score, y_pred_score))
    r2_score_val = r2_score(y_score, y_pred_score)
    print(f"\n  评分集 R²  : {r2_score_val:.4f}")
    print(f"  评分集 RMSE: {rmse_score:.4f}")

# ── 9. 可视化（聚类 + 回归）────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Exp3: Clustering & Linear Regression", fontsize=14, fontweight="bold")

colors = ["#3498db", "#e74c3c", "#2ecc71"]
cluster_names = sorted(df["ClusterLabel"].unique())

# 9.1 聚类散点图 (Weight vs Cholesterol)
for i, name in enumerate(cluster_names):
    subset = df[df["ClusterLabel"] == name]
    axes[0, 0].scatter(subset["Weight"], subset["Cholesterol"],
                       c=colors[i], label=name, alpha=0.6, s=40)
centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
axes[0, 0].scatter(centers_orig[:, 0], centers_orig[:, 1],
                   c="black", marker="X", s=200, label="Centroid")
axes[0, 0].set_title("K-Means: Weight vs Cholesterol")
axes[0, 0].set_xlabel("Weight")
axes[0, 0].set_ylabel("Cholesterol")
axes[0, 0].legend(fontsize=8)

# 9.2 肘部法图
axes[0, 1].plot(list(K_range), inertias, marker="o", color="coral")
axes[0, 1].axvline(x=3, color="green", linestyle="--", label="K=3 chosen")
axes[0, 1].set_title("Elbow Method")
axes[0, 1].set_xlabel("Number of Clusters K")
axes[0, 1].set_ylabel("Inertia")
axes[0, 1].legend()

# 9.3 各聚类 Cholesterol 分布
for i, name in enumerate(cluster_names):
    subset = df[df["ClusterLabel"] == name]["Cholesterol"]
    axes[0, 2].hist(subset, bins=15, alpha=0.6, label=name, color=colors[i])
axes[0, 2].set_title("Cholesterol Distribution by Cluster")
axes[0, 2].set_xlabel("Cholesterol")
axes[0, 2].legend()

# 9.4 回归：实际 vs 预测（训练集）
axes[1, 0].scatter(y_train, y_pred_train, alpha=0.5, color="steelblue", s=30)
mn, mx = y_train.min(), y_train.max()
axes[1, 0].plot([mn, mx], [mn, mx], "r--", label="Perfect fit")
axes[1, 0].set_title(f"Linear Reg: Actual vs Predicted (R²={r2_train:.3f})")
axes[1, 0].set_xlabel("Actual")
axes[1, 0].set_ylabel("Predicted")
axes[1, 0].legend()

# 9.5 系数重要性
coef_plot = coef_df.sort_values("Coefficient")
bar_colors = ["#e74c3c" if c > 0 else "#3498db" for c in coef_plot["Coefficient"]]
axes[1, 1].barh(coef_plot["Feature"], coef_plot["Coefficient"], color=bar_colors)
axes[1, 1].axvline(0, color="black", linewidth=0.8)
axes[1, 1].set_title("Feature Coefficients")
axes[1, 1].set_xlabel("Coefficient Value")

# 9.6 残差图
residuals = y_train - y_pred_train
axes[1, 2].scatter(y_pred_train, residuals, alpha=0.5, color="orchid", s=30)
axes[1, 2].axhline(0, color="red", linestyle="--")
axes[1, 2].set_title("Residual Plot")
axes[1, 2].set_xlabel("Predicted Value")
axes[1, 2].set_ylabel("Residual")

plt.tight_layout()
plt.savefig("exp3_cluster_regression.png", dpi=120, bbox_inches="tight")
print(f"\n  图表已保存: exp3_cluster_regression.png")
print("\n实验三完成 ✓")
