# =============================================================
#  实验一：数据预处理
#  数据集：online_retail_II.xlsx
#  目标：清洗数据，处理缺失值、异常值、重复值，生成干净数据集
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 1. 读取数据 ──────────────────────────────────────────────
print("=" * 60)
print("实验一：数据预处理")
print("=" * 60)

df = pd.read_excel("online_retail_II.xlsx")
print(f"\n【1】原始数据概况")
print(f"  行数: {df.shape[0]}, 列数: {df.shape[1]}")
print(f"  列名: {df.columns.tolist()}")
print(f"\n  前5行预览:")
print(df.head())

# ── 2. 基本信息 ──────────────────────────────────────────────
print(f"\n【2】数据类型 & 缺失情况")
print(df.dtypes)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
miss_df = pd.DataFrame({"缺失数量": missing, "缺失比例(%)": missing_pct})
print(miss_df[miss_df["缺失数量"] > 0])

# ── 3. 处理缺失值 ────────────────────────────────────────────
print(f"\n【3】处理缺失值")
df_clean = df.copy()

# 删除 Customer ID 缺失的行（无法确定购买者，无分析价值）
before = len(df_clean)
df_clean = df_clean.dropna(subset=["Customer ID"])
print(f"  删除 Customer ID 缺失的行: {before} → {len(df_clean)} 行")

# Description 缺失较少，用 'Unknown' 填充
df_clean["Description"] = df_clean["Description"].fillna("Unknown")
print(f"  Description 缺失用 'Unknown' 填充")

# ── 4. 处理重复值 ────────────────────────────────────────────
print(f"\n【4】处理重复值")
dup_count = df_clean.duplicated().sum()
print(f"  重复行数量: {dup_count}")
df_clean = df_clean.drop_duplicates()
print(f"  去重后行数: {len(df_clean)}")

# ── 5. 处理异常值 ────────────────────────────────────────────
print(f"\n【5】处理异常值")

# Quantity < 0 表示退货，Price <= 0 表示无效记录
print(f"  Quantity < 0 的记录 (退货): {(df_clean['Quantity'] < 0).sum()}")
print(f"  Price <= 0 的记录: {(df_clean['Price'] <= 0).sum()}")

# 保留退货记录作参考，但过滤Price<=0
df_clean = df_clean[df_clean["Price"] > 0]
print(f"  过滤 Price <= 0 后行数: {len(df_clean)}")

# 用 IQR 法检测 Price 极端异常值
Q1 = df_clean["Price"].quantile(0.25)
Q3 = df_clean["Price"].quantile(0.75)
IQR = Q3 - Q1
upper = Q3 + 3 * IQR   # 使用3倍IQR（零售数据合理范围较宽）
outliers = (df_clean["Price"] > upper).sum()
print(f"  Price 极端异常值(>{upper:.2f}): {outliers} 条，予以保留（高端商品）")

# ── 6. 数据类型转换 ──────────────────────────────────────────
print(f"\n【6】数据类型规范化")
df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])
df_clean["Customer ID"] = df_clean["Customer ID"].astype(int)
print(f"  InvoiceDate 转换为 datetime")
print(f"  Customer ID 转换为 int")

# ── 7. 派生新特征 ────────────────────────────────────────────
print(f"\n【7】特征工程（新增字段）")
df_clean["TotalAmount"] = df_clean["Quantity"] * df_clean["Price"]
df_clean["Year"]  = df_clean["InvoiceDate"].dt.year
df_clean["Month"] = df_clean["InvoiceDate"].dt.month
df_clean["IsReturn"] = df_clean["Quantity"] < 0
print(f"  新增字段: TotalAmount, Year, Month, IsReturn")

# ── 8. 清洗后概况 ────────────────────────────────────────────
print(f"\n【8】清洗后数据概况")
print(df_clean.describe())
print(f"\n  各国家订单数量 Top5:")
print(df_clean["Country"].value_counts().head())

# ── 9. 可视化 ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Exp1: Data Preprocessing - Data Overview", fontsize=14, fontweight="bold")

# 9.1 缺失值条形图
miss_plot = pd.DataFrame({"Missing %": missing_pct})
miss_plot[miss_plot["Missing %"] > 0].plot(kind="bar", ax=axes[0, 0], color="coral", legend=False)
axes[0, 0].set_title("Missing Value Rate (%)")
axes[0, 0].set_ylabel("Missing Rate (%)")
axes[0, 0].tick_params(axis='x', rotation=30)

# 9.2 各月销售额
monthly = df_clean[df_clean["Quantity"] > 0].groupby(
    ["Year", "Month"])["TotalAmount"].sum().reset_index()
monthly["Period"] = monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str).str.zfill(2)
axes[0, 1].plot(monthly["Period"], monthly["TotalAmount"] / 1e6, marker="o", color="steelblue")
axes[0, 1].set_title("Monthly Sales Amount (M)")
axes[0, 1].set_ylabel("Sales (Million)")
axes[0, 1].tick_params(axis='x', rotation=45)

# 9.3 Top10 国家
top_countries = df_clean.groupby("Country")["TotalAmount"].sum().nlargest(10)
top_countries.plot(kind="barh", ax=axes[1, 0], color="mediumseagreen")
axes[1, 0].set_title("Top 10 Countries by Sales")
axes[1, 0].set_xlabel("Total Amount")

# 9.4 Price 分布直方图
df_clean[df_clean["Price"] < 50]["Price"].hist(bins=50, ax=axes[1, 1], color="orchid", edgecolor="white")
axes[1, 1].set_title("Price Distribution (Price < 50)")
axes[1, 1].set_xlabel("Price")
axes[1, 1].set_ylabel("Count")

plt.tight_layout()
plt.savefig("exp1_preprocessing.png", dpi=120, bbox_inches="tight")
print(f"\n  图表已保存: exp1_preprocessing.png")

# ── 10. 保存清洗后数据 ───────────────────────────────────────
df_clean.to_csv("online_retail_II_cleaned.csv", index=False)
print(f"  清洗后数据已保存: online_retail_II_cleaned.csv")
print(f"\n  最终数据集大小: {df_clean.shape[0]} 行 × {df_clean.shape[1]} 列")
print("\n实验一完成 ✓")
