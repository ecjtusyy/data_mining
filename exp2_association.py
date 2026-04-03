# =============================================================
#  实验二：关联分析
#  数据集：AssociationAnalysisData.xlsx
#  目标：使用 Apriori 算法挖掘频繁项集和关联规则
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("实验二：关联分析 (Apriori)")
print("=" * 60)

# ── 1. 读取数据 ──────────────────────────────────────────────
df = pd.read_excel("AssociationAnalysisData.xlsx")
print(f"\n【1】原始数据")
print(f"  行数: {df.shape[0]}, 列数: {df.shape[1]}")
print(f"  列名: {df.columns.tolist()}")
print(df.head())

# ── 2. 了解数据含义 ──────────────────────────────────────────
# 字段包含:
#   Elapsed_Time, Time_in_Community (连续/分类)
#   Gender, Working (二值)
#   Age, Family (连续)
#   Hobbies, Social_Club, Political, Religious, Support_Group (0/1 二值)

print(f"\n【2】字段分析")
print(f"  Working 分布: {df['Working'].value_counts().to_dict()}")
print(f"  Time_in_Community: {df['Time_in_Community'].value_counts().to_dict()}")
int_cols = ["Hobbies", "Social_Club", "Political", "Religious", "Support_Group"]
for col in int_cols:
    rate = df[col].mean() * 100
    print(f"  {col}: {rate:.1f}% 参与")

# ── 3. 构建事务数据集 ────────────────────────────────────────
print(f"\n【3】构建事务矩阵")

df_trans = df.copy()

# Working: Yes/No → bool
df_trans["IsWorking"] = (df_trans["Working"] == "Yes")

# 时间在社区
df_trans["LongTime"]   = (df_trans["Time_in_Community"] == "Long")
df_trans["MediumTime"] = (df_trans["Time_in_Community"] == "Medium")

# 年龄分组
df_trans["YoungAge"]  = (df_trans["Age"] < 35)
df_trans["MiddleAge"] = ((df_trans["Age"] >= 35) & (df_trans["Age"] < 55))
df_trans["OldAge"]    = (df_trans["Age"] >= 55)

# 有家庭成员
df_trans["HasFamily"] = (df_trans["Family"] > 0)

# 整合所有事务字段
item_cols = ["IsWorking", "LongTime", "MediumTime",
             "YoungAge", "MiddleAge", "OldAge", "HasFamily",
             "Hobbies", "Social_Club", "Political", "Religious", "Support_Group"]

# 转为bool矩阵（mlxtend要求）
basket = df_trans[item_cols].astype(bool)
print(f"  事务矩阵大小: {basket.shape}")
print(basket.head())

# ── 4. Apriori 频繁项集 ──────────────────────────────────────
print(f"\n【4】Apriori 频繁项集挖掘 (min_support=0.3)")
frequent_items = apriori(basket, min_support=0.3, use_colnames=True)
frequent_items["length"] = frequent_items["itemsets"].apply(len)
frequent_items = frequent_items.sort_values("support", ascending=False)

print(f"  找到频繁项集数量: {len(frequent_items)}")
print(f"\n  Top 15 频繁项集:")
print(frequent_items.head(15).to_string(index=False))

# ── 5. 关联规则挖掘 ─────────────────────────────────────────
print(f"\n【5】关联规则挖掘 (min_confidence=0.6)")
rules = association_rules(frequent_items, metric="confidence", min_threshold=0.6)
rules = rules.sort_values("lift", ascending=False)

print(f"  生成关联规则数量: {len(rules)}")
print(f"\n  Top 15 规则（按 lift 排序）:")
display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
print(rules[display_cols].head(15).to_string(index=False))

# ── 6. 筛选高价值规则 ────────────────────────────────────────
print(f"\n【6】高价值规则筛选 (lift>1.2 & confidence>0.7)")
strong_rules = rules[(rules["lift"] > 1.2) & (rules["confidence"] > 0.7)]
print(f"  高价值规则数量: {len(strong_rules)}")
if len(strong_rules) > 0:
    print(strong_rules[display_cols].head(10).to_string(index=False))

# ── 7. 可视化 ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Exp2: Association Analysis Results", fontsize=14, fontweight="bold")

# 7.1 频繁项集支持度分布
freq_by_len = frequent_items.groupby("length")["support"].mean()
freq_by_len.plot(kind="bar", ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Avg Support by Itemset Length")
axes[0, 0].set_xlabel("Itemset Length")
axes[0, 0].set_ylabel("Average Support")
axes[0, 0].tick_params(axis='x', rotation=0)

# 7.2 Top10 频繁单项
single = frequent_items[frequent_items["length"] == 1].copy()
single["item"] = single["itemsets"].apply(lambda x: list(x)[0])
single = single.nlargest(10, "support")
axes[0, 1].barh(single["item"], single["support"], color="coral")
axes[0, 1].set_title("Top 10 Frequent Single Items")
axes[0, 1].set_xlabel("Support")

# 7.3 Support vs Confidence 散点图
sc = axes[1, 0].scatter(rules["support"], rules["confidence"],
                         c=rules["lift"], cmap="YlOrRd", alpha=0.7, s=60)
plt.colorbar(sc, ax=axes[1, 0], label="Lift")
axes[1, 0].set_title("Support vs Confidence (color=Lift)")
axes[1, 0].set_xlabel("Support")
axes[1, 0].set_ylabel("Confidence")

# 7.4 Lift 分布直方图
rules["lift"].hist(bins=30, ax=axes[1, 1], color="mediumseagreen", edgecolor="white")
axes[1, 1].axvline(x=1.0, color="red", linestyle="--", label="Lift=1 (random)")
axes[1, 1].set_title("Lift Distribution")
axes[1, 1].set_xlabel("Lift")
axes[1, 1].set_ylabel("Count")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("exp2_association.png", dpi=120, bbox_inches="tight")
print(f"\n  图表已保存: exp2_association.png")

# 导出规则
rules[display_cols].to_csv("association_rules_output.csv", index=False)
print(f"  关联规则已保存: association_rules_output.csv")
print("\n实验二完成 ✓")
