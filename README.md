# data_mining
# 数据挖掘上机实验 - Python 版本

## 环境要求

```bash
pip install -r requirements.txt
```

## 数据集放置（与 .py 文件同目录）

| 文件名 | 用于 |
|--------|------|
| `online_retail_II.xlsx` | 实验一（预处理）|
| `AssociationAnalysisData.xlsx` | 实验二（关联分析）|
| `ClusterAndDiscriminantAnalysis.csv` | 实验三（聚类）|
| `LinearRegression_Training.csv` | 实验三（线性回归）|
| `LinearRegression_Scoring.csv` | 实验三（线性回归）|
| `Titanic.xlsx` | 实验四+五（分类+评价）、实验六（多模型）|
| `LogisticRegression_Training.csv` | 实验六（逻辑回归）|
| `LogisticRegression_Scoring.csv` | 实验六（逻辑回归）|

## 运行方式

```bash
# 在数据集所在目录运行
python exp1_preprocessing.py
python exp2_association.py
python exp3_clustering_regression.py
python exp4_5_classification_evaluation.py
python exp6_multimodel_logistic.py
```

## 实验内容

| 文件 | 实验内容 | 核心方法 |
|------|---------|---------|
| `exp1_preprocessing.py` | 数据预处理 | 缺失值/重复值/异常值处理，特征工程 |
| `exp2_association.py` | 关联分析 | Apriori 算法，频繁项集，关联规则 |
| `exp3_clustering_regression.py` | 聚类 + 线性回归 | K-Means（肘部法选K），LinearRegression |
| `exp4_5_classification_evaluation.py` | 分类 + 模型评价 | 决策树，混淆矩阵，ROC，交叉验证 |
| `exp6_multimodel_logistic.py` | 多模型比较 + 逻辑回归 | DT/RF/GBDT/LR/NB/KNN/SVM 对比，雷达图 |

## 每个实验产出

- 控制台打印详细分析结果
- 保存对应图表（.png）
- 实验二导出关联规则（.csv）
- 实验六导出模型对比汇总（.csv）
