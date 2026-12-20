import pandas as pd
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, cohen_kappa_score
)

# 1. 读取数据, 预测好的数据， 概率大0.6为类别1D
df = pd.read_excel(r"测试结果地址")
y_test = df["true_label"].astype(int).to_numpy()
y_pred = df["pred_label"].astype(int).to_numpy()

n = len(y_test)
print(f"样本总数: {n}, 类别分布: {np.bincount(y_test)}")

# 2. Bootstrap 参数
n_bootstraps = 2000
ci_level = 95
np.random.seed(42)
alpha = (100 - ci_level) / 2  # 2.5

# 3. 存储每次重采样结果
keys = [
    'Precision_0', 'Precision_1', 'Recall_0', 'Recall_1', 'F1_0', 'F1_1',
    'Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1',
    'Weighted_Precision', 'Weighted_Recall', 'Weighted_F1', 'Kappa'
]
boot_results = {k: [] for k in keys}

# 4. 循环重采样计算
for _ in range(n_bootstraps):
    idx = np.random.choice(n, size=n, replace=True)
    yt = y_test[idx]
    yp = y_pred[idx]

    # 若重采样后某一类完全缺失，跳过该次
    if len(np.unique(yt)) < 2:
        continue

    # 单类指标
    p = precision_score(yt, yp, average=None, labels=[0, 1], zero_division=0)
    r = recall_score(yt, yp, average=None, labels=[0, 1], zero_division=0)
    f = f1_score(yt, yp, average=None, labels=[0, 1], zero_division=0)

    boot_results['Precision_0'].append(p[0])
    boot_results['Precision_1'].append(p[1])
    boot_results['Recall_0'].append(r[0])
    boot_results['Recall_1'].append(r[1])
    boot_results['F1_0'].append(f[0])
    boot_results['F1_1'].append(f[1])

    # 整体指标
    boot_results['Accuracy'].append(accuracy_score(yt, yp))

    # Macro / Weighted
    boot_results['Macro_Precision'].append(precision_score(yt, yp, average='macro', zero_division=0))
    boot_results['Macro_Recall'].append(recall_score(yt, yp, average='macro', zero_division=0))
    boot_results['Macro_F1'].append(f1_score(yt, yp, average='macro', zero_division=0))

    boot_results['Weighted_Precision'].append(precision_score(yt, yp, average='weighted', zero_division=0))
    boot_results['Weighted_Recall'].append(recall_score(yt, yp, average='weighted', zero_division=0))
    boot_results['Weighted_F1'].append(f1_score(yt, yp, average='weighted', zero_division=0))

    # Kappa
    boot_results['Kappa'].append(cohen_kappa_score(yt, yp))

# 5. 原始点估计
orig_p = precision_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)
orig_r = recall_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)
orig_f = f1_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)

point = {
    'Precision_0': orig_p[0], 'Precision_1': orig_p[1],
    'Recall_0': orig_r[0], 'Recall_1': orig_r[1],
    'F1_0': orig_f[0], 'F1_1': orig_f[1],
    'Accuracy': accuracy_score(y_test, y_pred),
    'Macro_Precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
    'Macro_Recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
    'Macro_F1': f1_score(y_test, y_pred, average='macro', zero_division=0),
    'Weighted_Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
    'Weighted_Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
    'Weighted_F1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
    'Kappa': cohen_kappa_score(y_test, y_pred)
}

# 6. 计算 95% CI
summary = {}
for k in keys:
    vals = np.array(boot_results[k])
    lo = np.percentile(vals, alpha)
    hi = np.percentile(vals, 100 - alpha)
    summary[k] = (point[k], lo, hi)

# 7. 打印表格（对齐图片格式）
print("\n" + "="*70)
print(f"{'Metric':<20} {'Value':<8} {'95% CI':<20}")
print("-"*70)
for k in keys:
    v, lo, hi = summary[k]
    print(f"{k:<20} {v:<8.2f} ({lo:.2f}–{hi:.2f})")
print("="*70)

# 8. 可选：保存到 Excel
out = pd.DataFrame([
    {'Metric': k, 'Value': round(summary[k][0], 2),
     'CI_Lower': round(summary[k][1], 2), 'CI_Upper': round(summary[k][2], 2)}
    for k in keys
])
out.to_excel(r"保存测试结果", index=False)
print("结果已保存至 bootstrap_ci_result.xlsx")