# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
import lightgbm as lgb
import torch
from torchvision.datasets import FashionMNIST

# ======================== 解决中文乱码 ========================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ======================== 1. 加载数据 ========================
print("加载数据...")
train_dataset = FashionMNIST(root='./data', train=True, download=True)
test_dataset = FashionMNIST(root='./data', train=False, download=True)

X_train = train_dataset.data.numpy()
y_train = train_dataset.targets.numpy()
X_test = test_dataset.data.numpy()
y_test = test_dataset.targets.numpy()

# ======================== 2. 预处理 ========================
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)
X_train_norm = X_train_flat / 255.0
X_test_norm = X_test_flat / 255.0

X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train_norm, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# ======================== 3. 数据可视化（全新对比方法） ========================
# 选取一个样本用于展示
sample_idx = 0
sample_raw = X_train[sample_idx]           # (28,28) uint8
sample_flat = X_train_flat[sample_idx]     # (784,)
sample_norm = X_train_norm[sample_idx]     # (784,)

fig = plt.figure(figsize=(16, 5))

# ---- 子图1：原始图像（带颜色条） ----
ax1 = plt.subplot(1, 3, 1)
im1 = ax1.imshow(sample_raw, cmap='gray', vmin=0, vmax=255)
ax1.set_title('原始图像 (像素值 0~255)')
ax1.axis('off')
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

# ---- 子图2：原始 vs 归一化后像素值的散点图（对角线） ----
ax2 = plt.subplot(1, 3, 2)
# 取前 500 个像素点避免过于密集（实际可全部）
ax2.scatter(sample_flat[:500], sample_norm[:500] * 255, alpha=0.5, s=10)
ax2.plot([0, 255], [0, 255], 'r--', label='y = x (理想线性)')
ax2.set_xlabel('原始像素值')
ax2.set_ylabel('归一化后 × 255')
ax2.set_title('像素值线性变换验证')
ax2.legend()
ax2.grid(True, alpha=0.3)

# ---- 子图3：原始和归一化后像素分布的箱线图（对比整体分布） ----
ax3 = plt.subplot(1, 3, 3)
# 提取全部样本的像素值（随机取 1000 张图像的像素以加速绘图）
random_indices = np.random.choice(X_train.shape[0], 1000, replace=False)
raw_pixels = X_train_flat[random_indices].flatten()          # 约 1000*784 = 784k 个值
norm_pixels = X_train_norm[random_indices].flatten() * 255   # 缩放回 0~255 以便比较

# 绘制箱线图
data_to_plot = [raw_pixels, norm_pixels]
ax3.boxplot(data_to_plot, tick_labels=['原始像素', '归一化后×255'], patch_artist=True,
            boxprops=dict(facecolor='lightblue'), medianprops=dict(color='red'))
ax3.set_ylabel('像素值')
ax3.set_title('像素值分布对比（基于1000张图像）')
ax3.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('preprocess_comparison_new.png', dpi=300, bbox_inches='tight')
plt.show()

# ======================== 4. 训练 LightGBM  ========================
params = {
    'objective': 'multiclass',
    'num_class': 10,
    'boosting_type': 'gbdt',
    'metric': 'multi_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42,
    'n_jobs': -1
}

train_data = lgb.Dataset(X_train_split, label=y_train_split)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

print("\n训练 LightGBM...")
model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, val_data],
    num_boost_round=200,
    callbacks=[lgb.early_stopping(20), lgb.log_evaluation(50)]
)

# ======================== 5. 评估与可视化（同前） ========================
y_pred_proba = model.predict(X_test_norm)
y_pred = np.argmax(y_pred_proba, axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')
auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')

print("\n========== 测试集指标 ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"AUC:       {auc:.4f}")

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
plt.xlabel('预测')
plt.ylabel('真实')
plt.title('混淆矩阵')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n分类报告:")
print(classification_report(y_test, y_pred, digits=4))

# 错误案例
mis_idx = np.where(y_pred != y_test)[0]
print(f"\n错误数: {len(mis_idx)} ({len(mis_idx)/len(y_test)*100:.2f}%)")
if len(mis_idx) >= 5:
    sample_idx = np.random.choice(mis_idx, 5, replace=False)
    plt.figure(figsize=(12,6))
    for i, idx in enumerate(sample_idx):
        plt.subplot(1,5,i+1)
        plt.imshow(X_test[idx], cmap='gray')
        plt.title(f"真:{y_test[idx]}\n预:{y_pred[idx]}")
        plt.axis('off')
    plt.suptitle('典型错误案例')
    plt.savefig('error_cases.png', dpi=300, bbox_inches='tight')
    plt.show()

# model.save_model('lightgbm_fashionmnist.txt')
print("\n全部完成！")