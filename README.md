# README.md
```markdown
# FashionMNIST LightGBM 多分类实验复现指南
项目文件：Light_dpsk.py
基于LightGBM梯度提升树完成FashionMNIST服饰图像十分类，包含数据加载、归一化可视化、模型训练、多维度指标评估、混淆矩阵与错误样本可视化全流程，固定随机种子保证实验可复现。

## 一、项目功能简介
1. 自动下载加载FashionMNIST灰度图像数据集
2. 图像展平+像素0~255归一化至0~1，并可视化验证归一化效果
3. 划分训练集/验证集，使用LightGBM做多分类训练，内置早停防止过拟合
4. 输出完整模型评估指标：准确率、宏精确率、宏召回率、宏F1、多分类AUC
5. 生成混淆矩阵热力图、预测错误样本可视化图
6. 输出每类别详细分类报告

## 二、环境与依赖
### 1. Python版本要求
Python >= 3.7

### 2. 所需第三方库
| 库名 | 用途 |
| ---- | ---- |
| numpy | 图像数组数值计算 |
| matplotlib | 绘图可视化 |
| seaborn | 混淆矩阵热力图 |
| scikit-learn | 数据集划分、模型评价指标 |
| lightgbm | 梯度提升分类模型 |
| torch、torchvision | 加载FashionMNIST数据集 |

### 3. 一键安装依赖命令
```bash
# pip安装
pip install numpy matplotlib seaborn scikit-learn lightgbm torch torchvision
```

### Conda虚拟环境安装（推荐，无版本冲突）
```bash
# 创建虚拟环境
conda create -n fashion_lgb python=3.8
# 激活环境
conda activate fashion_lgb
# 安装基础库
conda install numpy matplotlib seaborn scikit-learn -c conda-forge
# 安装lightgbm
conda install lightgbm -c conda-forge
# 安装pytorch（CPU版）
conda install pytorch torchvision cpuonly -c pytorch
```

## 三、数据准备
1. 无需手动下载数据集，代码运行时自动下载至`./data/FashionMNIST`文件夹
2. 数据集构成：
   - 训练集：60000张28×28灰度图，10个服饰类别
   - 测试集：10000张28×28灰度图
3. 下载失败解决方案：
   手动下载4个gz文件放入`./data/FashionMNIST/raw`目录：
   - train-images-idx3-ubyte.gz
   - train-labels-idx1-ubyte.gz
   - t10k-images-idx3-ubyte.gz
   - t10k-labels-idx1-ubyte.gz

## 四、运行步骤
1. 将代码保存为 `Light_dpsk.py`，放置于任意无中文路径文件夹
2. 打开终端/命令行，进入代码所在目录
3. 执行运行命令
```bash
python Light_dpsk.py
```
4. 执行流程说明
   1. 加载数据，首次运行自动下载数据集
   2. 绘制归一化对比可视化图 `preprocess_comparison_new.png`
   3. 划分训练/验证集，启动LightGBM训练，每50轮打印日志，20轮无提升自动早停
   4. 在测试集上预测，控制台打印全部评价指标与分类报告
   5. 生成混淆矩阵图 `confusion_matrix.png`
   6. 随机抽取5张预测错误样本绘图 `error_cases.png`
   7. 控制台输出`全部完成！`代表实验结束

## 五、输出文件说明
运行完成后，当前目录生成3张图片：
1. preprocess_comparison_new.png：原始图像、像素线性变换、像素分布箱线对比图
2. confusion_matrix.png：测试集十分类混淆矩阵热力图
3. error_cases.png：真实标签与预测标签不符的错误样本展示

## 六、实验复现保障
代码内全部随机操作固定种子`random_state=42`：
1. 训练验证集划分固定随机种子
2. LightGBM模型训练固定随机种子
3. 可视化采样、错误样本抽取使用固定随机逻辑
在相同环境下运行可得到几乎一致的实验指标
### 参考指标区间（默认参数）
- Accuracy: 0.89 ~ 0.90
- Macro Precision / Recall / F1: 0.89左右
- Macro AUC: ≈0.98

## 七、常见问题解决
1. 绘图中文乱码
代码内置多套中文字体适配Windows/Linux/Mac，若仍乱码，替换`plt.rcParams['font.sans-serif']`为本地已安装中文字体名称
2. 内存占用过高
修改可视化部分`np.random.choice(X_train.shape[0], 1000, replace=False)`中1000为更小数值（如500）减少像素采样量
3. LightGBM训练速度慢
调小`num_leaves`、增大`learning_rate`；或修改参数`n_jobs`指定CPU核心数
4. 弹窗绘图阻塞程序
无GUI服务器运行时，在代码最顶部添加：
```python
import matplotlib
matplotlib.use('Agg')
```
关闭图形弹窗，仅保存图片文件

## 八、自定义修改拓展
1. 调整模型超参：修改代码`params`字典内学习率、叶子数、采样比例等
2. 保存训练模型：取消注释`model.save_model('lightgbm_fashionmnist.txt')`
3. 增加K折交叉验证：引入sklearn KFold模块验证模型稳定性
4. 增加图像特征工程：提取灰度均值、方差等辅助特征提升精度
```

