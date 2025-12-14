# Random Forest Spectral Analysis Project

本项目旨在利用随机森林 (Random Forest) 算法替代原有的 PLS-DA 模型，对西瓜光谱数据进行建模与预测，以区分正常果与水脱果。

## 项目结构

- **Spectra Data/**: 存放光谱数据文件 (.csv) 和标签文件 (Mes_*.csv)。
- **src/**: 源代码文件夹。
  - `main_rf.m`: 主程序入口。
  - `preprocess.m`: 数据预处理工具包。
  - `rf_model_utils.m`: 随机森林模型工具包。

## 快速开始

1. 打开 MATLAB。
2. 将当前工作目录切换到 `src` 文件夹。
3. 运行 `main_rf.m`。

## 算法说明

本项目使用 MATLAB 自带的 `TreeBagger` 实现随机森林分类。
预处理流程包括：
1. 移动平均平滑 (Moving Average)
2. 最大值归一化 (Max Normalization)
3. 一阶导数 (First Derivative)
