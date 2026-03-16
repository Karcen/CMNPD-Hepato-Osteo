# 干实验部分 (Dry Experiment Section)

## 项目概述 (Project Overview)

本目录包含毕业论文中干实验部分的所有代码、数据和结果。主要包含两个核心分析模块：SHAP可解释性分析和分子性质预测的消融实验。

This directory contains all the code, data, and results for the dry experiment section of the graduation thesis. It mainly includes two core analysis modules: SHAP explainability analysis and ablation experiments for molecular property prediction.

## 目录结构 (Directory Structure)

### 1. SHAP_explainability_analysis/

该目录包含基于SHAP（SHapley Additive exPlanations）的机器学习模型可解释性分析。

This directory contains explainability analysis of machine learning models based on SHAP (SHapley Additive exPlanations).

- **output_shap_mlp/**: 分析结果输出目录
  - **data/**: 数据文件
    - **shap_values/**: SHAP值计算结果
    - **tables/**: 特征重要性表格和分析报告
  - **figures/**: 可视化结果
    - **figures_all/**: 所有图表
    - **part1_global/**: 全局特征分析
    - **part2_interaction/**: 特征交互分析
    - **part3_local/**: 局部解释分析
    - **part4_errors/**: 错误分析
    - **part5_maccs/**: MACCS指纹分析
    - **part6_physico/**: 物理化学性质分析
    - **part8_comparative/**: 比较分析
    - **part9_publication/**: 发表用图表
- **CMNPD_1.0_calc_prop.csv**: 计算的分子性质数据
- **shap_interpretability_analysis.py**: SHAP可解释性分析脚本

### 2. ablation_experiments_for_mol_prediction/

该目录包含分子性质预测模型的消融实验，用于评估不同特征组合和模型结构的性能。

This directory contains ablation experiments for molecular property prediction models, used to evaluate the performance of different feature combinations and model structures.

- **data/**: 数据和模型文件
  - **models/**: 训练的模型文件
- **CMNPD_1.0_calc_prop.csv**: 计算的分子性质数据
- **Experiment_Design.html**: 实验设计文档
- **ablation_experiments_for_mol_prediction.py**: 消融实验脚本

## 核心文件说明 (Core File Description)

### 数据文件 (Data Files)

- **CMNPD_1.0_calc_prop.csv**: 包含计算的分子物理化学性质的数据文件，是分析的基础数据。
  - **CMNPD_1.0_calc_prop.csv**: Data file containing calculated molecular physicochemical properties, which is the basic data for analysis.

### 分析脚本 (Analysis Scripts)

- **shap_interpretability_analysis.py**: 用于执行SHAP可解释性分析的Python脚本，生成特征重要性和可视化结果。
  - **shap_interpretability_analysis.py**: Python script for performing SHAP explainability analysis, generating feature importance and visualization results.

- **ablation_experiments_for_mol_prediction.py**: 用于执行分子性质预测消融实验的Python脚本，评估不同模型配置的性能。
  - **ablation_experiments_for_mol_prediction.py**: Python script for performing ablation experiments on molecular property prediction, evaluating the performance of different model configurations.

### 实验设计 (Experiment Design)

- **Experiment_Design.html**: 实验设计文档，描述了实验的目的、方法和预期结果。
  - **Experiment_Design.html**: Experiment design document describing the purpose, methods, and expected results of the experiments.

## 运行环境 (Running Environment)

本项目使用Python进行分析，主要依赖以下库：

The project uses Python for analysis, with the following main dependencies:

- Python 3.x
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- SHAP
- Matplotlib
- Seaborn

## 如何运行 (How to Run)

### SHAP可解释性分析 (SHAP Explainability Analysis)

1. 进入 `SHAP_explainability_analysis` 目录
2. 运行 `python shap_interpretability_analysis.py`
3. 结果将保存在 `output_shap_mlp` 目录中

1. Enter the `SHAP_explainability_analysis` directory
2. Run `python shap_interpretability_analysis.py`
3. Results will be saved in the `output_shap_mlp` directory

### 消融实验 (Ablation Experiments)

1. 进入 `ablation_experiments_for_mol_prediction` 目录
2. 运行 `python ablation_experiments_for_mol_prediction.py`
3. 结果将保存在 `data/models` 目录中

1. Enter the `ablation_experiments_for_mol_prediction` directory
2. Run `python ablation_experiments_for_mol_prediction.py`
3. Results will be saved in the `data/models` directory

## 结果说明 (Results Description)

### SHAP可解释性分析结果 (SHAP Explainability Analysis Results)

- **特征重要性**: 识别对模型预测最有影响的分子特征
- **特征交互**: 分析特征之间的相互作用
- **局部解释**: 对单个分子预测的详细解释
- **错误分析**: 分析模型预测错误的原因
- **MACCS指纹分析**: 分析MACCS分子指纹的重要性
- **物理化学性质分析**: 分析分子物理化学性质对预测的影响

- **Feature Importance**: Identifies molecular features that most influence model predictions
- **Feature Interactions**: Analyzes interactions between features
- **Local Explanations**: Detailed explanations for individual molecule predictions
- **Error Analysis**: Analyzes reasons for model prediction errors
- **MACCS Fingerprint Analysis**: Analyzes the importance of MACCS molecular fingerprints
- **Physicochemical Property Analysis**: Analyzes the impact of molecular physicochemical properties on predictions

### 消融实验结果 (Ablation Experiment Results)

- **不同特征组合的性能**: 评估MACCS指纹、物理化学性质等不同特征组合的性能
- **不同模型结构的性能**: 评估不同网络结构（如不同头数、不同 kernel 大小）的性能
- **模型训练历史**: 记录模型训练过程中的性能变化

- **Performance of Different Feature Combinations**: Evaluates the performance of different feature combinations such as MACCS fingerprints and physicochemical properties
- **Performance of Different Model Structures**: Evaluates the performance of different network structures (e.g., different number of heads, different kernel sizes)
- **Model Training History**: Records performance changes during model training

## 注意事项 (Notes)

- 运行分析前请确保安装了所有必要的依赖库
- 数据文件 `CMNPD_1.0_calc_prop.csv` 在多个目录中重复存在，是一个文件
- 部分分析可能需要较长时间运行，具体取决于计算机性能

- Please ensure all necessary dependencies are installed before running the analysis
- The data file `CMNPD_1.0_calc_prop.csv` is same in all folders
- Some analyses may take a long time to run, depending on computer performance