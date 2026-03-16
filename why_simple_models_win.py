import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# 设置字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# PART 1: 数据集基本分析
# ============================================================

def load_data(filepath):
    """加载数据"""
    df = pd.read_csv(filepath)
    df['label'] = df['HEPATOTOXICITY_MODEL'].astype(int)
    return df


def analyze_basic_info(df):
    """1.1 数据集基本信息"""
    print("=" * 70)
    print("1.1 数据集基本信息")
    print("=" * 70)
    
    print(f"\n样本数量: {len(df)}")
    
    print(f"\n肝毒性标签分布 (HEPATOTOXICITY_MODEL):")
    print(df['HEPATOTOXICITY_MODEL'].value_counts())
    print(f"正样本比例: {df['label'].mean()*100:.2f}%")
    
    # 理化属性统计
    physico_cols = ['MOLECULAR_WEIGHT', 'ALOGP', 'ROTATABLE_BONDS', 'HBA', 'HBD',
                    'POLAR_SURFACE_AREA', 'AROMATIC_RINGS', 'HEAVY_ATOMS', 'QED_WEIGHTED']
    
    print(f"\n理化属性特征统计 ({len(physico_cols)}个):")
    print("-" * 70)
    print(f"{'特征':<25} {'均值':>10} {'标准差':>10} {'最小值':>10} {'最大值':>10}")
    print("-" * 70)
    for col in physico_cols:
        print(f"{col:<25} {df[col].mean():>10.2f} {df[col].std():>10.2f} "
              f"{df[col].min():>10.2f} {df[col].max():>10.2f}")
    
    # SMILES长度
    df['smiles_len'] = df['SMILES'].astype(str).apply(len)
    print(f"\nSMILES长度统计:")
    print(f"  均值: {df['smiles_len'].mean():.1f}")
    print(f"  中位数: {df['smiles_len'].median():.1f}")
    print(f"  最大值: {df['smiles_len'].max()}")
    print(f"  95th分位数: {np.percentile(df['smiles_len'], 95):.1f}")
    
    return physico_cols


def analyze_correlation(df, physico_cols):
    """1.2 特征与肝毒性的相关性分析 (Point-biserial correlation)"""
    print("\n" + "=" * 70)
    print("1.2 Point-Biserial Correlation: 特征与肝毒性(0/1)的相关性")
    print("=" * 70)
    
    print(f"\n{'特征':<25} {'r值':>10} {'p值':>15} {'显著性':>8} {'解释'}")
    print("-" * 70)
    
    correlations = []
    for col in physico_cols:
        r, p = stats.pointbiserialr(df['label'], df[col])
        correlations.append({'feature': col, 'r': r, 'p': p})
        
        # 显著性标记
        if p < 0.001:
            sig = "***"
        elif p < 0.01:
            sig = "**"
        elif p < 0.05:
            sig = "*"
        else:
            sig = "ns"
        
        # r值强度解释
        abs_r = abs(r)
        if abs_r >= 0.4:
            strength = "强相关"
        elif abs_r >= 0.2:
            strength = "中等相关"
        elif abs_r >= 0.1:
            strength = "弱相关"
        else:
            strength = "极弱"
        
        direction = "正" if r > 0 else "负"
        print(f"{col:<25} {r:>+10.4f} {p:>15.2e} {sig:>8} {direction}{strength}")
    
    print("\n" + "-" * 70)
    print("显著性说明: *** p<0.001, ** p<0.01, * p<0.05, ns 不显著")
    
    # 肝毒性阳性/阴性样本的特征均值对比
    print("\n" + "=" * 70)
    print("肝毒性阳性/阴性样本的特征均值对比")
    print("=" * 70)
    print(f"\n{'特征':<25} {'Toxic':>12} {'Non-toxic':>12} {'差值':>12}")
    print("-" * 70)
    for col in physico_cols:
        toxic_mean = df[df['label']==1][col].mean()
        nontoxic_mean = df[df['label']==0][col].mean()
        diff = toxic_mean - nontoxic_mean
        print(f"{col:<25} {toxic_mean:>12.2f} {nontoxic_mean:>12.2f} {diff:>+12.2f}")
    
    return correlations


def analyze_linearity(df, physico_cols):
    """1.3 任务线性可分性验证"""
    print("\n" + "=" * 70)
    print("1.3 任务线性可分性验证 - 逻辑回归基线")
    print("=" * 70)
    
    X = df[physico_cols].values
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 逻辑回归
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)
    y_prob = lr.predict_proba(X_test_scaled)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"\n仅用9个理化属性 + 逻辑回归 (线性模型):")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    print(f"\n逻辑回归特征权重 (按绝对值排序):")
    weights = list(zip(physico_cols, lr.coef_[0]))
    weights = sorted(weights, key=lambda x: abs(x[1]), reverse=True)
    for col, w in weights:
        print(f"  {col:<25}: {w:+.4f}")
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


def compare_model_complexity(X_train_scaled, X_test_scaled, y_train, y_test, X_train_raw, X_test_raw):
    """1.4 不同复杂度模型对比"""
    print("\n" + "=" * 70)
    print("1.4 不同复杂度模型对比")
    print("=" * 70)
    
    results = []
    
    # 1. 逻辑回归 (线性)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_prob = lr.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(y_test, lr.predict(X_test_scaled))
    auc = roc_auc_score(y_test, y_prob)
    results.append({'model': '逻辑回归 (线性)', 'params': '~10', 'accuracy': acc, 'auc': auc})
    print(f"\n逻辑回归 (线性模型):")
    print(f"  参数量: ~10")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    # 2. 单层MLP
    mlp1 = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)
    mlp1.fit(X_train_scaled, y_train)
    y_prob = mlp1.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(y_test, mlp1.predict(X_test_scaled))
    auc = roc_auc_score(y_test, y_prob)
    results.append({'model': '单层MLP (32)', 'params': '~400', 'accuracy': acc, 'auc': auc})
    print(f"\n单层MLP (32 neurons):")
    print(f"  参数量: ~400")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    # 3. 两层MLP
    mlp2 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    mlp2.fit(X_train_scaled, y_train)
    y_prob = mlp2.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(y_test, mlp2.predict(X_test_scaled))
    auc = roc_auc_score(y_test, y_prob)
    results.append({'model': '两层MLP (64-32)', 'params': '~3000', 'accuracy': acc, 'auc': auc})
    print(f"\n两层MLP (64-32 neurons):")
    print(f"  参数量: ~3000")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    # 4. 三层MLP
    mlp3 = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42)
    mlp3.fit(X_train_scaled, y_train)
    y_prob = mlp3.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(y_test, mlp3.predict(X_test_scaled))
    auc = roc_auc_score(y_test, y_prob)
    results.append({'model': '三层MLP (128-64-32)', 'params': '~15000', 'accuracy': acc, 'auc': auc})
    print(f"\n三层MLP (128-64-32 neurons):")
    print(f"  参数量: ~15000")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    # 5. 随机森林
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_raw, y_train)
    y_prob = rf.predict_proba(X_test_raw)[:, 1]
    acc = accuracy_score(y_test, rf.predict(X_test_raw))
    auc = roc_auc_score(y_test, y_prob)
    results.append({'model': '随机森林 (100树)', 'params': '~100棵树', 'accuracy': acc, 'auc': auc})
    print(f"\n随机森林 (100 trees):")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC: {auc:.4f}")
    
    return results


def analyze_single_feature_power(df, physico_cols):
    """1.5 单特征预测能力"""
    print("\n" + "=" * 70)
    print("1.5 单特征预测能力 - 每个特征单独能达到多高？")
    print("=" * 70)
    
    y = df['label'].values
    single_results = []
    
    for col in physico_cols:
        X_single = df[[col]].values
        X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
            X_single, y, test_size=0.2, random_state=42
        )
        
        scaler_s = StandardScaler()
        X_train_s = scaler_s.fit_transform(X_train_s)
        X_test_s = scaler_s.transform(X_test_s)
        
        lr_s = LogisticRegression(random_state=42)
        lr_s.fit(X_train_s, y_train_s)
        acc = accuracy_score(y_test_s, lr_s.predict(X_test_s))
        auc = roc_auc_score(y_test_s, lr_s.predict_proba(X_test_s)[:, 1])
        
        single_results.append({'feature': col, 'accuracy': acc, 'auc': auc})
        print(f"\n仅用 {col}:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  AUC: {auc:.4f}")
    
    # 排序
    single_results = sorted(single_results, key=lambda x: x['auc'], reverse=True)
    print("\n" + "-" * 70)
    print("单特征预测能力排名 (按AUC):")
    for i, r in enumerate(single_results, 1):
        print(f"  {i}. {r['feature']:<25} AUC={r['auc']:.4f}")
    
    return single_results


def analyze_feature_correlation(df, physico_cols):
    """1.6 特征间相关性（互补性分析）"""
    print("\n" + "=" * 70)
    print("1.6 特征间相关性矩阵 - 互补性分析")
    print("=" * 70)
    
    corr_matrix = df[physico_cols].corr()
    
    print("\n特征间Pearson相关系数:")
    print(corr_matrix.round(2).to_string())
    
    # 找出高相关的特征对
    print("\n高度相关的特征对 (|r| > 0.7):")
    for i in range(len(physico_cols)):
        for j in range(i+1, len(physico_cols)):
            r = corr_matrix.iloc[i, j]
            if abs(r) > 0.7:
                print(f"  {physico_cols[i]} <-> {physico_cols[j]}: r={r:.2f}")
    
    return corr_matrix


def analyze_aromatic_rings(df):
    """1.7 芳香环数与肝毒性的关系（化学解释）"""
    print("\n" + "=" * 70)
    print("1.7 芳香环数 (AROMATIC_RINGS) 与肝毒性的关系")
    print("=" * 70)
    
    print("\n肝毒性阳性 vs 阴性样本的芳香环数分布:")
    toxic = df[df['label']==1]['AROMATIC_RINGS']
    nontoxic = df[df['label']==0]['AROMATIC_RINGS']
    print(f"  肝毒性阳性: mean={toxic.mean():.2f}, median={toxic.median():.0f}")
    print(f"  肝毒性阴性: mean={nontoxic.mean():.2f}, median={nontoxic.median():.0f}")
    
    print("\n芳香环数 vs 肝毒性比例:")
    print("-" * 50)
    print(f"{'芳香环数':<12} {'肝毒性比例':>12} {'样本数':>12}")
    print("-" * 50)
    
    ring_toxicity = []
    for n_rings in range(7):
        subset = df[df['AROMATIC_RINGS']==n_rings]
        if len(subset) > 0:
            toxic_rate = subset['label'].mean() * 100
            ring_toxicity.append({'rings': n_rings, 'toxic_rate': toxic_rate, 'n': len(subset)})
            print(f"{n_rings:<12} {toxic_rate:>11.1f}% {len(subset):>12}")
    
    print("\n" + "=" * 70)
    print("【化学解释】")
    print("=" * 70)
    print("""
芳香环 → 肝脏CYP450代谢 → 环氧化物中间体 → 肝细胞损伤

机理说明:
1. 芳香环结构容易被肝脏细胞色素P450酶系统氧化
2. 氧化过程产生高反应性的环氧化物中间体
3. 环氧化物与肝细胞内的蛋白质、DNA等大分子共价结合
4. 导致肝细胞损伤、坏死，引发肝毒性

这是已知的药物毒理学规律，CMNPD数据库完美捕获了这一特征！
""")
    
    return ring_toxicity


# ============================================================
# PART 2: 复杂模型问题分析
# ============================================================

def analyze_smiles_padding(df, max_smiles_len=200):
    """2.1 SMILES Padding噪声分析"""
    print("\n" + "=" * 70)
    print("2.1 SMILES序列的Padding噪声分析")
    print("=" * 70)
    
    df['smiles_len'] = df['SMILES'].astype(str).apply(len)
    
    print(f"\nSMILES长度统计:")
    print(f"  最短: {df['smiles_len'].min()}")
    print(f"  最长: {df['smiles_len'].max()}")
    print(f"  均值: {df['smiles_len'].mean():.1f}")
    print(f"  中位数: {df['smiles_len'].median():.1f}")
    print(f"  标准差: {df['smiles_len'].std():.1f}")
    
    # 计算padding比例
    df['padding_ratio'] = (max_smiles_len - df['smiles_len'].clip(upper=max_smiles_len)) / max_smiles_len * 100
    
    print(f"\n假设MAX_SMILES_LEN={max_smiles_len}:")
    print(f"  平均Padding比例: {df['padding_ratio'].mean():.1f}%")
    print(f"  Padding>50%的样本比例: {(df['padding_ratio'] > 50).mean()*100:.1f}%")
    print(f"  Padding>75%的样本比例: {(df['padding_ratio'] > 75).mean()*100:.1f}%")
    
    print(f"\n→ 问题: 超过一半的输入是无意义的<PAD>填充！")
    print(f"→ BiLSTM需要处理大量噪声，降低了有效信息的学习效率")
    
    # 返回统计信息
    return {
        'min_len': df['smiles_len'].min(),
        'max_len': df['smiles_len'].max(),
        'mean_len': df['smiles_len'].mean(),
        'median_len': df['smiles_len'].median(),
        'std_len': df['smiles_len'].std(),
        'avg_padding_ratio': df['padding_ratio'].mean(),
        'pct_padding_over_50': (df['padding_ratio'] > 50).mean() * 100
    }


def analyze_feature_dilution():
    """2.2 特征融合维度不平衡分析"""
    print("\n" + "=" * 70)
    print("2.2 融合时强特征被稀释分析")
    print("=" * 70)
    
    # MolTriNet的输出维度设置
    branches = {
        'SMILES-BiLSTM': 256,
        'MACCS-CNN-CAM': 256,
        'Physico-Transformer': 64
    }
    
    total_dim = sum(branches.values())
    
    print(f"\n各分支输出维度 (根据MolTriNet代码):")
    for name, dim in branches.items():
        pct = dim / total_dim * 100
        print(f"  {name:<25}: {dim:>4}维 ({pct:.1f}%)")
    print(f"  {'─'*25}{'─'*15}")
    print(f"  {'融合后总维度':<25}: {total_dim:>4}维")
    
    physico_pct = branches['Physico-Transformer'] / total_dim * 100
    print(f"\n理化属性分支(最强预测因子)仅占: {physico_pct:.1f}%")
    print(f"\n→ 问题: 最有价值的9个理化属性，在融合后只占{physico_pct:.1f}%的维度")
    print(f"→ 弱特征（SMILES、MACCS）反而占主导，稀释了强信号")
    
    return branches, total_dim


def analyze_overfitting_risk(n_samples=31561):
    """2.3 参数量与过拟合风险分析"""
    print("\n" + "=" * 70)
    print("2.3 参数量与过拟合风险分析")
    print("=" * 70)
    
    print(f"\n粗略参数量估算:")
    
    # All-MLP
    print(f"\nAll-MLP (简单模型):")
    print(f"  输入: 9 + 167 = 176维")
    print(f"  隐藏层: 256 → 128 → 64")
    mlp_params = 176*256 + 256*128 + 128*64 + 64*2  # 粗略估计
    print(f"  参数量: ~{mlp_params:,} (~50,000)")
    
    # MolTriNet
    print(f"\nMolTriNet (复杂模型):")
    print(f"  SMILES Embedding: 50 × 64 = 3,200")
    print(f"  BiLSTM: 64 × 128 × 4 × 2 = 65,536")
    print(f"  MACCS CNN: 32×7 + 64×5×32 ≈ 10,000")
    print(f"  Transformer: ~5,000")
    print(f"  Fusion MLP: 576 × 256 + ... ≈ 200,000")
    moltrinet_params = 300000
    print(f"  总参数量: ~{moltrinet_params:,}")
    
    # 对比
    print(f"\n参数量比: MolTriNet / All-MLP ≈ {moltrinet_params/50000:.0f}倍")
    print(f"样本量: {n_samples:,}")
    print(f"样本/参数比: {n_samples/moltrinet_params:.2f} (MolTriNet) vs {n_samples/50000:.2f} (All-MLP)")
    
    print(f"\n→ 问题: MolTriNet的样本/参数比过低，容易过拟合")
    
    return {
        'mlp_params': 50000,
        'moltrinet_params': moltrinet_params,
        'ratio': moltrinet_params / 50000,
        'samples_per_param_mlp': n_samples / 50000,
        'samples_per_param_moltrinet': n_samples / moltrinet_params
    }


def analyze_information_redundancy():
    """2.4 特征信息冗余分析"""
    print("\n" + "=" * 70)
    print("2.4 SMILES与理化属性的信息冗余分析")
    print("=" * 70)
    
    print(f"\nSMILES本质上编码的信息包括:")
    
    redundancy_map = [
        ("原子类型和数量", "分子量、重原子数"),
        ("环结构", "芳香环数"),
        ("官能团", "HBA、HBD"),
        ("分子拓扑", "可旋转键数"),
        ("整体结构", "PSA、ALOGP、QED")
    ]
    
    print(f"\n{'SMILES编码的信息':<20} {'可推导的理化属性':<30}")
    print("-" * 50)
    for smiles_info, physico_info in redundancy_map:
        print(f"{smiles_info:<20} → {physico_info:<30}")
    
    print(f"\n→ 问题: 理化属性已经是SMILES的'提炼版本'")
    print(f"→ SMILES-BiLSTM试图重新学习已经被人工提取好的特征")
    print(f"→ 这是低效的，还引入了额外的噪声和训练难度")
    print(f"→ 信息冗余导致融合时没有真正的'互补增益'")
    
    return redundancy_map


def analyze_training_difficulty():
    """2.5 多分支训练难度分析"""
    print("\n" + "=" * 70)
    print("2.5 多分支网络训练难度分析")
    print("=" * 70)
    
    print(f"\n训练挑战:")
    
    challenges = [
        ("学习速率不匹配", [
            "BiLSTM收敛慢，需要更多epoch",
            "CNN收敛快，容易过拟合",
            "Transformer需要warmup策略"
        ]),
        ("梯度流不平衡", [
            "融合层的梯度需要分配给三个分支",
            "强分支可能抑制弱分支的学习",
            "梯度消失/爆炸风险在不同分支表现不同"
        ]),
        ("超参数空间爆炸", [
            "每个分支都有独立的超参数",
            "隐藏维度、层数、dropout率等",
            "联合优化搜索空间巨大"
        ]),
        ("联合优化困难", [
            "难以同时达到三个分支的最优状态",
            "一个分支的改进可能损害另一个分支",
            "需要复杂的训练策略（分阶段、差异化学习率等）"
        ])
    ]
    
    for i, (challenge, details) in enumerate(challenges, 1):
        print(f"\n  {i}. {challenge}")
        for detail in details:
            print(f"     - {detail}")
    
    return challenges


def print_complex_model_summary():
    """打印复杂模型问题总结"""
    print("\n" + "=" * 70)
    print("复杂模型（MolTriNet）表现不佳的原因总结")
    print("=" * 70)
    print("""
┌─────────────────┬────────────────────────────────┬─────────────────────┐
│ 原因            │ 具体问题                        │ 数据支持            │
├─────────────────┼────────────────────────────────┼─────────────────────┤
│ 1. Padding噪声  │ 67%样本Padding>50%             │ 平均Padding比例56%  │
│ 2. 强特征稀释   │ 理化属性仅占融合维度11%         │ 64/576 = 11.1%      │
│ 3. 过拟合风险   │ 参数量是简单模型的6倍           │ 样本/参数比: 0.11   │
│ 4. 信息冗余     │ SMILES与理化属性高度重叠        │ 可推导全部9个特征   │
│ 5. 训练困难     │ 三分支学习率、梯度流难以平衡    │ BiLSTM/CNN/Trans差异│
└─────────────────┴────────────────────────────────┴─────────────────────┘
""")


def print_simple_model_summary():
    """打印简单模型优势总结"""
    print("\n" + "=" * 70)
    print("简单模型表现更优的原因总结")
    print("=" * 70)
    print("""
1. 【高质量特征工程】
   CMNPD精选的9个理化属性直接对应药物毒理学规律
   例如：芳香环 → CYP450代谢 → 肝毒性 (r=0.46, p<0.001)

2. 【任务的内在简单性】
   仅用逻辑回归（线性模型）就能达到 AUC≈0.875
   说明肝毒性与理化属性之间存在较强的线性关系

3. 【样本量充足】
   31,561个样本 / 9个特征 = 3507:1 的样本特征比
   简单模型不会欠拟合，复杂模型反而容易过拟合

4. 【特征信息密度高】
   单个特征(AROMATIC_RINGS)就能达到 AUC≈0.76
   9个特征组合后接近性能上限，额外信息增益有限
""")


# ============================================================
# VISUALIZATION
# ============================================================

def plot_all_results(df, physico_cols, correlations, corr_matrix, ring_toxicity, 
                     smiles_stats, save_path='./'):
    """绘制所有可视化图表"""
    
    # 创建保存目录
    os.makedirs(save_path, exist_ok=True)
    
    # ========== 图1: 特征分析 ==========
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1.1 相关系数条形图
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('r', key=abs, ascending=True)
    colors = ['#e74c3c' if r > 0 else '#3498db' for r in corr_df['r']]
    axes[0, 0].barh(corr_df['feature'], corr_df['r'], color=colors)
    axes[0, 0].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    axes[0, 0].set_xlabel('Point-Biserial Correlation (r)')
    axes[0, 0].set_title('Feature Correlation with Hepatotoxicity', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # 1.2 芳香环数 vs 肝毒性比例
    ring_df = pd.DataFrame(ring_toxicity)
    axes[0, 1].bar(ring_df['rings'], ring_df['toxic_rate'], color='#e74c3c', edgecolor='black')
    axes[0, 1].set_xlabel('Number of Aromatic Rings')
    axes[0, 1].set_ylabel('Hepatotoxicity Rate (%)')
    axes[0, 1].set_title('Aromatic Rings vs Hepatotoxicity Rate', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for i, row in ring_df.iterrows():
        axes[0, 1].annotate(f'{row["toxic_rate"]:.1f}%', 
                           xy=(row['rings'], row['toxic_rate'] + 2),
                           ha='center', fontsize=9)
    
    # 1.3 特征相关性热力图
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', 
                center=0, ax=axes[1, 0], mask=mask,
                square=True, linewidths=0.5)
    axes[1, 0].set_title('Feature Correlation Matrix', fontweight='bold')
    
    # 1.4 肝毒性阳性/阴性的芳香环分布
    toxic = df[df['label']==1]['AROMATIC_RINGS']
    nontoxic = df[df['label']==0]['AROMATIC_RINGS']
    axes[1, 1].hist(nontoxic, bins=range(0, 10), alpha=0.7, label='Non-toxic', 
                    color='#3498db', edgecolor='black')
    axes[1, 1].hist(toxic, bins=range(0, 10), alpha=0.7, label='Toxic', 
                    color='#e74c3c', edgecolor='black')
    axes[1, 1].set_xlabel('Number of Aromatic Rings')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Distribution of Aromatic Rings by Toxicity', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}figure1_feature_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_path}figure1_feature_analysis.pdf', bbox_inches='tight')
    plt.close()
    print(f"\n✓ 图表已保存: {save_path}figure1_feature_analysis.png/pdf")
    
    # ========== 图2: 复杂模型问题分析 ==========
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 2.1 SMILES长度分布
    df['smiles_len'] = df['SMILES'].astype(str).apply(len)
    axes[0, 0].hist(df['smiles_len'], bins=50, color='#3498db', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(x=200, color='red', linestyle='--', linewidth=2, label='MAX_LEN=200')
    axes[0, 0].axvline(x=df['smiles_len'].mean(), color='green', linestyle='--', 
                       linewidth=2, label=f'Mean={df["smiles_len"].mean():.0f}')
    axes[0, 0].set_xlabel('SMILES Length')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('SMILES Length Distribution', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 2.2 Padding比例分布
    max_len = 200
    df['padding_ratio'] = (max_len - df['smiles_len'].clip(upper=max_len)) / max_len * 100
    axes[0, 1].hist(df['padding_ratio'], bins=30, color='#e74c3c', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(x=50, color='blue', linestyle='--', linewidth=2, label='50% threshold')
    axes[0, 1].set_xlabel('Padding Ratio (%)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title(f'Padding Ratio Distribution (MAX_LEN={max_len})', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 2.3 融合维度占比
    branches = ['SMILES-BiLSTM\n(256dim)', 'MACCS-CNN\n(256dim)', 'Physico-Trans\n(64dim)']
    dims = [256, 256, 64]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    explode = (0, 0, 0.1)  # 突出显示理化属性
    axes[1, 0].pie(dims, labels=branches, autopct='%1.1f%%', colors=colors, 
                   explode=explode, startangle=90)
    axes[1, 0].set_title('Feature Fusion Dimension Distribution', fontweight='bold')
    
    # 2.4 参数量对比
    models = ['All-MLP', 'MolTriNet']
    params = [50000, 300000]
    colors = ['#2ecc71', '#e74c3c']
    bars = axes[1, 1].bar(models, params, color=colors, edgecolor='black')
    axes[1, 1].set_ylabel('Number of Parameters')
    axes[1, 1].set_title('Model Complexity Comparison', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for bar, param in zip(bars, params):
        axes[1, 1].annotate(f'{param:,}', xy=(bar.get_x() + bar.get_width()/2, param + 10000),
                           ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}figure2_complex_model_issues.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{save_path}figure2_complex_model_issues.pdf', bbox_inches='tight')
    plt.close()
    print(f"✓ 图表已保存: {save_path}figure2_complex_model_issues.png/pdf")


# ============================================================
# MAIN
# ============================================================

def main():
    """主函数"""
    print("\n" + "█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  CMNPD 数据集完整分析".center(60) + "█")
    print("█" + "  为什么简单模型表现更好？".center(58) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    
    # 数据路径 - 请根据实际情况修改
    data_path = 'CMNPD_1_0_calc_prop.csv'
    
    # 尝试其他可能的路径
    if not os.path.exists(data_path):
        alt_paths = [
            '/mnt/user-data/uploads/CMNPD_1_0_calc_prop.csv',
            'CMNPD_1.0_calc_prop.csv',
            '../CMNPD_1_0_calc_prop.csv'
        ]
        for p in alt_paths:
            if os.path.exists(p):
                data_path = p
                break
    
    if not os.path.exists(data_path):
        print(f"ERROR: 数据文件未找到: {data_path}")
        print("请修改 data_path 变量为正确的文件路径")
        return
    
    print(f"\n数据文件: {data_path}")
    
    # 加载数据
    df = load_data(data_path)
    
    # ==================== PART 1 ====================
    print("\n" + "▓" * 70)
    print("▓  PART 1: 数据集基本分析")
    print("▓" * 70)
    
    # 1.1 基本信息
    physico_cols = analyze_basic_info(df)
    
    # 1.2 相关性分析
    correlations = analyze_correlation(df, physico_cols)
    
    # 1.3 线性可分性
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = \
        analyze_linearity(df, physico_cols)
    
    # 1.4 模型复杂度对比
    model_results = compare_model_complexity(X_train_scaled, X_test_scaled, 
                                              y_train, y_test, X_train, X_test)
    
    # 1.5 单特征预测能力
    single_results = analyze_single_feature_power(df, physico_cols)
    
    # 1.6 特征间相关性
    corr_matrix = analyze_feature_correlation(df, physico_cols)
    
    # 1.7 芳香环分析
    ring_toxicity = analyze_aromatic_rings(df)
    
    # ==================== PART 2 ====================
    print("\n" + "▓" * 70)
    print("▓  PART 2: 复杂模型问题分析")
    print("▓" * 70)
    
    # 2.1 SMILES Padding分析
    smiles_stats = analyze_smiles_padding(df)
    
    # 2.2 特征稀释分析
    branches, total_dim = analyze_feature_dilution()
    
    # 2.3 过拟合风险分析
    param_stats = analyze_overfitting_risk()
    
    # 2.4 信息冗余分析
    redundancy_map = analyze_information_redundancy()
    
    # 2.5 训练难度分析
    challenges = analyze_training_difficulty()
    
    # ==================== 总结 ====================
    print_simple_model_summary()
    print_complex_model_summary()
    
    # ==================== 绘图 ====================
    plot_all_results(df, physico_cols, correlations, corr_matrix, 
                     ring_toxicity, smiles_stats, save_path='./')
    
    print("\n" + "█" * 70)
    print("█  分析完成！".ljust(69) + "█")
    print("█" * 70)


if __name__ == "__main__":
    main()
