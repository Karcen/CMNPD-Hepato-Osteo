import pandas as pd
import numpy as np
import os
import sys
import time
import warnings
import re
from datetime import datetime
from collections import defaultdict, Counter
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef,
    roc_curve, precision_recall_curve, average_precision_score
)

from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit import DataStructs

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
class Config:
    # Random seed
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Data
    TEST_SIZE = 0.2
    VAL_SIZE = 0.2

    # SMILES
    MAX_SMILES_LEN = 200  # 覆盖95%样本

    # Model Architecture
    # Branch 1: SMILES-BiLSTM
    SMILES_EMBED_DIM = 64
    SMILES_HIDDEN_DIM = 128
    SMILES_OUTPUT_DIM = 256

    # Branch 2: MACCS-CNN-CAM
    MACCS_DIM = 167
    MACCS_OUTPUT_DIM = 256
    CNN_FILTERS_1 = 32
    CNN_FILTERS_2 = 64
    CNN_KERNEL_1 = 7
    CNN_KERNEL_2 = 5
    CAM_REDUCTION = 4

    # Branch 3: Physico-Transformer
    PHYSICO_DIM = 9
    PHYSICO_OUTPUT_DIM = 64
    TRANSFORMER_HEADS = 1  # TriNet发现单头更好
    TRANSFORMER_DIM = 32

    # Fusion
    FUSION_HIDDEN = 256

    # Training
    BATCH_SIZE = 64
    MAX_EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    PATIENCE = 15
    DROPOUT = 0.4
    LABEL_SMOOTHING = 0.1
    GRADIENT_CLIP = 1.0

    # TVI Settings (核心)
    TVI_ENABLED = True
    TVI_START_EPOCH = 10
    TVI_ITERATIONS = 2
    TVI_LOOKBACK = 10
    TVI_ERROR_THRESHOLD = 5
    TVI_EXCHANGE_RATIO = 0.5


# Set random seeds
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(Config.SEED)


def create_directories():
    dirs = [
        'cmnpd_dataset_analysis_and_model_comparison/figures/training',
        'cmnpd_dataset_analysis_and_model_comparison/figures/comparison',
        'cmnpd_dataset_analysis_and_model_comparison/data/models',
        'cmnpd_dataset_analysis_and_model_comparison/data/results',
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✓ Directories created")


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{int(seconds//60)}m {int(seconds%60)}s"
    else:
        return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"


# ============================================================
# SMILES TOKENIZER
# ============================================================
class SMILESTokenizer:
    """
    SMILES字符级分词器
    将SMILES字符串转换为token序列
    """

    # 常见的SMILES字符
    SMILES_CHARS = [
        'C', 'N', 'O', 'S', 'P', 'F', 'I', 'H',
        'c', 'n', 'o', 's', 'p',  # 芳香原子
        'B', 'K', 'V', 'Y', 'W',  # 其他原子
        '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
        '(', ')', '[', ']', '=', '#', '@', '+', '-', '/',
        '\\', '.', '%', '*',
        'Cl', 'Br', 'Si', 'Se', 'Na', 'Li', 'Ca', 'Mg', 'Fe', 'Zn', 'Cu',
    ]

    def __init__(self, max_len=200):
        self.max_len = max_len
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1}

        # 构建词表
        idx = 2
        for char in self.SMILES_CHARS:
            if char not in self.char_to_idx:
                self.char_to_idx[char] = idx
                idx += 1

        self.idx_to_char = {v: k for k, v in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)

    def tokenize(self, smiles):
        """将SMILES转换为字符列表"""
        tokens = []
        i = 0
        while i < len(smiles):
            # 检查两字符的元素 (Cl, Br, Si等)
            if i + 1 < len(smiles):
                two_char = smiles[i:i+2]
                if two_char in self.char_to_idx:
                    tokens.append(two_char)
                    i += 2
                    continue
            # 单字符
            tokens.append(smiles[i])
            i += 1
        return tokens

    def encode(self, smiles):
        """将SMILES编码为索引序列"""
        tokens = self.tokenize(smiles)

        # 截断或填充到max_len
        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]

        indices = []
        for token in tokens:
            if token in self.char_to_idx:
                indices.append(self.char_to_idx[token])
            else:
                indices.append(self.char_to_idx['<UNK>'])

        # Padding
        while len(indices) < self.max_len:
            indices.append(self.char_to_idx['<PAD>'])

        return indices

    def batch_encode(self, smiles_list):
        """批量编码"""
        return [self.encode(s) for s in smiles_list]


# ============================================================
# FEATURE EXTRACTOR
# ============================================================
class FeatureExtractor:
    """
    特征提取器
    提取三种互补特征: SMILES序列, MACCS指纹, 理化属性
    """

    def __init__(self, max_smiles_len=200):
        self.tokenizer = SMILESTokenizer(max_len=max_smiles_len)
        self.scaler = None
        self.physico_features = [
            'MOLECULAR_WEIGHT', 'ALOGP', 'ROTATABLE_BONDS', 'HBA', 'HBD',
            'POLAR_SURFACE_AREA', 'AROMATIC_RINGS', 'HEAVY_ATOMS', 'QED_WEIGHTED'
        ]

    def extract_all_features(self, df):
        """提取所有特征"""
        print("\n" + "="*60)
        print("FEATURE EXTRACTION (三种互补特征)")
        print("="*60)

        features = {}

        # 1. SMILES字符序列
        print("\n[1/3] SMILES序列编码...")
        smiles_encoded = self.tokenizer.batch_encode(df['SMILES'].astype(str).tolist())
        features['smiles'] = np.array(smiles_encoded)
        print(f"   ✓ Shape: {features['smiles'].shape}")
        print(f"   ✓ Vocab size: {self.tokenizer.vocab_size}")

        # 2. MACCS指纹
        print("\n[2/3] MACCS指纹提取...")
        features['maccs'] = self._extract_maccs(df['SMILES'])
        print(f"   ✓ Shape: {features['maccs'].shape}")

        # 3. 理化属性
        print("\n[3/3] 理化属性提取...")
        features['physico'] = self._extract_physicochemical(df)
        print(f"   ✓ Shape: {features['physico'].shape}")

        print(f"\n✓ Feature extraction complete")
        return features

    def _extract_maccs(self, smiles_series):
        """提取MACCS指纹"""
        maccs_fps = []
        for smiles in smiles_series:
            try:
                mol = Chem.MolFromSmiles(str(smiles))
                if mol is not None:
                    fp = MACCSkeys.GenMACCSKeys(mol)
                    arr = np.zeros((167,), dtype=np.float32)
                    DataStructs.ConvertToNumpyArray(fp, arr)
                    maccs_fps.append(arr)
                else:
                    maccs_fps.append(np.zeros(167, dtype=np.float32))
            except:
                maccs_fps.append(np.zeros(167, dtype=np.float32))
        return np.array(maccs_fps)

    def _extract_physicochemical(self, df):
        """提取理化属性"""
        X = df[self.physico_features].values.astype(float)

        # 处理缺失值
        for i in range(X.shape[1]):
            col = X[:, i]
            median = np.nanmedian(col)
            X[np.isnan(X[:, i]), i] = median

        # 标准化
        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X)

        return X_scaled.astype(np.float32)


# ============================================================
# DATASETS
# ============================================================
class MolTriNetDataset(Dataset):
    """MolTriNet数据集"""

    def __init__(self, smiles_seq, maccs, physico, labels):
        self.smiles_seq = torch.tensor(smiles_seq, dtype=torch.long)
        self.maccs = torch.tensor(maccs, dtype=torch.float32)
        self.physico = torch.tensor(physico, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.smiles_seq[idx],
            self.maccs[idx],
            self.physico[idx],
            self.labels[idx]
        )


class BaselineDataset(Dataset):
    """基线模型数据集"""

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ============================================================
# NETWORK MODULES
# ============================================================

class SMILESBiLSTM(nn.Module):
    """
    分支1: SMILES-BiLSTM (类似TriNet的PSSM-BiLSTM)

    设计要点:
    - 字符级Embedding
    - 双向LSTM捕获前后依赖
    - 取最后时刻的hidden state拼接
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128,
                 output_dim=256, dropout=0.4):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

        # hidden_dim * 2 因为是双向
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.output_dim = output_dim

    def forward(self, x):
        # x: [batch, seq_len]

        # Embedding
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        embedded = self.dropout(embedded)

        # Bi-LSTM
        lstm_out, (h_n, c_n) = self.lstm(embedded)
        # h_n: [num_layers*2, batch, hidden_dim]

        # 取最后一层的前向和后向hidden state
        # 前向最后时刻: h_n[-2]
        # 后向最后时刻: h_n[-1]
        forward_hidden = h_n[-2]  # [batch, hidden_dim]
        backward_hidden = h_n[-1]  # [batch, hidden_dim]

        # 拼接
        hidden = torch.cat([forward_hidden, backward_hidden], dim=1)  # [batch, hidden_dim*2]

        # BatchNorm + Dense
        hidden = self.bn(hidden)
        hidden = self.dropout(hidden)
        output = self.fc(hidden)  # [batch, output_dim]

        return output


class ChannelAttentionModule(nn.Module):
    """
    通道注意力模块 (CAM) - 完全遵循TriNet设计

    使用AvgPool + MaxPool双池化，然后通过共享MLP
    """

    def __init__(self, channels, reduction=4):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # 共享MLP
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels)
        )

    def forward(self, x):
        # x: [batch, channels, length]

        # 池化
        avg_out = self.avg_pool(x).squeeze(-1)  # [batch, channels]
        max_out = self.max_pool(x).squeeze(-1)  # [batch, channels]

        # 通过共享MLP
        avg_out = self.mlp(avg_out)
        max_out = self.mlp(max_out)

        # 相加 + Sigmoid
        attention = torch.sigmoid(avg_out + max_out)  # [batch, channels]

        # 加权
        x = x * attention.unsqueeze(-1)  # [batch, channels, length]

        return x


class MACCSCNNwithCAM(nn.Module):
    """
    分支2: MACCS-CNN-CAM (类似TriNet的DCGR-CNN-CAM)

    设计要点:
    - 1D卷积，kernel=7 (接近TriNet的1×8)
    - Channel Attention Module (CAM)
    - 双池化策略
    """

    def __init__(self, input_dim=167, output_dim=256,
                 filters_1=32, filters_2=64,
                 kernel_1=7, kernel_2=5,
                 cam_reduction=4, dropout=0.4):
        super().__init__()

        # Conv Layer 1
        self.conv1 = nn.Conv1d(1, filters_1, kernel_size=kernel_1, padding=kernel_1//2)
        self.bn1 = nn.BatchNorm1d(filters_1)

        # Conv Layer 2
        self.conv2 = nn.Conv1d(filters_1, filters_2, kernel_size=kernel_2, padding=kernel_2//2)
        self.bn2 = nn.BatchNorm1d(filters_2)

        # Channel Attention Module
        self.cam = ChannelAttentionModule(filters_2, reduction=cam_reduction)

        self.dropout = nn.Dropout(dropout)

        # Global pooling + Dense
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(filters_2 * 2, output_dim),  # *2 因为avg+max
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.output_dim = output_dim

    def forward(self, x):
        # x: [batch, 167]

        # 添加通道维度
        x = x.unsqueeze(1)  # [batch, 1, 167]

        # Conv1
        x = self.conv1(x)  # [batch, filters_1, 167]
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Conv2
        x = self.conv2(x)  # [batch, filters_2, 167]
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Channel Attention
        x = self.cam(x)  # [batch, filters_2, 167]

        # Global pooling (avg + max, 类似TriNet)
        avg_pool = self.global_avg_pool(x).squeeze(-1)  # [batch, filters_2]
        max_pool = self.global_max_pool(x).squeeze(-1)  # [batch, filters_2]
        x = torch.cat([avg_pool, max_pool], dim=1)  # [batch, filters_2*2]

        # Dense
        output = self.fc(x)  # [batch, output_dim]

        return output


class PositionalEncoding(nn.Module):
    """位置编码 (遵循TriNet/Transformer)"""

    def __init__(self, d_model, max_len=100):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]


class PhysicoTransformer(nn.Module):
    """
    分支3: Physico-Transformer (类似TriNet的PCPE-Encoder)

    设计要点:
    - 单头自注意力 (TriNet发现单头比多头好!)
    - 位置编码
    - Average pooling
    """

    def __init__(self, input_dim=9, output_dim=64,
                 d_model=32, nhead=1, num_layers=1, dropout=0.4):
        super().__init__()

        # 投影到d_model维度
        self.input_proj = nn.Linear(1, d_model)  # 每个属性单独处理

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_len=input_dim)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,  # 单头!
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.bn = nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(dropout)

        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.output_dim = output_dim

    def forward(self, x):
        # x: [batch, input_dim] e.g. [batch, 9]

        # 每个属性作为一个token
        x = x.unsqueeze(-1)  # [batch, 9, 1]
        x = self.input_proj(x)  # [batch, 9, d_model]

        # 位置编码
        x = self.pos_encoder(x)

        # Transformer Encoder
        x = self.transformer(x)  # [batch, 9, d_model]

        # Average pooling (TriNet使用)
        x = x.mean(dim=1)  # [batch, d_model]

        # BatchNorm + Dense
        x = self.bn(x)
        x = self.dropout(x)
        output = self.fc(x)  # [batch, output_dim]

        return output


# ============================================================
# MOLTRINET - MAIN MODEL
# ============================================================

class MolTriNet(nn.Module):
    """
    MolTriNet: 三融合网络

    架构 (遵循TriNet):
    1. SMILES-BiLSTM → 256维
    2. MACCS-CNN-CAM → 256维
    3. Physico-Transformer → 64维
    4. Concatenation → 576维
    5. Fusion layers → 输出
    """

    def __init__(self, vocab_size, num_classes=2, config=None):
        super().__init__()

        if config is None:
            config = Config()

        # 三个分支
        self.smiles_branch = SMILESBiLSTM(
            vocab_size=vocab_size,
            embed_dim=config.SMILES_EMBED_DIM,
            hidden_dim=config.SMILES_HIDDEN_DIM,
            output_dim=config.SMILES_OUTPUT_DIM,
            dropout=config.DROPOUT
        )

        self.maccs_branch = MACCSCNNwithCAM(
            input_dim=config.MACCS_DIM,
            output_dim=config.MACCS_OUTPUT_DIM,
            filters_1=config.CNN_FILTERS_1,
            filters_2=config.CNN_FILTERS_2,
            kernel_1=config.CNN_KERNEL_1,
            kernel_2=config.CNN_KERNEL_2,
            cam_reduction=config.CAM_REDUCTION,
            dropout=config.DROPOUT
        )

        self.physico_branch = PhysicoTransformer(
            input_dim=config.PHYSICO_DIM,
            output_dim=config.PHYSICO_OUTPUT_DIM,
            d_model=config.TRANSFORMER_DIM,
            nhead=config.TRANSFORMER_HEADS,
            dropout=config.DROPOUT
        )

        # Fusion dimension
        total_dim = (config.SMILES_OUTPUT_DIM +
                     config.MACCS_OUTPUT_DIM +
                     config.PHYSICO_OUTPUT_DIM)  # 256+256+64=576

        # BatchNorm for each branch (类似TriNet)
        self.bn_smiles = nn.BatchNorm1d(config.SMILES_OUTPUT_DIM)
        self.bn_maccs = nn.BatchNorm1d(config.MACCS_OUTPUT_DIM)
        self.bn_physico = nn.BatchNorm1d(config.PHYSICO_OUTPUT_DIM)

        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(total_dim, config.FUSION_HIDDEN),
            nn.BatchNorm1d(config.FUSION_HIDDEN),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.FUSION_HIDDEN, num_classes)
        )

        # 保存分支输出用于分析
        self.branch_outputs = {}

    def forward(self, smiles_seq, maccs, physico):
        # 三个分支
        smiles_out = self.smiles_branch(smiles_seq)  # [batch, 256]
        maccs_out = self.maccs_branch(maccs)  # [batch, 256]
        physico_out = self.physico_branch(physico)  # [batch, 64]

        # BatchNorm (类似TriNet)
        smiles_out = self.bn_smiles(smiles_out)
        maccs_out = self.bn_maccs(maccs_out)
        physico_out = self.bn_physico(physico_out)

        # 保存用于分析
        self.branch_outputs = {
            'SMILES-BiLSTM': smiles_out.detach(),
            'MACCS-CNN-CAM': maccs_out.detach(),
            'Physico-Transformer': physico_out.detach()
        }

        # Concatenation
        fused = torch.cat([smiles_out, maccs_out, physico_out], dim=1)  # [batch, 576]

        # Fusion + Output
        output = self.fusion(fused)  # [batch, num_classes]

        return output

    def get_branch_contributions(self):
        """获取各分支的贡献度"""
        if not self.branch_outputs:
            return None

        contributions = {}
        for name, output in self.branch_outputs.items():
            # 使用L2范数作为贡献度指标
            contributions[name] = output.norm(dim=1).mean().item()

        total = sum(contributions.values())
        if total > 0:
            contributions = {k: v/total for k, v in contributions.items()}

        return contributions


# ============================================================
# BASELINE MODEL - ALL MLP
# ============================================================

class AllMLPBaseline(nn.Module):
    """All-MLP基线模型"""

    def __init__(self, input_dim, hidden_dims=[256, 128, 64],
                 num_classes=2, dropout=0.4):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ============================================================
# LABEL SMOOTHING LOSS
# ============================================================

class LabelSmoothingCE(nn.Module):
    """Label Smoothing Cross Entropy"""

    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_probs = F.log_softmax(pred, dim=-1)

        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        return (-true_dist * log_probs).sum(dim=-1).mean()


# ============================================================
# TVI TRAINER (核心训练方法)
# ============================================================

class TVITrainer:
    """
    TVI (Training-Validation Interaction) 训练器

    核心思想（来自TriNet论文）：
    1. 先用随机划分训练N个epoch
    2. 找出验证集中的"难样本"（被错误分类>5次）
    3. 找出训练集中的"易样本"（每次都正确）
    4. 交换部分样本，重新划分
    5. 用新划分重新训练
    """

    def __init__(self, model_class, model_kwargs, device, config=None):
        self.model_class = model_class
        self.model_kwargs = model_kwargs
        self.device = device
        self.config = config if config else Config()

        self.sample_history = {}
        self.tvi_logs = []

    def _init_model(self):
        """初始化模型"""
        model = self.model_class(**self.model_kwargs).to(self.device)
        return model

    def _get_predictions(self, model, dataloader, is_moltrinet=True):
        """获取预测结果"""
        model.eval()
        all_correct = []

        with torch.no_grad():
            for batch in dataloader:
                if is_moltrinet:
                    smiles, maccs, physico, labels = batch
                    smiles = smiles.to(self.device)
                    maccs = maccs.to(self.device)
                    physico = physico.to(self.device)
                    outputs = model(smiles, maccs, physico)
                else:
                    features, labels = batch
                    features = features.to(self.device)
                    outputs = model(features)

                preds = outputs.argmax(dim=1).cpu()
                correct = (preds == labels).numpy()
                all_correct.extend(correct)

        return np.array(all_correct)

    def _find_hard_samples(self, val_indices, val_history):
        """找出验证集中的难样本"""
        hard_samples = []
        for idx in val_indices:
            if idx in val_history:
                recent = val_history[idx][-self.config.TVI_LOOKBACK:]
                error_count = sum(1 for correct in recent if not correct)
                if error_count > self.config.TVI_ERROR_THRESHOLD:
                    hard_samples.append(idx)
        return hard_samples

    def _find_easy_samples(self, train_indices, train_history):
        """找出训练集中的易样本"""
        easy_samples = []
        for idx in train_indices:
            if idx in train_history:
                recent = train_history[idx][-self.config.TVI_LOOKBACK:]
                if len(recent) >= self.config.TVI_LOOKBACK and all(recent):
                    easy_samples.append(idx)
        return easy_samples

    def _exchange_samples(self, train_indices, val_indices, hard_samples, easy_samples):
        """交换样本"""
        n_exchange = min(
            len(hard_samples),
            len(easy_samples),
            int(len(val_indices) * self.config.TVI_EXCHANGE_RATIO)
        )

        if n_exchange == 0:
            return train_indices, val_indices, 0

        hard_to_train = np.random.choice(hard_samples, n_exchange, replace=False)
        easy_to_val = np.random.choice(easy_samples, n_exchange, replace=False)

        new_train = list(train_indices)
        new_val = list(val_indices)

        for idx in hard_to_train:
            if idx in new_val:
                new_val.remove(idx)
                new_train.append(idx)

        for idx in easy_to_val:
            if idx in new_train:
                new_train.remove(idx)
                new_val.append(idx)

        return np.array(new_train), np.array(new_val), n_exchange

    def train(self, full_dataset, train_indices, val_indices,
              is_moltrinet=True, epochs=100, patience=15):
        """训练模型"""

        print(f"\n{'='*60}")
        print(f"TVI TRAINING (enabled={self.config.TVI_ENABLED})")
        print(f"{'='*60}")

        current_train_indices = train_indices.copy()
        current_val_indices = val_indices.copy()

        train_history = defaultdict(list)
        val_history = defaultdict(list)

        best_model_state = None
        best_val_loss = float('inf')
        best_val_acc = 0
        best_epoch = 0
        no_improve = 0

        history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': [],
            'tvi_events': []
        }

        tvi_iteration = 0
        criterion = LabelSmoothingCE(smoothing=self.config.LABEL_SMOOTHING)

        # 初始化模型
        model = self._init_model()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

        for epoch in range(epochs):
            # 创建数据加载器
            train_subset = Subset(full_dataset, current_train_indices)
            val_subset = Subset(full_dataset, current_val_indices)

            train_loader = DataLoader(train_subset, batch_size=self.config.BATCH_SIZE,
                                      shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=self.config.BATCH_SIZE,
                                   shuffle=False)

            # ========== 训练 ==========
            model.train()
            train_losses = []
            train_preds, train_targets = [], []

            for batch in train_loader:
                optimizer.zero_grad()

                if is_moltrinet:
                    smiles, maccs, physico, labels = batch
                    smiles = smiles.to(self.device)
                    maccs = maccs.to(self.device)
                    physico = physico.to(self.device)
                    labels = labels.to(self.device)
                    outputs = model(smiles, maccs, physico)
                else:
                    features, labels = batch
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    outputs = model(features)

                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.GRADIENT_CLIP)
                optimizer.step()

                train_losses.append(loss.item())
                train_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                train_targets.extend(labels.cpu().numpy())

            train_loss = np.mean(train_losses)
            train_acc = accuracy_score(train_targets, train_preds)
            train_f1 = f1_score(train_targets, train_preds, average='binary', zero_division=0)

            # ========== 验证 ==========
            model.eval()
            val_losses = []
            val_preds, val_targets = [], []

            with torch.no_grad():
                for batch in val_loader:
                    if is_moltrinet:
                        smiles, maccs, physico, labels = batch
                        smiles = smiles.to(self.device)
                        maccs = maccs.to(self.device)
                        physico = physico.to(self.device)
                        labels = labels.to(self.device)
                        outputs = model(smiles, maccs, physico)
                    else:
                        features, labels = batch
                        features = features.to(self.device)
                        labels = labels.to(self.device)
                        outputs = model(features)

                    loss = criterion(outputs, labels)
                    val_losses.append(loss.item())
                    val_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())

            val_loss = np.mean(val_losses)
            val_acc = accuracy_score(val_targets, val_preds)
            val_f1 = f1_score(val_targets, val_preds, average='binary', zero_division=0)

            scheduler.step(val_loss)

            # 记录历史
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            history['train_f1'].append(train_f1)
            history['val_f1'].append(val_f1)

            # 更新样本预测历史
            train_correct = self._get_predictions(model, train_loader, is_moltrinet)
            val_correct = self._get_predictions(model, val_loader, is_moltrinet)

            for i, idx in enumerate(current_train_indices):
                if i < len(train_correct):
                    train_history[idx].append(train_correct[i])
            for i, idx in enumerate(current_val_indices):
                if i < len(val_correct):
                    val_history[idx].append(val_correct[i])

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1

            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}: Loss={train_loss:.4f}/{val_loss:.4f}, "
                      f"Acc={train_acc:.4f}/{val_acc:.4f}, F1={train_f1:.4f}/{val_f1:.4f}")

            # ========== TVI交换 ==========
            if (self.config.TVI_ENABLED and
                epoch >= self.config.TVI_START_EPOCH and
                tvi_iteration < self.config.TVI_ITERATIONS and
                (epoch - self.config.TVI_START_EPOCH) % 15 == 0):

                print(f"\n  [TVI Iteration {tvi_iteration + 1}]")

                hard_samples = self._find_hard_samples(current_val_indices, val_history)
                easy_samples = self._find_easy_samples(current_train_indices, train_history)

                print(f"  - Hard samples in val: {len(hard_samples)}")
                print(f"  - Easy samples in train: {len(easy_samples)}")

                new_train, new_val, n_exchanged = self._exchange_samples(
                    current_train_indices, current_val_indices,
                    hard_samples, easy_samples
                )

                if n_exchanged > 0:
                    current_train_indices = new_train
                    current_val_indices = new_val

                    print(f"  - Exchanged {n_exchanged} samples")

                    history['tvi_events'].append({
                        'epoch': epoch,
                        'iteration': tvi_iteration,
                        'exchanged': n_exchanged
                    })

                    # 重新初始化模型
                    print(f"  - Reinitializing model...")
                    model = self._init_model()
                    optimizer = optim.AdamW(
                        model.parameters(),
                        lr=self.config.LEARNING_RATE,
                        weight_decay=self.config.WEIGHT_DECAY
                    )
                    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
                    no_improve = 0

                tvi_iteration += 1
                print()

            # 早停
            if no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        # 加载最佳模型
        model.load_state_dict(best_model_state)

        print(f"\n✓ Training complete. Best epoch: {best_epoch+1}, "
              f"Best val acc: {best_val_acc:.4f}")

        return model, history


# ============================================================
# EVALUATOR
# ============================================================

class Evaluator:
    """评估器"""

    @staticmethod
    def evaluate(model, dataloader, device, is_moltrinet=True):
        """评估模型"""
        model.eval()

        all_preds = []
        all_probs = []
        all_targets = []

        with torch.no_grad():
            for batch in dataloader:
                if is_moltrinet:
                    smiles, maccs, physico, labels = batch
                    smiles = smiles.to(device)
                    maccs = maccs.to(device)
                    physico = physico.to(device)
                    outputs = model(smiles, maccs, physico)
                else:
                    features, labels = batch
                    features = features.to(device)
                    outputs = model(features)

                probs = F.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)

        # 计算指标
        metrics = {
            'accuracy': accuracy_score(all_targets, all_preds),
            'precision': precision_score(all_targets, all_preds, zero_division=0),
            'recall': recall_score(all_targets, all_preds, zero_division=0),
            'f1': f1_score(all_targets, all_preds, zero_division=0),
            'mcc': matthews_corrcoef(all_targets, all_preds),
        }

        # AUC
        try:
            metrics['auc'] = roc_auc_score(all_targets, all_probs[:, 1])
        except:
            metrics['auc'] = 0.5

        # 混淆矩阵
        metrics['confusion_matrix'] = confusion_matrix(all_targets, all_preds)

        # 用于绘图
        metrics['y_true'] = all_targets
        metrics['y_pred'] = all_preds
        metrics['y_prob'] = all_probs[:, 1]

        return metrics


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

class ExperimentRunner:
    """实验运行器"""

    def __init__(self, data_path, target_column='HEPATOTOXICITY_MODEL'):
        self.data_path = data_path
        self.target_column = target_column
        self.device = Config.DEVICE
        self.results = {}

    def load_and_prepare_data(self):
        """加载和准备数据"""
        print("\n" + "="*60)
        print("DATA LOADING")
        print("="*60)

        # 加载数据
        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        print(f"✓ Loaded data: {len(df)} samples")

        # 筛选有效样本
        df = df.dropna(subset=[self.target_column, 'SMILES'])
        print(f"✓ After filtering: {len(df)} samples")

        # 转换标签
        # HEPATOTOXICITY_MODEL: true/false → 1/0
        if df[self.target_column].dtype == object:
            label_map = {'true': 1, 'false': 0, 'True': 1, 'False': 0}
            df['label'] = df[self.target_column].map(label_map)
        else:
            df['label'] = df[self.target_column].astype(int)

        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)

        print(f"✓ Valid samples: {len(df)}")
        print(f"✓ Label distribution: {dict(df['label'].value_counts())}")

        # 提取特征
        self.extractor = FeatureExtractor(max_smiles_len=Config.MAX_SMILES_LEN)
        features = self.extractor.extract_all_features(df)

        # 标签
        labels = df['label'].values

        # 划分数据
        n_samples = len(labels)
        indices = np.arange(n_samples)

        train_val_idx, test_idx = train_test_split(
            indices, test_size=Config.TEST_SIZE,
            stratify=labels, random_state=Config.SEED
        )
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=Config.VAL_SIZE,
            stratify=labels[train_val_idx], random_state=Config.SEED
        )

        print(f"\n✓ Data split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

        # 保存数据
        self.data = {
            'smiles': features['smiles'],
            'maccs': features['maccs'],
            'physico': features['physico'],
            'labels': labels,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx
        }

        self.vocab_size = self.extractor.tokenizer.vocab_size

        return self.data

    def run_moltrinet(self, use_tvi=True):
        """运行MolTriNet"""
        name = f"MolTriNet{'-TVI' if use_tvi else ''}"
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: {name}")
        print(f"{'='*60}")

        data = self.data

        # 创建数据集
        full_dataset = MolTriNetDataset(
            data['smiles'], data['maccs'], data['physico'], data['labels']
        )

        # 模型参数
        model_kwargs = {
            'vocab_size': self.vocab_size,
            'num_classes': 2
        }

        # TVI配置
        config = Config()
        config.TVI_ENABLED = use_tvi

        # 训练
        trainer = TVITrainer(
            model_class=MolTriNet,
            model_kwargs=model_kwargs,
            device=self.device,
            config=config
        )

        model, history = trainer.train(
            full_dataset=full_dataset,
            train_indices=data['train_idx'],
            val_indices=data['val_idx'],
            is_moltrinet=True,
            epochs=Config.MAX_EPOCHS,
            patience=Config.PATIENCE
        )

        # 评估
        test_subset = Subset(full_dataset, data['test_idx'])
        test_loader = DataLoader(test_subset, batch_size=Config.BATCH_SIZE, shuffle=False)

        metrics = Evaluator.evaluate(model, test_loader, self.device, is_moltrinet=True)

        # 保存结果
        self.results[name] = {
            'model': model,
            'history': history,
            'metrics': metrics
        }

        # 打印结果
        self._print_metrics(name, metrics)

        return self.results[name]

    def run_baseline_mlp(self):
        """运行All-MLP基线"""
        name = "All-MLP"
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: {name}")
        print(f"{'='*60}")

        data = self.data

        # 合并所有特征
        baseline_features = np.hstack([data['maccs'], data['physico']])
        print(f"Baseline features shape: {baseline_features.shape}")

        full_dataset = BaselineDataset(baseline_features, data['labels'])

        # 模型参数
        model_kwargs = {
            'input_dim': baseline_features.shape[1],
            'hidden_dims': [256, 128, 64],
            'num_classes': 2,
            'dropout': Config.DROPOUT
        }

        # TVI配置
        config = Config()
        config.TVI_ENABLED = False  # 基线不用TVI

        # 训练
        trainer = TVITrainer(
            model_class=AllMLPBaseline,
            model_kwargs=model_kwargs,
            device=self.device,
            config=config
        )

        model, history = trainer.train(
            full_dataset=full_dataset,
            train_indices=data['train_idx'],
            val_indices=data['val_idx'],
            is_moltrinet=False,
            epochs=Config.MAX_EPOCHS,
            patience=Config.PATIENCE
        )

        # 评估
        test_subset = Subset(full_dataset, data['test_idx'])
        test_loader = DataLoader(test_subset, batch_size=Config.BATCH_SIZE, shuffle=False)

        metrics = Evaluator.evaluate(model, test_loader, self.device, is_moltrinet=False)

        # 保存结果
        self.results[name] = {
            'model': model,
            'history': history,
            'metrics': metrics
        }

        # 打印结果
        self._print_metrics(name, metrics)

        return self.results[name]

    def _print_metrics(self, name, metrics):
        """打印指标"""
        print(f"\n{'='*50}")
        print(f"TEST RESULTS: {name}")
        print(f"{'='*50}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  MCC:       {metrics['mcc']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")
        print(f"\nConfusion Matrix:")
        print(metrics['confusion_matrix'])

    def run_all_experiments(self):
        """运行所有实验"""
        # 1. All-MLP 基线
        self.run_baseline_mlp()

        # 2. MolTriNet without TVI
        self.run_moltrinet(use_tvi=False)

        # 3. MolTriNet with TVI
        self.run_moltrinet(use_tvi=True)

        return self.results

    def generate_comparison_report(self):
        """生成对比报告"""
        print("\n" + "="*60)
        print("COMPARISON REPORT")
        print("="*60)

        summary = []
        for name, result in self.results.items():
            m = result['metrics']
            summary.append({
                'Model': name,
                'Accuracy': m['accuracy'],
                'Precision': m['precision'],
                'Recall': m['recall'],
                'F1': m['f1'],
                'MCC': m['mcc'],
                'AUC': m['auc']
            })

        df = pd.DataFrame(summary)
        print("\n" + df.to_string(index=False))

        # 保存
        df.to_csv('cmnpd_dataset_analysis_and_model_comparison/data/results/comparison_results.csv', index=False)

        return df

    def plot_results(self):
        """绘制结果图"""
        # 1. 训练曲线
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        colors = {'All-MLP': '#95a5a6', 'MolTriNet': '#3498db', 'MolTriNet-TVI': '#e74c3c'}

        for name, result in self.results.items():
            history = result['history']
            color = colors.get(name, '#333333')

            axes[0].plot(history['train_loss'], label=f'{name} (train)',
                        color=color, linestyle='-', alpha=0.7)
            axes[0].plot(history['val_loss'], label=f'{name} (val)',
                        color=color, linestyle='--', alpha=0.7)

            axes[1].plot(history['train_acc'], label=f'{name} (train)',
                        color=color, linestyle='-', alpha=0.7)
            axes[1].plot(history['val_acc'], label=f'{name} (val)',
                        color=color, linestyle='--', alpha=0.7)

            axes[2].plot(history['train_f1'], label=f'{name} (train)',
                        color=color, linestyle='-', alpha=0.7)
            axes[2].plot(history['val_f1'], label=f'{name} (val)',
                        color=color, linestyle='--', alpha=0.7)

        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        axes[2].set_title('F1 Score')
        axes[2].set_xlabel('Epoch')
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('cmnpd_dataset_analysis_and_model_comparison/figures/training/training_curves.png', dpi=300, bbox_inches='tight')
        plt.savefig('cmnpd_dataset_analysis_and_model_comparison/figures/training/training_curves.pdf', bbox_inches='tight')
        plt.close()

        # 2. 性能对比柱状图
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        models = list(self.results.keys())
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'MCC', 'AUC']

        x = np.arange(len(models))
        width = 0.12

        for i, metric in enumerate(metrics_to_plot):
            values = [self.results[m]['metrics'][metric.lower()] for m in models]
            axes[0].bar(x + i*width, values, width, label=metric)

        axes[0].set_xlabel('Model')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Performance Comparison')
        axes[0].set_xticks(x + width * 2.5)
        axes[0].set_xticklabels(models, rotation=15)
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_ylim(0, 1)

        # ROC曲线
        for name, result in self.results.items():
            m = result['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[1].plot(fpr, tpr, label=f"{name} (AUC={m['auc']:.3f})")

        axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curves')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('cmnpd_dataset_analysis_and_model_comparison/figures/comparison/performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig('cmnpd_dataset_analysis_and_model_comparison/figures/comparison/performance_comparison.pdf', bbox_inches='tight')
        plt.close()

        print("✓ Figures saved to cmnpd_dataset_analysis_and_model_comparison/figures/")


# ============================================================
# MAIN
# ============================================================

def main():
    """主函数"""
    start_time = time.time()

    # 创建目录
    create_directories()

    print("="*60)
    print("MolTriNet: 基于TriNet的小分子多特征融合网络")
    print("="*60)
    print(f"Device: {Config.DEVICE}")
    print(f"Task: 肝毒性预测 (HEPATOTOXICITY_MODEL)")
    print(f"TVI Enabled: {Config.TVI_ENABLED}")
    print()

    # 数据路径
    data_path = 'CMNPD_1_0_calc_prop.csv'

    # 检查数据文件
    if not os.path.exists(data_path):
        # 尝试其他路径
        alt_paths = [
            '/mnt/user-data/uploads/CMNPD_1_0_calc_prop.csv',
            'CMNPD_1.0_calc_prop.csv',
        ]
        for p in alt_paths:
            if os.path.exists(p):
                data_path = p
                break

    if not os.path.exists(data_path):
        print(f"ERROR: Data file not found")
        return

    print(f"Data file: {data_path}")

    # 运行实验
    runner = ExperimentRunner(data_path, target_column='HEPATOTOXICITY_MODEL')
    runner.load_and_prepare_data()
    runner.run_all_experiments()

    # 生成报告和图表
    runner.generate_comparison_report()
    runner.plot_results()
    # ============ 保存模型和结果 ============
    import pickle

    print("\n" + "=" * 60)
    print("SAVING MODELS AND RESULTS")
    print("=" * 60)

    for name, result in runner.results.items():
        safe_name = name.replace("-", "_").replace(" ", "_")

        # 保存模型权重
        model_path = f'cmnpd_dataset_analysis_and_model_comparison/data/models/{safe_name}_model.pth'
        torch.save(result['model'].state_dict(), model_path)
        print(f"  ✓ Model: {model_path}")

        # 保存训练历史
        history_path = f'cmnpd_dataset_analysis_and_model_comparison/data/models/{safe_name}_history.pkl'
        with open(history_path, 'wb') as f:
            pickle.dump(result['history'], f)
        print(f"  ✓ History: {history_path}")

        # 保存指标
        metrics_path = f'cmnpd_dataset_analysis_and_model_comparison/data/models/{safe_name}_metrics.pkl'
        metrics_to_save = {k: v.tolist() if hasattr(v, 'tolist') else v
                           for k, v in result['metrics'].items()}
        with open(metrics_path, 'wb') as f:
            pickle.dump(metrics_to_save, f)
        print(f"  ✓ Metrics: {metrics_path}")

    print("\n✓ All models saved!")


    # 完成
    elapsed_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"COMPLETE!")
    print(f"Total time: {format_time(elapsed_time)}")
    print(f"{'='*60}")




if __name__ == "__main__":
    main()
