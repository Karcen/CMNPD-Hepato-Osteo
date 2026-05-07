"""
================================================================================
Simple or Fusion?
Comprehensive Ablation Study for Molecular Property Prediction
================================================================================

完整消融实验设计:

消融实验1: 特征组合 (7个实验)
├── Only-SMILES
├── Only-MACCS
├── Only-Physico
├── SMILES + MACCS
├── SMILES + Physico
├── MACCS + Physico
└── All three (MolTriNet)

消融实验2: 网络结构 (10个实验)
├── SMILES: BiLSTM vs LSTM vs GRU
├── MACCS CNN kernel: 3 vs 5 vs 7 vs 9
└── Transformer heads: 1 vs 2 vs 4

消融实验3: TVI参数 (9个实验)
├── Start epoch: 5 vs 10 vs 15 vs 20
├── Iterations: 1 vs 2 vs 3
└── Exchange ratio: 0.3 vs 0.5 vs 0.7

主实验: 3个实验
├── All-MLP (Baseline)
├── MolTriNet
└── MolTriNet-TVI

总计: ~25+ 个实验，所有模型都会保存

================================================================================
"""

import pandas as pd
import numpy as np
import os
import time
import warnings
import pickle
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, TensorDataset
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef, roc_curve
)

from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit import DataStructs

import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import seaborn as sns

warnings.filterwarnings('ignore')


# ============================================================
# CONFIGURATION
# ============================================================
class Config:
    SEED = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    TEST_SIZE = 0.2
    VAL_SIZE = 0.2
    MAX_SMILES_LEN = 200

    # Default architecture
    SMILES_EMBED_DIM = 64
    SMILES_HIDDEN_DIM = 128
    SMILES_OUTPUT_DIM = 256

    MACCS_DIM = 167
    MACCS_OUTPUT_DIM = 256
    CNN_FILTERS_1 = 32
    CNN_FILTERS_2 = 64
    CNN_KERNEL_1 = 7
    CNN_KERNEL_2 = 5
    CAM_REDUCTION = 4

    PHYSICO_DIM = 9
    PHYSICO_OUTPUT_DIM = 64
    TRANSFORMER_HEADS = 1
    TRANSFORMER_DIM = 32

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

    # TVI defaults
    TVI_START_EPOCH = 10
    TVI_ITERATIONS = 2
    TVI_LOOKBACK = 10
    TVI_ERROR_THRESHOLD = 5
    TVI_EXCHANGE_RATIO = 0.5


np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(Config.SEED)


def create_directories():
    dirs = [
        'output_ablation/figures/main',
        'output_ablation/figures/ablation_features',
        'output_ablation/figures/ablation_architecture',
        'output_ablation/figures/ablation_tvi',
        'output_ablation/data/models',
        'output_ablation/data/results',
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✓ Directories created")


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"


# ============================================================
# SMILES TOKENIZER
# ============================================================
class SMILESTokenizer:
    SMILES_CHARS = [
        'C', 'N', 'O', 'S', 'P', 'F', 'I', 'H',
        'c', 'n', 'o', 's', 'p', 'B', 'K', 'V', 'Y', 'W',
        '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
        '(', ')', '[', ']', '=', '#', '@', '+', '-', '/', '\\', '.', '%', '*',
        'Cl', 'Br', 'Si', 'Se', 'Na', 'Li', 'Ca', 'Mg', 'Fe', 'Zn', 'Cu',
    ]

    def __init__(self, max_len=200):
        self.max_len = max_len
        self.char_to_idx = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for char in self.SMILES_CHARS:
            if char not in self.char_to_idx:
                self.char_to_idx[char] = idx
                idx += 1
        self.vocab_size = len(self.char_to_idx)

    def encode(self, smiles):
        tokens = []
        i = 0
        while i < len(smiles):
            if i + 1 < len(smiles) and smiles[i:i + 2] in self.char_to_idx:
                tokens.append(self.char_to_idx[smiles[i:i + 2]])
                i += 2
            elif smiles[i] in self.char_to_idx:
                tokens.append(self.char_to_idx[smiles[i]])
                i += 1
            else:
                tokens.append(self.char_to_idx['<UNK>'])
                i += 1

        if len(tokens) > self.max_len:
            tokens = tokens[:self.max_len]
        tokens += [0] * (self.max_len - len(tokens))
        return tokens

    def batch_encode(self, smiles_list):
        return [self.encode(s) for s in smiles_list]


# ============================================================
# FEATURE EXTRACTOR
# ============================================================
class FeatureExtractor:
    def __init__(self, max_smiles_len=200):
        self.tokenizer = SMILESTokenizer(max_len=max_smiles_len)
        self.scaler = None
        self.physico_features = [
            'MOLECULAR_WEIGHT', 'ALOGP', 'ROTATABLE_BONDS', 'HBA', 'HBD',
            'POLAR_SURFACE_AREA', 'AROMATIC_RINGS', 'HEAVY_ATOMS', 'QED_WEIGHTED'
        ]

    def extract_all_features(self, df):
        print("\n[Feature Extraction]")
        features = {}

        print("  SMILES encoding...", end=" ")
        features['smiles'] = np.array(self.tokenizer.batch_encode(df['SMILES'].astype(str).tolist()))
        print(f"✓ {features['smiles'].shape}")

        print("  MACCS fingerprints...", end=" ")
        features['maccs'] = self._extract_maccs(df['SMILES'])
        print(f"✓ {features['maccs'].shape}")

        print("  Physicochemical...", end=" ")
        features['physico'] = self._extract_physicochemical(df)
        print(f"✓ {features['physico'].shape}")

        return features

    def _extract_maccs(self, smiles_series):
        fps = []
        for smiles in smiles_series:
            try:
                mol = Chem.MolFromSmiles(str(smiles))
                if mol:
                    fp = MACCSkeys.GenMACCSKeys(mol)
                    arr = np.zeros(167, dtype=np.float32)
                    DataStructs.ConvertToNumpyArray(fp, arr)
                    fps.append(arr)
                else:
                    fps.append(np.zeros(167, dtype=np.float32))
            except:
                fps.append(np.zeros(167, dtype=np.float32))
        return np.array(fps)

    def _extract_physicochemical(self, df):
        X = df[self.physico_features].values.astype(float)
        for i in range(X.shape[1]):
            median = np.nanmedian(X[:, i])
            X[np.isnan(X[:, i]), i] = median
        self.scaler = RobustScaler()
        return self.scaler.fit_transform(X).astype(np.float32)


# ============================================================
# DATASETS
# ============================================================
class FlexibleDataset(Dataset):
    def __init__(self, features_dict, labels, feature_keys):
        self.features = {k: torch.tensor(features_dict[k],
                                         dtype=torch.long if k == 'smiles' else torch.float32)
                         for k in feature_keys if k in features_dict}
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.feature_keys = feature_keys

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sample = {k: v[idx] for k, v in self.features.items()}
        sample['label'] = self.labels[idx]
        return sample


# ============================================================
# NETWORK MODULES - 支持多种结构变体
# ============================================================

class SMILESEncoder(nn.Module):
    """SMILES编码器，支持BiLSTM/LSTM/GRU"""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128,
                 output_dim=256, dropout=0.4, rnn_type='bilstm'):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        bidirectional = 'bi' in self.rnn_type
        rnn_class = nn.GRU if 'gru' in self.rnn_type else nn.LSTM

        self.rnn = rnn_class(
            embed_dim, hidden_dim, num_layers=2,
            batch_first=True, bidirectional=bidirectional, dropout=dropout
        )

        hidden_mult = 2 if bidirectional else 1
        self.bn = nn.BatchNorm1d(hidden_dim * hidden_mult)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * hidden_mult, output_dim)
        self.output_dim = output_dim

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))

        if 'gru' in self.rnn_type:
            _, h_n = self.rnn(embedded)
        else:
            _, (h_n, _) = self.rnn(embedded)

        if 'bi' in self.rnn_type:
            hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            hidden = h_n[-1]

        hidden = self.dropout(self.bn(hidden))
        return self.fc(hidden)


class ChannelAttentionModule(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels)
        )

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x).squeeze(-1))
        max_out = self.mlp(self.max_pool(x).squeeze(-1))
        attention = torch.sigmoid(avg_out + max_out)
        return x * attention.unsqueeze(-1)


class MACCSEncoder(nn.Module):
    """MACCS编码器，支持不同kernel size"""

    def __init__(self, input_dim=167, output_dim=256, filters_1=32, filters_2=64,
                 kernel_1=7, kernel_2=5, cam_reduction=4, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv1d(1, filters_1, kernel_size=kernel_1, padding=kernel_1 // 2)
        self.bn1 = nn.BatchNorm1d(filters_1)
        self.conv2 = nn.Conv1d(filters_1, filters_2, kernel_size=kernel_2, padding=kernel_2 // 2)
        self.bn2 = nn.BatchNorm1d(filters_2)
        self.cam = ChannelAttentionModule(filters_2, reduction=cam_reduction)
        self.dropout = nn.Dropout(dropout)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(filters_2 * 2, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.output_dim = output_dim

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.dropout(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout(F.relu(self.bn2(self.conv2(x))))
        x = self.cam(x)
        avg_pool = self.global_avg_pool(x).squeeze(-1)
        max_pool = self.global_max_pool(x).squeeze(-1)
        return self.fc(torch.cat([avg_pool, max_pool], dim=1))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class PhysicoEncoder(nn.Module):
    """Physico编码器，支持不同head数"""

    def __init__(self, input_dim=9, output_dim=64, d_model=32, nhead=1, dropout=0.4):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=input_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.bn = nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.output_dim = output_dim

    def forward(self, x):
        x = self.input_proj(x.unsqueeze(-1))
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = self.dropout(self.bn(x.mean(dim=1)))
        return self.fc(x)


# ============================================================
# FLEXIBLE FUSION MODEL
# ============================================================

class FlexibleFusionModel(nn.Module):
    """灵活的融合模型，支持各种配置"""

    def __init__(self, vocab_size, feature_config, num_classes=2,
                 smiles_rnn_type='bilstm', maccs_kernel=7, transformer_heads=1,
                 dropout=0.4):
        super().__init__()

        self.feature_config = feature_config
        self.branches = nn.ModuleDict()
        self.branch_bns = nn.ModuleDict()

        total_dim = 0

        if feature_config.get('smiles', False):
            self.branches['smiles'] = SMILESEncoder(
                vocab_size=vocab_size,
                embed_dim=Config.SMILES_EMBED_DIM,
                hidden_dim=Config.SMILES_HIDDEN_DIM,
                output_dim=Config.SMILES_OUTPUT_DIM,
                dropout=dropout,
                rnn_type=smiles_rnn_type
            )
            self.branch_bns['smiles'] = nn.BatchNorm1d(Config.SMILES_OUTPUT_DIM)
            total_dim += Config.SMILES_OUTPUT_DIM

        if feature_config.get('maccs', False):
            self.branches['maccs'] = MACCSEncoder(
                input_dim=Config.MACCS_DIM,
                output_dim=Config.MACCS_OUTPUT_DIM,
                kernel_1=maccs_kernel,
                kernel_2=max(3, maccs_kernel - 2),
                dropout=dropout
            )
            self.branch_bns['maccs'] = nn.BatchNorm1d(Config.MACCS_OUTPUT_DIM)
            total_dim += Config.MACCS_OUTPUT_DIM

        if feature_config.get('physico', False):
            self.branches['physico'] = PhysicoEncoder(
                input_dim=Config.PHYSICO_DIM,
                output_dim=Config.PHYSICO_OUTPUT_DIM,
                nhead=transformer_heads,
                dropout=dropout
            )
            self.branch_bns['physico'] = nn.BatchNorm1d(Config.PHYSICO_OUTPUT_DIM)
            total_dim += Config.PHYSICO_OUTPUT_DIM

        self.fusion = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_dim, Config.FUSION_HIDDEN),
            nn.BatchNorm1d(Config.FUSION_HIDDEN),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(Config.FUSION_HIDDEN, num_classes)
        )

        self.total_dim = total_dim
        self._init_args = {
            'vocab_size': vocab_size,
            'feature_config': feature_config,
            'num_classes': num_classes,
            'smiles_rnn_type': smiles_rnn_type,
            'maccs_kernel': maccs_kernel,
            'transformer_heads': transformer_heads,
            'dropout': dropout
        }

    def forward(self, batch):
        outputs = []
        for key in ['smiles', 'maccs', 'physico']:
            if key in self.branches and key in batch:
                out = self.branches[key](batch[key])
                out = self.branch_bns[key](out)
                outputs.append(out)
        return self.fusion(torch.cat(outputs, dim=1))

    def get_init_args(self):
        return self._init_args


class SimpleMLPModel(nn.Module):
    """简单MLP基线"""

    def __init__(self, input_dim, hidden_dims=[256, 128, 64], num_classes=2, dropout=0.4):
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
        self._init_args = {'input_dim': input_dim, 'hidden_dims': hidden_dims,
                           'num_classes': num_classes, 'dropout': dropout}

    def forward(self, x):
        return self.model(x)

    def get_init_args(self):
        return self._init_args


# ============================================================
# LOSS FUNCTION
# ============================================================

class LabelSmoothingCE(nn.Module):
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
# UNIFIED TRAINER WITH TVI SUPPORT
# ============================================================

class UnifiedTrainer:
    """统一训练器，支持TVI和各种配置"""

    def __init__(self, device, tvi_config=None):
        self.device = device
        self.tvi_start = tvi_config.get('start_epoch', 10) if tvi_config else 10
        self.tvi_iterations = tvi_config.get('iterations', 2) if tvi_config else 2
        self.tvi_exchange_ratio = tvi_config.get('exchange_ratio', 0.5) if tvi_config else 0.5

    def train(self, model, full_dataset, train_indices, val_indices,
              model_type='flexible', use_tvi=False, verbose=True):

        model = model.to(self.device)
        criterion = LabelSmoothingCE(smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE,
                                weight_decay=Config.WEIGHT_DECAY)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

        best_model_state = None
        best_val_acc = 0
        best_epoch = 0
        no_improve = 0

        history = {'train_loss': [], 'val_loss': [], 'train_acc': [],
                   'val_acc': [], 'train_f1': [], 'val_f1': [], 'tvi_events': []}

        current_train_idx = train_indices.copy()
        current_val_idx = val_indices.copy()
        train_history = defaultdict(list)
        val_history = defaultdict(list)
        tvi_iteration = 0

        for epoch in range(Config.MAX_EPOCHS):
            # Create data loaders
            train_loader = DataLoader(Subset(full_dataset, current_train_idx),
                                      batch_size=Config.BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(Subset(full_dataset, current_val_idx),
                                    batch_size=Config.BATCH_SIZE, shuffle=False)

            # Training
            model.train()
            train_losses, train_preds, train_targets = [], [], []

            for batch in train_loader:
                optimizer.zero_grad()

                if model_type == 'flexible':
                    batch_device = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                    labels = batch['label'].to(self.device)
                    outputs = model(batch_device)
                else:
                    features, labels = batch[0].to(self.device), batch[1].to(self.device)
                    outputs = model(features)

                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRADIENT_CLIP)
                optimizer.step()

                train_losses.append(loss.item())
                train_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                train_targets.extend(labels.cpu().numpy())

            train_loss = np.mean(train_losses)
            train_acc = accuracy_score(train_targets, train_preds)
            train_f1 = f1_score(train_targets, train_preds, average='binary', zero_division=0)

            # Validation
            model.eval()
            val_losses, val_preds, val_targets = [], [], []

            with torch.no_grad():
                for batch in val_loader:
                    if model_type == 'flexible':
                        batch_device = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                        labels = batch['label'].to(self.device)
                        outputs = model(batch_device)
                    else:
                        features, labels = batch[0].to(self.device), batch[1].to(self.device)
                        outputs = model(features)

                    loss = criterion(outputs, labels)
                    val_losses.append(loss.item())
                    val_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())

            val_loss = np.mean(val_losses)
            val_acc = accuracy_score(val_targets, val_preds)
            val_f1 = f1_score(val_targets, val_preds, average='binary', zero_division=0)

            scheduler.step(val_loss)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            history['train_f1'].append(train_f1)
            history['val_f1'].append(val_f1)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1

            if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(f"    Epoch {epoch + 1:3d}: Loss={train_loss:.4f}/{val_loss:.4f}, "
                      f"Acc={train_acc:.4f}/{val_acc:.4f}")

            # TVI
            if use_tvi and epoch >= self.tvi_start and tvi_iteration < self.tvi_iterations:
                if (epoch - self.tvi_start) % 15 == 0:
                    # Get predictions for TVI
                    val_correct = self._get_predictions(model, val_loader, model_type)
                    train_correct = self._get_predictions(model, train_loader, model_type)

                    for i, idx in enumerate(current_train_idx[:len(train_correct)]):
                        train_history[idx].append(train_correct[i])
                    for i, idx in enumerate(current_val_idx[:len(val_correct)]):
                        val_history[idx].append(val_correct[i])

                    hard = [idx for idx in current_val_idx
                            if idx in val_history and sum(1 for c in val_history[idx][-10:] if not c) > 5]
                    easy = [idx for idx in current_train_idx
                            if idx in train_history and len(train_history[idx]) >= 10 and all(train_history[idx][-10:])]

                    n_exchange = min(len(hard), len(easy), int(len(current_val_idx) * self.tvi_exchange_ratio))

                    if n_exchange > 0:
                        if verbose:
                            print(f"\n    [TVI {tvi_iteration + 1}] Exchange {n_exchange} samples")

                        hard_sel = np.random.choice(hard, n_exchange, replace=False)
                        easy_sel = np.random.choice(easy, n_exchange, replace=False)

                        new_train = list(current_train_idx)
                        new_val = list(current_val_idx)

                        for idx in hard_sel:
                            if idx in new_val:
                                new_val.remove(idx)
                                new_train.append(idx)
                        for idx in easy_sel:
                            if idx in new_train:
                                new_train.remove(idx)
                                new_val.append(idx)

                        current_train_idx = np.array(new_train)
                        current_val_idx = np.array(new_val)

                        history['tvi_events'].append({'epoch': epoch, 'exchanged': n_exchange})

                        # Reinitialize model
                        if hasattr(model, 'get_init_args'):
                            model = model.__class__(**model.get_init_args()).to(self.device)
                        optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE,
                                                weight_decay=Config.WEIGHT_DECAY)
                        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
                        no_improve = 0
                        if verbose:
                            print(f"    Model reinitialized\n")

                    tvi_iteration += 1

            if no_improve >= Config.PATIENCE:
                if verbose:
                    print(f"    Early stopping at epoch {epoch + 1}")
                break

        model.load_state_dict(best_model_state)
        return model, history, best_val_acc, best_epoch

    def _get_predictions(self, model, dataloader, model_type):
        model.eval()
        correct = []
        with torch.no_grad():
            for batch in dataloader:
                if model_type == 'flexible':
                    batch_device = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                    labels = batch['label']
                    outputs = model(batch_device)
                else:
                    outputs = model(batch[0].to(self.device))
                    labels = batch[1]
                correct.extend((outputs.argmax(dim=1).cpu() == labels).numpy())
        return np.array(correct)


# ============================================================
# EVALUATOR
# ============================================================

class Evaluator:
    @staticmethod
    def evaluate(model, dataloader, device, model_type='flexible'):
        model.eval()
        all_preds, all_probs, all_targets = [], [], []

        with torch.no_grad():
            for batch in dataloader:
                if model_type == 'flexible':
                    batch_device = {k: v.to(device) for k, v in batch.items() if k != 'label'}
                    labels = batch['label']
                    outputs = model(batch_device)
                else:
                    outputs = model(batch[0].to(device))
                    labels = batch[1]

                probs = F.softmax(outputs, dim=1)
                all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)

        metrics = {
            'accuracy': accuracy_score(all_targets, all_preds),
            'precision': precision_score(all_targets, all_preds, zero_division=0),
            'recall': recall_score(all_targets, all_preds, zero_division=0),
            'f1': f1_score(all_targets, all_preds, zero_division=0),
            'mcc': matthews_corrcoef(all_targets, all_preds),
            'confusion_matrix': confusion_matrix(all_targets, all_preds),
            'y_true': all_targets,
            'y_pred': all_preds,
            'y_prob': all_probs[:, 1]
        }

        try:
            metrics['auc'] = roc_auc_score(all_targets, all_probs[:, 1])
        except:
            metrics['auc'] = 0.5

        return metrics


# ============================================================
# MODEL SAVER
# ============================================================

class ModelSaver:
    @staticmethod
    def save(name, model, history, metrics, save_dir='output_ablation/data/models'):
        os.makedirs(save_dir, exist_ok=True)
        safe_name = name.replace("-", "_").replace(" ", "_").replace("+", "_").replace("=", "_")

        # Save model
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_class': model.__class__.__name__,
            'init_args': model.get_init_args() if hasattr(model, 'get_init_args') else {}
        }, os.path.join(save_dir, f'{safe_name}_model.pth'))

        # Save history
        with open(os.path.join(save_dir, f'{safe_name}_history.pkl'), 'wb') as f:
            pickle.dump(history, f)

        # Save metrics
        metrics_save = {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in metrics.items()}
        with open(os.path.join(save_dir, f'{safe_name}_metrics.pkl'), 'wb') as f:
            pickle.dump(metrics_save, f)

        return safe_name


# ============================================================
# COMPREHENSIVE ABLATION EXPERIMENT RUNNER
# ============================================================

class AblationExperimentRunner:
    """完整消融实验运行器"""

    def __init__(self, data_path, target_column='HEPATOTOXICITY_MODEL'):
        self.data_path = data_path
        self.target_column = target_column
        self.device = Config.DEVICE
        self.results = {}
        self.data = None
        self.vocab_size = None

    def load_data(self):
        print("\n" + "=" * 70)
        print("DATA LOADING")
        print("=" * 70)

        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        print(f"Loaded: {len(df)} samples")

        df = df.dropna(subset=[self.target_column, 'SMILES'])

        if df[self.target_column].dtype == object:
            df['label'] = df[self.target_column].map({'true': 1, 'false': 0, 'True': 1, 'False': 0})
        else:
            df['label'] = df[self.target_column].astype(int)

        df = df.dropna(subset=['label'])
        df['label'] = df['label'].astype(int)
        print(f"Valid: {len(df)} | Labels: {dict(df['label'].value_counts())}")

        self.extractor = FeatureExtractor(max_smiles_len=Config.MAX_SMILES_LEN)
        features = self.extractor.extract_all_features(df)
        labels = df['label'].values

        indices = np.arange(len(labels))
        train_val_idx, test_idx = train_test_split(indices, test_size=Config.TEST_SIZE,
                                                   stratify=labels, random_state=Config.SEED)
        train_idx, val_idx = train_test_split(train_val_idx, test_size=Config.VAL_SIZE,
                                              stratify=labels[train_val_idx], random_state=Config.SEED)

        print(f"Split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

        self.data = {
            'features': features,
            'labels': labels,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx
        }
        self.vocab_size = self.extractor.tokenizer.vocab_size
        return self.data

    def _run_single_experiment(self, name, model, full_dataset, model_type='flexible',
                               use_tvi=False, tvi_config=None, verbose=True):
        """运行单个实验"""
        if verbose:
            print(f"\n{'─' * 60}")
            print(f"  {name}")
            print(f"{'─' * 60}")

        trainer = UnifiedTrainer(self.device, tvi_config)

        model, history, best_val_acc, best_epoch = trainer.train(
            model, full_dataset,
            self.data['train_idx'], self.data['val_idx'],
            model_type=model_type, use_tvi=use_tvi, verbose=verbose
        )

        # Evaluate
        test_loader = DataLoader(
            Subset(full_dataset, self.data['test_idx']),
            batch_size=Config.BATCH_SIZE, shuffle=False
        )
        metrics = Evaluator.evaluate(model, test_loader, self.device, model_type)

        # Save
        ModelSaver.save(name, model, history, metrics)

        self.results[name] = {
            'model': model,
            'history': history,
            'metrics': metrics,
            'best_epoch': best_epoch
        }

        if verbose:
            print(f"    ✓ Test Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, "
                  f"AUC: {metrics['auc']:.4f}")

        return metrics

    # ================================================================
    # MAIN EXPERIMENTS
    # ================================================================

    def run_main_experiments(self):
        """主实验: All-MLP, MolTriNet, MolTriNet-TVI"""
        print("\n\n" + "█" * 70)
        print("█  PART 1: MAIN EXPERIMENTS")
        print("█" * 70)

        # 1. All-MLP Baseline
        print("\n[1/3] All-MLP Baseline")
        X = np.hstack([self.data['features']['maccs'], self.data['features']['physico']])
        full_dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(self.data['labels'], dtype=torch.long)
        )
        model = SimpleMLPModel(input_dim=X.shape[1])
        self._run_single_experiment("All-MLP", model, full_dataset, model_type='mlp')

        # 2. MolTriNet
        print("\n[2/3] MolTriNet")
        feature_config = {'smiles': True, 'maccs': True, 'physico': True}
        full_dataset = FlexibleDataset(self.data['features'], self.data['labels'],
                                       ['smiles', 'maccs', 'physico'])
        model = FlexibleFusionModel(self.vocab_size, feature_config)
        self._run_single_experiment("MolTriNet", model, full_dataset)

        # 3. MolTriNet-TVI
        print("\n[3/3] MolTriNet-TVI")
        model = FlexibleFusionModel(self.vocab_size, feature_config)
        self._run_single_experiment("MolTriNet-TVI", model, full_dataset, use_tvi=True)

    # ================================================================
    # ABLATION 1: FEATURE COMBINATIONS
    # ================================================================

    def run_ablation_features(self):
        """消融实验1: 特征组合"""
        print("\n\n" + "█" * 70)
        print("█  PART 2: ABLATION - Feature Combinations (7 experiments)")
        print("█" * 70)

        experiments = [
            ("Only-SMILES", {'smiles': True, 'maccs': False, 'physico': False}),
            ("Only-MACCS", {'smiles': False, 'maccs': True, 'physico': False}),
            ("Only-Physico", {'smiles': False, 'maccs': False, 'physico': True}),
            ("SMILES+MACCS", {'smiles': True, 'maccs': True, 'physico': False}),
            ("SMILES+Physico", {'smiles': True, 'maccs': False, 'physico': True}),
            ("MACCS+Physico", {'smiles': False, 'maccs': True, 'physico': True}),
        ]

        for i, (name, config) in enumerate(experiments):
            print(f"\n[{i + 1}/{len(experiments)}] {name}")
            feature_keys = [k for k, v in config.items() if v]
            full_dataset = FlexibleDataset(self.data['features'], self.data['labels'], feature_keys)
            model = FlexibleFusionModel(self.vocab_size, config)
            self._run_single_experiment(name, model, full_dataset)

    # ================================================================
    # ABLATION 2: NETWORK ARCHITECTURE
    # ================================================================

    def run_ablation_architecture(self):
        """消融实验2: 网络结构"""
        print("\n\n" + "█" * 70)
        print("█  PART 3: ABLATION - Network Architecture (10 experiments)")
        print("█" * 70)

        feature_config = {'smiles': True, 'maccs': True, 'physico': True}
        feature_keys = ['smiles', 'maccs', 'physico']
        full_dataset = FlexibleDataset(self.data['features'], self.data['labels'], feature_keys)

        # 2.1 SMILES RNN Type: BiLSTM vs LSTM vs GRU
        print("\n--- SMILES Encoder Variants ---")
        rnn_types = ['bilstm', 'lstm', 'gru']
        for i, rnn_type in enumerate(rnn_types):
            name = f"RNN={rnn_type.upper()}"
            print(f"\n[{i + 1}/3] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config, smiles_rnn_type=rnn_type)
            self._run_single_experiment(name, model, full_dataset)

        # 2.2 MACCS CNN Kernel Size: 3, 5, 7, 9
        print("\n--- MACCS CNN Kernel Variants ---")
        kernels = [3, 5, 7, 9]
        for i, kernel in enumerate(kernels):
            name = f"Kernel={kernel}"
            print(f"\n[{i + 1}/4] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config, maccs_kernel=kernel)
            self._run_single_experiment(name, model, full_dataset)

        # 2.3 Transformer Heads: 1, 2, 4
        print("\n--- Transformer Head Variants ---")
        heads = [1, 2, 4]
        for i, nhead in enumerate(heads):
            name = f"Heads={nhead}"
            print(f"\n[{i + 1}/3] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config, transformer_heads=nhead)
            self._run_single_experiment(name, model, full_dataset)

    # ================================================================
    # ABLATION 3: TVI PARAMETERS
    # ================================================================

    def run_ablation_tvi(self):
        """消融实验3: TVI参数"""
        print("\n\n" + "█" * 70)
        print("█  PART 4: ABLATION - TVI Parameters (9 experiments)")
        print("█" * 70)

        feature_config = {'smiles': True, 'maccs': True, 'physico': True}
        feature_keys = ['smiles', 'maccs', 'physico']
        full_dataset = FlexibleDataset(self.data['features'], self.data['labels'], feature_keys)

        # 3.1 Start Epoch: 5, 10, 15, 20
        print("\n--- TVI Start Epoch Variants ---")
        start_epochs = [5, 10, 15, 20]
        for i, start in enumerate(start_epochs):
            name = f"TVI-Start={start}"
            print(f"\n[{i + 1}/4] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config)
            tvi_config = {'start_epoch': start, 'iterations': 2, 'exchange_ratio': 0.5}
            self._run_single_experiment(name, model, full_dataset, use_tvi=True, tvi_config=tvi_config)

        # 3.2 Iterations: 1, 2, 3
        print("\n--- TVI Iterations Variants ---")
        iterations = [1, 2, 3]
        for i, iters in enumerate(iterations):
            name = f"TVI-Iter={iters}"
            print(f"\n[{i + 1}/3] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config)
            tvi_config = {'start_epoch': 10, 'iterations': iters, 'exchange_ratio': 0.5}
            self._run_single_experiment(name, model, full_dataset, use_tvi=True, tvi_config=tvi_config)

        # 3.3 Exchange Ratio: 0.3, 0.5, 0.7
        print("\n--- TVI Exchange Ratio Variants ---")
        ratios = [0.3, 0.5, 0.7]
        for i, ratio in enumerate(ratios):
            name = f"TVI-Ratio={ratio}"
            print(f"\n[{i + 1}/3] {name}")
            model = FlexibleFusionModel(self.vocab_size, feature_config)
            tvi_config = {'start_epoch': 10, 'iterations': 2, 'exchange_ratio': ratio}
            self._run_single_experiment(name, model, full_dataset, use_tvi=True, tvi_config=tvi_config)

    # ================================================================
    # RUN ALL
    # ================================================================

    def run_all(self):
        """运行所有实验"""
        self.run_main_experiments()
        self.run_ablation_features()
        self.run_ablation_architecture()
        self.run_ablation_tvi()
        return self.results

    # ================================================================
    # GENERATE FIGURES
    # ================================================================

    def generate_all_figures(self):
        """生成所有图表"""
        print("\n\n" + "█" * 70)
        print("█  GENERATING FIGURES")
        print("█" * 70)

        self._plot_main_comparison()
        self._plot_feature_ablation()
        self._plot_architecture_ablation()
        self._plot_tvi_ablation()
        self._plot_all_roc_curves()

        print("\n✓ All figures saved!")

    def _plot_main_comparison(self):
        """主实验对比"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        main_models = ['All-MLP', 'MolTriNet', 'MolTriNet-TVI']
        main_models = [m for m in main_models if m in self.results]

        if not main_models:
            return

        # Bar chart
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'MCC', 'AUC']
        x = np.arange(len(main_models))
        width = 0.12
        colors = plt.cm.Set2(np.linspace(0, 1, len(metrics_names)))

        for i, metric in enumerate(metrics_names):
            values = [self.results[m]['metrics'][metric.lower()] for m in main_models]
            axes[0].bar(x + i * width, values, width, label=metric, color=colors[i])

        axes[0].set_xlabel('Model')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Main Experiment Results', fontweight='bold')
        axes[0].set_xticks(x + width * 2.5)
        axes[0].set_xticklabels(main_models)
        axes[0].legend(loc='lower right', fontsize=8)
        axes[0].set_ylim(0.7, 1.0)
        axes[0].grid(True, alpha=0.3, axis='y')

        # ROC curves
        colors_roc = {'All-MLP': '#2ecc71', 'MolTriNet': '#3498db', 'MolTriNet-TVI': '#e74c3c'}
        for name in main_models:
            m = self.results[name]['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[1].plot(fpr, tpr, color=colors_roc.get(name, '#333'),
                         label=f"{name} (AUC={m['auc']:.3f})", linewidth=2)
        axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curves', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('output_ablation/figures/main/main_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig('output_ablation/figures/main/main_comparison.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ main_comparison.png/pdf")

    def _plot_feature_ablation(self):
        """特征消融图"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Single features
        single = ['Only-SMILES', 'Only-MACCS', 'Only-Physico']
        single = [m for m in single if m in self.results]

        if single:
            accs = [self.results[m]['metrics']['accuracy'] for m in single]
            f1s = [self.results[m]['metrics']['f1'] for m in single]

            x = np.arange(len(single))
            width = 0.35
            axes[0].bar(x - width / 2, accs, width, label='Accuracy', color='#3498db')
            axes[0].bar(x + width / 2, f1s, width, label='F1 Score', color='#e74c3c')

            for i, (a, f) in enumerate(zip(accs, f1s)):
                axes[0].annotate(f'{a:.3f}', xy=(i - width / 2, a + 0.01), ha='center', fontsize=9)
                axes[0].annotate(f'{f:.3f}', xy=(i + width / 2, f + 0.01), ha='center', fontsize=9)

            axes[0].set_xticks(x)
            axes[0].set_xticklabels([s.replace('Only-', '') for s in single])
            axes[0].set_ylabel('Score')
            axes[0].set_title('Single Feature Performance', fontweight='bold')
            axes[0].legend()
            axes[0].set_ylim(0.5, 1.0)
            axes[0].grid(True, alpha=0.3, axis='y')

        # Combinations
        combos = ['Only-SMILES', 'Only-MACCS', 'Only-Physico',
                  'SMILES+MACCS', 'SMILES+Physico', 'MACCS+Physico', 'MolTriNet', 'All-MLP']
        combos = [m for m in combos if m in self.results]

        if combos:
            accs = [self.results[m]['metrics']['accuracy'] for m in combos]

            colors = ['#3498db' if 'Only' in m else '#e74c3c' if '+' in m else '#2ecc71' for m in combos]
            bars = axes[1].bar(range(len(combos)), accs, color=colors)

            for i, (bar, acc) in enumerate(zip(bars, accs)):
                axes[1].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.01),
                                 ha='center', fontsize=8, rotation=45)

            axes[1].set_xticks(range(len(combos)))
            axes[1].set_xticklabels(combos, rotation=45, ha='right')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('Feature Combination Comparison', fontweight='bold')
            axes[1].set_ylim(0.7, 1.0)
            axes[1].grid(True, alpha=0.3, axis='y')

            # Highlight best
            best_idx = np.argmax(accs)
            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)

        plt.tight_layout()
        plt.savefig('output_ablation/figures/ablation_features/feature_ablation.png', dpi=300, bbox_inches='tight')
        plt.savefig('output_ablation/figures/ablation_features/feature_ablation.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ feature_ablation.png/pdf")

    def _plot_architecture_ablation(self):
        """网络结构消融图"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # RNN types
        rnn_models = [m for m in self.results if 'RNN=' in m]
        if rnn_models:
            accs = [self.results[m]['metrics']['accuracy'] for m in rnn_models]
            labels = [m.replace('RNN=', '') for m in rnn_models]
            bars = axes[0].bar(labels, accs, color=['#3498db', '#e74c3c', '#2ecc71'])
            for bar, acc in zip(bars, accs):
                axes[0].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[0].set_ylabel('Accuracy')
            axes[0].set_title('SMILES Encoder: RNN Type', fontweight='bold')
            axes[0].set_ylim(0.85, 0.95)
            axes[0].grid(True, alpha=0.3, axis='y')

        # Kernel sizes
        kernel_models = [m for m in self.results if 'Kernel=' in m]
        if kernel_models:
            kernel_models = sorted(kernel_models, key=lambda x: int(x.split('=')[1]))
            accs = [self.results[m]['metrics']['accuracy'] for m in kernel_models]
            labels = [m.replace('Kernel=', '') for m in kernel_models]
            bars = axes[1].bar(labels, accs, color='#9b59b6')
            for bar, acc in zip(bars, accs):
                axes[1].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[1].set_xlabel('Kernel Size')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('MACCS CNN: Kernel Size', fontweight='bold')
            axes[1].set_ylim(0.85, 0.95)
            axes[1].grid(True, alpha=0.3, axis='y')

        # Transformer heads
        head_models = [m for m in self.results if 'Heads=' in m]
        if head_models:
            head_models = sorted(head_models, key=lambda x: int(x.split('=')[1]))
            accs = [self.results[m]['metrics']['accuracy'] for m in head_models]
            labels = [m.replace('Heads=', '') for m in head_models]
            bars = axes[2].bar(labels, accs, color='#f39c12')
            for bar, acc in zip(bars, accs):
                axes[2].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[2].set_xlabel('Number of Heads')
            axes[2].set_ylabel('Accuracy')
            axes[2].set_title('Transformer: Attention Heads', fontweight='bold')
            axes[2].set_ylim(0.85, 0.95)
            axes[2].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('output_ablation/figures/ablation_architecture/architecture_ablation.png', dpi=300, bbox_inches='tight')
        plt.savefig('output_ablation/figures/ablation_architecture/architecture_ablation.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ architecture_ablation.png/pdf")

    def _plot_tvi_ablation(self):
        """TVI参数消融图"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Start epoch
        start_models = [m for m in self.results if 'TVI-Start=' in m]
        if start_models:
            start_models = sorted(start_models, key=lambda x: int(x.split('=')[1]))
            accs = [self.results[m]['metrics']['accuracy'] for m in start_models]
            labels = [m.replace('TVI-Start=', '') for m in start_models]
            bars = axes[0].bar(labels, accs, color='#1abc9c')
            for bar, acc in zip(bars, accs):
                axes[0].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[0].set_xlabel('Start Epoch')
            axes[0].set_ylabel('Accuracy')
            axes[0].set_title('TVI: Start Epoch', fontweight='bold')
            axes[0].set_ylim(0.85, 0.95)
            axes[0].grid(True, alpha=0.3, axis='y')

        # Iterations
        iter_models = [m for m in self.results if 'TVI-Iter=' in m]
        if iter_models:
            iter_models = sorted(iter_models, key=lambda x: int(x.split('=')[1]))
            accs = [self.results[m]['metrics']['accuracy'] for m in iter_models]
            labels = [m.replace('TVI-Iter=', '') for m in iter_models]
            bars = axes[1].bar(labels, accs, color='#e67e22')
            for bar, acc in zip(bars, accs):
                axes[1].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[1].set_xlabel('Iterations')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('TVI: Number of Iterations', fontweight='bold')
            axes[1].set_ylim(0.85, 0.95)
            axes[1].grid(True, alpha=0.3, axis='y')

        # Exchange ratio
        ratio_models = [m for m in self.results if 'TVI-Ratio=' in m]
        if ratio_models:
            ratio_models = sorted(ratio_models, key=lambda x: float(x.split('=')[1]))
            accs = [self.results[m]['metrics']['accuracy'] for m in ratio_models]
            labels = [m.replace('TVI-Ratio=', '') for m in ratio_models]
            bars = axes[2].bar(labels, accs, color='#8e44ad')
            for bar, acc in zip(bars, accs):
                axes[2].annotate(f'{acc:.3f}', xy=(bar.get_x() + bar.get_width() / 2, acc + 0.005),
                                 ha='center', fontsize=10)
            axes[2].set_xlabel('Exchange Ratio')
            axes[2].set_ylabel('Accuracy')
            axes[2].set_title('TVI: Exchange Ratio', fontweight='bold')
            axes[2].set_ylim(0.85, 0.95)
            axes[2].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('output_ablation/figures/ablation_tvi/tvi_ablation.png', dpi=300, bbox_inches='tight')
        plt.savefig('output_ablation/figures/ablation_tvi/tvi_ablation.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ tvi_ablation.png/pdf")

    def _plot_all_roc_curves(self):
        """所有模型的ROC曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # Main models
        main_models = ['All-MLP', 'MolTriNet', 'MolTriNet-TVI']
        main_models = [m for m in main_models if m in self.results]
        for name in main_models:
            m = self.results[name]['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[0, 0].plot(fpr, tpr, label=f"{name} ({m['auc']:.3f})", linewidth=2)
        axes[0, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0, 0].set_title('Main Experiments', fontweight='bold')
        axes[0, 0].legend(loc='lower right')
        axes[0, 0].grid(True, alpha=0.3)

        # Feature ablation
        feature_models = ['Only-SMILES', 'Only-MACCS', 'Only-Physico', 'MACCS+Physico']
        feature_models = [m for m in feature_models if m in self.results]
        for name in feature_models:
            m = self.results[name]['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[0, 1].plot(fpr, tpr, label=f"{name} ({m['auc']:.3f})", linewidth=2)
        axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0, 1].set_title('Feature Ablation', fontweight='bold')
        axes[0, 1].legend(loc='lower right', fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # Architecture ablation
        arch_models = [m for m in self.results if 'RNN=' in m or 'Kernel=7' in m or 'Heads=1' in m]
        for name in arch_models[:5]:
            m = self.results[name]['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[1, 0].plot(fpr, tpr, label=f"{name} ({m['auc']:.3f})", linewidth=2)
        axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1, 0].set_title('Architecture Ablation (selected)', fontweight='bold')
        axes[1, 0].legend(loc='lower right', fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        # TVI ablation
        tvi_models = [m for m in self.results if 'TVI-' in m][:5]
        for name in tvi_models:
            m = self.results[name]['metrics']
            fpr, tpr, _ = roc_curve(m['y_true'], m['y_prob'])
            axes[1, 1].plot(fpr, tpr, label=f"{name} ({m['auc']:.3f})", linewidth=2)
        axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1, 1].set_title('TVI Ablation (selected)', fontweight='bold')
        axes[1, 1].legend(loc='lower right', fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        for ax in axes.flat:
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')

        plt.tight_layout()
        plt.savefig('output_ablation/figures/main/all_roc_curves.png', dpi=300, bbox_inches='tight')
        plt.savefig('output_ablation/figures/main/all_roc_curves.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ all_roc_curves.png/pdf")

    # ================================================================
    # FINAL REPORT
    # ================================================================

    def generate_report(self):
        """生成最终报告"""
        print("\n\n" + "█" * 70)
        print("█  FINAL REPORT")
        print("█" * 70)

        # Create summary DataFrame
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
        df = df.sort_values('Accuracy', ascending=False)

        # Save
        df.to_csv('output_ablation/data/results/complete_results.csv', index=False)

        # Print
        print("\n" + "─" * 70)
        print("ALL RESULTS (sorted by Accuracy)")
        print("─" * 70)
        print(df.to_string(index=False))

        # Key findings
        print("\n" + "─" * 70)
        print("KEY FINDINGS")
        print("─" * 70)

        best = df.iloc[0]
        print(f"  ★ Best Model: {best['Model']} (Acc={best['Accuracy']:.4f})")

        if 'All-MLP' in self.results and 'MolTriNet' in self.results:
            mlp_acc = self.results['All-MLP']['metrics']['accuracy']
            tri_acc = self.results['MolTriNet']['metrics']['accuracy']
            if mlp_acc > tri_acc:
                print(f"  ★ Simple > Fusion: All-MLP beats MolTriNet by {(mlp_acc - tri_acc) * 100:.2f}%")

        # Best single feature
        single_features = {m: self.results[m]['metrics']['accuracy']
                           for m in ['Only-SMILES', 'Only-MACCS', 'Only-Physico'] if m in self.results}
        if single_features:
            best_single = max(single_features, key=single_features.get)
            print(f"  ★ Best Single Feature: {best_single} (Acc={single_features[best_single]:.4f})")

        print("\n" + "─" * 70)
        print("SAVED FILES")
        print("─" * 70)
        print("  Models:  output_ablation/data/models/*.pth")
        print("  History: output_ablation/data/models/*_history.pkl")
        print("  Metrics: output_ablation/data/models/*_metrics.pkl")
        print("  Results: output_ablation/data/results/complete_results.csv")
        print("  Figures: output_ablation/figures/*/")

        return df


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()
    create_directories()

    print("\n" + "█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  Simple or Fusion? Complete Ablation Study".center(68) + "█")
    print("█" + "  ~25 Experiments with Full Model Saving".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    print(f"\nDevice: {Config.DEVICE}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Find data
    data_path = 'CMNPD_1.0_calc_prop.csv'
    for p in ['CMNPD_1_0_calc_prop.csv', '/mnt/user-data/uploads/CMNPD_1_0_calc_prop.csv']:
        if os.path.exists(p):
            data_path = p
            break

    if not os.path.exists(data_path):
        print("ERROR: Data file not found!")
        return

    print(f"Data: {data_path}")

    # Run
    runner = AblationExperimentRunner(data_path)
    runner.load_data()
    runner.run_all()
    runner.generate_all_figures()
    summary_df = runner.generate_report()

    elapsed = time.time() - start_time
    print(f"\n" + "█" * 70)
    print(f"█  COMPLETE! Total time: {format_time(elapsed)}".ljust(69) + "█")
    print(f"█  Total experiments: {len(runner.results)}".ljust(69) + "█")
    print("█" * 70)


if __name__ == "__main__":
    main()