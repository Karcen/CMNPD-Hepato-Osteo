import pandas as pd
import numpy as np
import os
import time
import warnings
import pickle
from datetime import datetime
from collections import defaultdict
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef, roc_curve
)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage

from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit import DataStructs

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 100
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.patches as mpatches

# SHAP
import shap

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

    # MLP Architecture
    MLP_HIDDEN_DIMS = [256, 128, 64]
    DROPOUT = 0.4

    # Feature dimensions
    MACCS_DIM = 167
    PHYSICO_DIM = 9
    TOTAL_DIM = MACCS_DIM + PHYSICO_DIM  # 176

    # Training
    BATCH_SIZE = 64
    MAX_EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    PATIENCE = 15

    # SHAP Analysis Settings
    SHAP_BACKGROUND_SAMPLES = 100
    SHAP_EXPLAIN_SAMPLES = 300
    SHAP_INTERACTION_SAMPLES = 100  # Fewer for interaction (slow)
    BOOTSTRAP_ITERATIONS = 50
    N_CLUSTERS = 5
    TOP_K_FEATURES = 30
    TOP_K_INTERACTIONS = 20


np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)


def create_directories():
    dirs = [
        'output_shap_mlp/figures/part1_global',
        'output_shap_mlp/figures/part2_interaction',
        'output_shap_mlp/figures/part3_local',
        'output_shap_mlp/figures/part4_errors',
        'output_shap_mlp/figures/part5_maccs',
        'output_shap_mlp/figures/part6_physico',
        'output_shap_mlp/figures/part7_clusters',
        'output_shap_mlp/figures/part8_comparative',
        'output_shap_mlp/figures/part9_publication',
        'output_shap_mlp/data/tables',
        'output_shap_mlp/data/shap_values',
        'output_shap_mlp/data/models',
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
# MACCS KEYS DEFINITIONS
# ============================================================
MACCS_KEYS_DESCRIPTIONS = {
    0: "ISOTOPE", 1: "103<ATOMIC_NO<256", 2: "Group IVA,VA,VIA Periods 4-6",
    3: "ACTINIDE", 4: "Group IIIB,IVB", 5: "LANTHANIDE", 6: "Group VB,VIB,VIIB",
    7: "QAAA@1", 8: "Group VIII (Fe,Co,Ni)", 9: "Group IIA (Alkaline Earth)",
    10: "4M Ring", 11: "Group IB,IIB (Cu,Ag,Au)", 12: "ON(C)C", 13: "S-S",
    14: "OC(O)O", 15: "QAA@1", 16: "CTC", 17: "Group IIIA (B,Al)", 18: "7M Ring",
    19: "Si", 20: "C=C(Q)Q", 21: "3M Ring", 22: "NC(O)O", 23: "N-O", 24: "NC(N)N",
    25: "C$=C($A)$A", 26: "I", 27: "QCH2Q", 28: "P", 29: "CQ(C)(C)A", 30: "QX",
    31: "CSN", 32: "NS", 33: "CH2=A", 34: "Group IA (Alkali)", 35: "S Heterocycle",
    36: "NC(O)N", 37: "NC(C)N", 38: "OS(O)O", 39: "S-O", 40: "CTN", 41: "F",
    42: "QHAQH", 43: "OTHER", 44: "C=CN", 45: "Br", 46: "SAN", 47: "OQ(O)O",
    48: "CHARGE", 49: "C=C(C)C", 50: "CSO", 51: "NN", 52: "QHAAAQH", 53: "QHAAQH",
    54: "OSO", 55: "ON(O)C", 56: "O Heterocycle", 57: "QSQ", 58: "Snot%A%A",
    59: "S=O", 60: "AS(A)A", 61: "A$A!A$A", 62: "N=O", 63: "A$A!S", 64: "C%N",
    65: "CC(C)(C)A", 66: "QS", 67: "QHQH", 68: "QQH", 69: "QNQ", 70: "NO",
    71: "OAAO", 72: "S=A", 73: "CH3ACH3", 74: "A!N$A", 75: "C=C(A)A", 76: "NAN",
    77: "C=N", 78: "NAAN", 79: "NAAAN", 80: "SA(A)A", 81: "ACH2QH", 82: "QAAAA@1",
    83: "NH2", 84: "CN(C)C", 85: "CH2QCH2", 86: "X!A$A", 87: "S", 88: "OAAAO",
    89: "QHAACH2A", 90: "QHAAACH2A", 91: "OC(N)C", 92: "QCH3", 93: "QN",
    94: "NAAO", 95: "5M Ring", 96: "NAAAO", 97: "QAAAAA@1", 98: "C=C",
    99: "ACH2N", 100: "8M Ring", 101: "QO", 102: "Cl", 103: "QHACH2A",
    104: "A$A($A)$A", 105: "QA(Q)Q", 106: "XA(A)A", 107: "CH3AAACH2A",
    108: "ACH2O", 109: "NCO", 110: "NACH2A", 111: "AA(A)(A)A", 112: "Onot%A%A",
    113: "CH3CH2A", 114: "CH3ACH2A", 115: "CH3AACH2A", 116: "NAO",
    117: "ACH2CH2A>1", 118: "N=A", 119: "Heterocyclic>1", 120: "N Heterocycle",
    121: "AN(A)A", 122: "OCO", 123: "QQ", 124: "Aromatic>1", 125: "A!O!A",
    126: "A$A!O>1", 127: "ACH2AAACH2A", 128: "ACH2AACH2A", 129: "QQ>1",
    130: "QH>1", 131: "OACH2A", 132: "A$A!N", 133: "X (Halogen)", 134: "Nnot%A%A",
    135: "O=A>1", 136: "Heterocycle", 137: "QCH2A>1", 138: "OH", 139: "O>3",
    140: "CH3>2", 141: "N>1", 142: "A$A!O", 143: "Anot%A%Anot%A", 144: "6M Ring>1",
    145: "O>2", 146: "ACH2CH2A", 147: "AQ(A)A", 148: "CH3>1", 149: "A!A$A!A",
    150: "NH", 151: "OC(C)C", 152: "QCH2A", 153: "C=O", 154: "A!CH2!A",
    155: "NA(A)A", 156: "C-O", 157: "C-N", 158: "O>1", 159: "CH3", 160: "N",
    161: "Aromatic", 162: "6M Ring", 163: "O", 164: "Ring", 165: "Fragments", 166: "?"
}

PHYSICO_NAMES = [
    'Molecular Weight', 'ALogP', 'Rotatable Bonds', 'H-Bond Acceptors',
    'H-Bond Donors', 'Polar Surface Area', 'Aromatic Rings', 'Heavy Atoms', 'QED Score'
]
PHYSICO_NAMES_SHORT = ['MW', 'ALogP', 'RotB', 'HBA', 'HBD', 'PSA', 'AroRing', 'HeavyAt', 'QED']


def get_feature_names():
    """获取所有176个特征的名称"""
    names = []
    # MACCS keys (0-166)
    for i in range(167):
        desc = MACCS_KEYS_DESCRIPTIONS.get(int(i), f'Key{i}')
        names.append(f"MACCS_{i}:{desc[:15]}")
    # Physicochemical (167-175)
    for name in PHYSICO_NAMES_SHORT:
        names.append(f"Phys_{name}")
    return names


def get_feature_names_short():
    """获取简短的特征名称"""
    names = []
    for i in range(167):
        names.append(f"M{i}")
    for name in PHYSICO_NAMES_SHORT:
        names.append(name)
    return names


# ============================================================
# FEATURE EXTRACTOR
# ============================================================
class FeatureExtractor:
    def __init__(self):
        self.scaler = None
        self.physico_features = [
            'MOLECULAR_WEIGHT', 'ALOGP', 'ROTATABLE_BONDS', 'HBA', 'HBD',
            'POLAR_SURFACE_AREA', 'AROMATIC_RINGS', 'HEAVY_ATOMS', 'QED_WEIGHTED'
        ]

    def extract_all_features(self, df):
        print("\n[Feature Extraction]")

        # MACCS fingerprints
        print("  MACCS fingerprints...", end=" ")
        maccs = self._extract_maccs(df['SMILES'])
        print(f"✓ {maccs.shape}")

        # Physicochemical properties
        print("  Physicochemical properties...", end=" ")
        physico, physico_raw = self._extract_physicochemical(df)
        print(f"✓ {physico.shape}")

        # Combined features for MLP
        combined = np.concatenate([maccs, physico], axis=1)
        print(f"  Combined features: {combined.shape}")

        return {
            'maccs': maccs,
            'physico': physico,
            'physico_raw': physico_raw,
            'combined': combined
        }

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
        X_raw = X.copy()
        for i in range(X.shape[1]):
            median = np.nanmedian(X[:, i])
            X[np.isnan(X[:, i]), i] = median
            X_raw[np.isnan(X_raw[:, i]), i] = median
        self.scaler = RobustScaler()
        return self.scaler.fit_transform(X).astype(np.float32), X_raw.astype(np.float32)


# ============================================================
# ALL-MLP MODEL
# ============================================================
class AllMLP(nn.Module):
    """All-MLP baseline model"""

    def __init__(self, input_dim=176, hidden_dims=[256, 128, 64],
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

        self._init_args = {
            'input_dim': input_dim,
            'hidden_dims': hidden_dims,
            'num_classes': num_classes,
            'dropout': dropout
        }

    def forward(self, x):
        return self.model(x)

    def get_init_args(self):
        return self._init_args


# ============================================================
# TRAINER
# ============================================================
class MLPTrainer:
    def __init__(self, device):
        self.device = device

    def train(self, model, train_loader, val_loader, epochs=100, patience=15):
        model = model.to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE,
                                       weight_decay=Config.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=8
        )
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0
        best_state = None
        no_improve = 0

        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0
            train_preds, train_labels = [], []

            for features, labels in train_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()
                train_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                train_labels.extend(labels.cpu().numpy())

            train_acc = accuracy_score(train_labels, train_preds)

            # Validation
            model.eval()
            val_loss = 0
            val_preds, val_labels = [], []

            with torch.no_grad():
                for features, labels in val_loader:
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    outputs = model(features)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    val_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())

            val_acc = accuracy_score(val_labels, val_preds)
            scheduler.step(val_loss)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

            if no_improve >= patience:
                print(f"    Early stopping at epoch {epoch+1}")
                break

        model.load_state_dict(best_state)
        return model


# ============================================================
# DEEP SHAP ANALYZER
# ============================================================
class DeepSHAPAnalyzer:
    """深度SHAP分析器"""

    def __init__(self, model, features, labels, device,
                 train_idx, val_idx, test_idx, smiles=None, physico_raw=None):
        self.model = model.to(device)
        self.model.eval()
        self.features = features
        self.labels = labels
        self.device = device
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx
        self.smiles = smiles
        self.physico_raw = physico_raw

        self.feature_names = get_feature_names()
        self.feature_names_short = get_feature_names_short()

        # Results storage
        self.shap_values = None
        self.shap_interaction_values = None
        self.predictions = None
        self.probabilities = None
        self.explainer = None

    def _predict_proba(self, x):
        """预测函数（返回概率）"""
        x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(x_tensor)
            probs = F.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def _predict_class(self, x):
        """预测类别"""
        probs = self._predict_proba(x)
        return probs.argmax(axis=1)

    def compute_shap_values(self, n_background=None, n_explain=None):
        """计算SHAP值"""
        print("\n" + "="*70)
        print("COMPUTING SHAP VALUES")
        print("="*70)

        n_background = n_background or Config.SHAP_BACKGROUND_SAMPLES
        n_explain = n_explain or Config.SHAP_EXPLAIN_SAMPLES

        # Background data (from training set)
        bg_idx = np.random.choice(self.train_idx, min(n_background, len(self.train_idx)), replace=False)
        background = self.features[bg_idx]

        # Data to explain (from test set)
        explain_idx = self.test_idx[:n_explain] if len(self.test_idx) >= n_explain else self.test_idx
        explain_data = self.features[explain_idx]
        explain_labels = self.labels[explain_idx]

        print(f"  Background samples: {len(background)}")
        print(f"  Samples to explain: {len(explain_data)}")

        # Create explainer
        print("  Creating KernelExplainer...")
        self.explainer = shap.KernelExplainer(self._predict_proba, background)

        # Compute SHAP values
        print("  Computing SHAP values (this may take a while)...")
        shap_values = self.explainer.shap_values(explain_data, nsamples=500)

        # Get predictions
        predictions = self._predict_class(explain_data)
        probabilities = self._predict_proba(explain_data)

        # Store results (use positive class SHAP values)
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            # List format: [class_0_shap, class_1_shap]
            self.shap_values = shap_values[1]  # Use positive class
        elif len(shap_values.shape) == 3:
            # Array format: (n_samples, n_features, n_classes)
            self.shap_values = shap_values[:, :, 1]  # Use positive class
        else:
            self.shap_values = shap_values

        self.explain_data = explain_data
        self.explain_labels = explain_labels
        self.explain_idx = explain_idx
        self.predictions = predictions
        self.probabilities = probabilities

        print(f"  ✓ SHAP values computed: {self.shap_values.shape}")

        return self.shap_values

    def compute_shap_interactions(self, n_samples=None):
        """计算SHAP交互值（二阶效应）"""
        print("\n" + "="*70)
        print("COMPUTING SHAP INTERACTION VALUES")
        print("="*70)

        n_samples = n_samples or Config.SHAP_INTERACTION_SAMPLES

        # Use fewer samples for interaction (very slow)
        interaction_idx = np.random.choice(len(self.explain_data),
                                           min(n_samples, len(self.explain_data)),
                                           replace=False)
        interaction_data = self.explain_data[interaction_idx]

        print(f"  Samples for interaction: {len(interaction_data)}")
        print("  Computing interaction values (this is slow)...")

        # For interaction values, we need a different approach
        # We'll compute approximate interactions using the main effects
        # True interaction values require shap.TreeExplainer or specific methods

        # Compute pairwise feature contribution correlations as proxy
        shap_subset = self.shap_values[interaction_idx]

        # Interaction matrix based on SHAP correlation
        n_features = shap_subset.shape[1]
        interaction_matrix = np.zeros((n_features, n_features))

        for i in range(n_features):
            for j in range(i, n_features):
                if np.std(shap_subset[:, i]) > 0 and np.std(shap_subset[:, j]) > 0:
                    corr = np.corrcoef(shap_subset[:, i], shap_subset[:, j])[0, 1]
                    interaction_matrix[i, j] = corr
                    interaction_matrix[j, i] = corr

        self.interaction_matrix = interaction_matrix
        print("  ✓ Interaction matrix computed")

        return interaction_matrix

    def get_prediction_categories(self):
        """获取预测类别（TP, TN, FP, FN）"""
        categories = {
            'TP': [],  # True Positive
            'TN': [],  # True Negative
            'FP': [],  # False Positive
            'FN': []   # False Negative
        }

        for i in range(len(self.explain_labels)):
            true_label = self.explain_labels[i]
            pred_label = self.predictions[i]

            if true_label == 1 and pred_label == 1:
                categories['TP'].append(i)
            elif true_label == 0 and pred_label == 0:
                categories['TN'].append(i)
            elif true_label == 0 and pred_label == 1:
                categories['FP'].append(i)
            else:  # true_label == 1 and pred_label == 0
                categories['FN'].append(i)

        return categories


# ============================================================
# VISUALIZATION ENGINE
# ============================================================
class SHAPVisualizationEngine:
    """SHAP可视化引擎"""

    def __init__(self, analyzer, save_dir='output_shap_mlp/figures'):
        self.analyzer = analyzer
        self.save_dir = save_dir
        self.shap_values = analyzer.shap_values
        self.explain_data = analyzer.explain_data
        self.explain_labels = analyzer.explain_labels
        self.feature_names = analyzer.feature_names
        self.feature_names_short = analyzer.feature_names_short

    # ============================================================
    # PART 1: GLOBAL FEATURE IMPORTANCE
    # ============================================================

    def plot_part1_global_importance(self):
        """Part 1: 全局特征重要性分析"""
        print("\n[Part 1: Global Feature Importance]")

        # 1.1 Overall importance - Top features
        self._plot_1_1_top_features()

        # 1.2 MACCS vs Physico comparison
        self._plot_1_2_branch_comparison()

        # 1.3 Full beeswarm plot
        self._plot_1_3_beeswarm()

        # 1.4 Importance stability (bootstrap)
        self._plot_1_4_stability()

    def _plot_1_1_top_features(self, top_k=30):
        """Top-K特征重要性"""
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        sorted_idx = np.argsort(mean_abs_shap)[-top_k:][::-1]
        sorted_idx = sorted_idx.astype(int)  # Ensure integer type

        fig, axes = plt.subplots(1, 2, figsize=(16, 10))

        # Bar plot
        names = [self.feature_names[int(i)][:25] for i in sorted_idx]
        values = mean_abs_shap[sorted_idx]

        # Color by feature type
        colors = ['#9b59b6' if int(i) < 167 else '#2ecc71' for i in sorted_idx]

        bars = axes[0].barh(range(top_k), values, color=colors)
        axes[0].set_yticks(range(top_k))
        axes[0].set_yticklabels(names, fontsize=8)
        axes[0].set_xlabel('Mean |SHAP Value|', fontsize=11)
        axes[0].set_title(f'Top {top_k} Most Important Features', fontsize=13, fontweight='bold')
        axes[0].invert_yaxis()

        # Add legend
        legend_elements = [
            Patch(facecolor='#9b59b6', label='MACCS Key'),
            Patch(facecolor='#2ecc71', label='Physicochemical')
        ]
        axes[0].legend(handles=legend_elements, loc='lower right')

        # Add values
        for bar, val in zip(bars, values):
            axes[0].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                        f'{val:.4f}', va='center', fontsize=7)

        # Cumulative importance
        cumsum = np.cumsum(values) / np.sum(mean_abs_shap)
        axes[1].plot(range(1, top_k+1), cumsum, 'b-o', markersize=4)
        axes[1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80% threshold')
        axes[1].axhline(y=0.9, color='orange', linestyle='--', alpha=0.5, label='90% threshold')
        axes[1].set_xlabel('Number of Top Features', fontsize=11)
        axes[1].set_ylabel('Cumulative Importance', fontsize=11)
        axes[1].set_title('Cumulative Feature Importance', fontsize=13, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(0, 1.05)

        # Find thresholds
        n_80 = np.argmax(cumsum >= 0.8) + 1
        n_90 = np.argmax(cumsum >= 0.9) + 1
        axes[1].annotate(f'{n_80} features\nfor 80%', xy=(n_80, 0.8),
                        xytext=(n_80+3, 0.7), fontsize=9,
                        arrowprops=dict(arrowstyle='->', color='red'))

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part1_global/1_1_top_features.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part1_global/1_1_top_features.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 1_1_top_features.png/pdf")

    def _plot_1_2_branch_comparison(self):
        """MACCS vs Physicochemical 贡献对比"""
        # Separate SHAP values
        shap_maccs = self.shap_values[:, :167]
        shap_physico = self.shap_values[:, 167:]

        # Total contribution
        total_maccs = np.abs(shap_maccs).sum(axis=1).mean()
        total_physico = np.abs(shap_physico).sum(axis=1).mean()

        # Per-feature contribution
        per_feat_maccs = np.abs(shap_maccs).mean()
        per_feat_physico = np.abs(shap_physico).mean()

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Total contribution pie
        axes[0, 0].pie([total_maccs, total_physico],
                       labels=['MACCS\n(167 features)', 'Physicochemical\n(9 features)'],
                       autopct='%1.1f%%', colors=['#9b59b6', '#2ecc71'],
                       explode=(0.02, 0.02), startangle=90)
        axes[0, 0].set_title('Total Feature Branch Contribution', fontsize=12, fontweight='bold')

        # 2. Per-feature contribution
        branches = ['MACCS\n(avg per feature)', 'Physicochemical\n(avg per feature)']
        per_feat_values = [per_feat_maccs, per_feat_physico]
        bars = axes[0, 1].bar(branches, per_feat_values, color=['#9b59b6', '#2ecc71'], width=0.5)
        axes[0, 1].set_ylabel('Mean |SHAP Value| per Feature', fontsize=11)
        axes[0, 1].set_title('Per-Feature Contribution', fontsize=12, fontweight='bold')
        for bar, val in zip(bars, per_feat_values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, val + 0.001,
                           f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')

        # 3. MACCS importance distribution
        maccs_importance = np.abs(shap_maccs).mean(axis=0)
        axes[1, 0].hist(maccs_importance, bins=30, color='#9b59b6', alpha=0.7, edgecolor='white')
        axes[1, 0].axvline(np.mean(maccs_importance), color='red', linestyle='--',
                          label=f'Mean: {np.mean(maccs_importance):.4f}')
        axes[1, 0].axvline(np.median(maccs_importance), color='orange', linestyle='--',
                          label=f'Median: {np.median(maccs_importance):.4f}')
        axes[1, 0].set_xlabel('Mean |SHAP Value|', fontsize=11)
        axes[1, 0].set_ylabel('Number of MACCS Keys', fontsize=11)
        axes[1, 0].set_title('MACCS Key Importance Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].legend()

        # 4. Physicochemical bar
        physico_importance = np.abs(shap_physico).mean(axis=0)
        sorted_idx = np.argsort(physico_importance)[::-1].astype(int)

        colors = plt.cm.Greens(np.linspace(0.3, 0.9, 9))
        bars = axes[1, 1].barh(range(9), physico_importance[sorted_idx], color=colors)
        axes[1, 1].set_yticks(range(9))
        axes[1, 1].set_yticklabels([PHYSICO_NAMES_SHORT[int(i)] for i in sorted_idx])
        axes[1, 1].set_xlabel('Mean |SHAP Value|', fontsize=11)
        axes[1, 1].set_title('Physicochemical Property Importance', fontsize=12, fontweight='bold')
        axes[1, 1].invert_yaxis()

        for bar, val in zip(bars, physico_importance[sorted_idx]):
            axes[1, 1].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                           f'{val:.4f}', va='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part1_global/1_2_branch_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part1_global/1_2_branch_comparison.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 1_2_branch_comparison.png/pdf")

    def _plot_1_3_beeswarm(self):
        """Beeswarm plot for top features"""
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_k = 20
        sorted_idx = np.argsort(mean_abs_shap)[-top_k:][::-1].astype(int)

        shap_subset = self.shap_values[:, sorted_idx]
        data_subset = self.explain_data[:, sorted_idx]
        names_subset = [self.feature_names[int(i)][:20] for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(12, 10))

        shap_obj = shap.Explanation(
            values=shap_subset,
            data=data_subset,
            feature_names=names_subset
        )

        shap.plots.beeswarm(shap_obj, show=False, max_display=top_k)
        plt.title('SHAP Value Distribution (Top 20 Features)', fontsize=13, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part1_global/1_3_beeswarm.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part1_global/1_3_beeswarm.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 1_3_beeswarm.png/pdf")

    def _plot_1_4_stability(self, n_bootstrap=50):
        """特征重要性稳定性分析（Bootstrap）"""
        n_samples = len(self.shap_values)
        n_features = self.shap_values.shape[1]

        # Bootstrap
        importance_samples = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            importance = np.abs(self.shap_values[idx]).mean(axis=0)
            importance_samples.append(importance)

        importance_samples = np.array(importance_samples)

        # Get top features based on mean
        mean_importance = importance_samples.mean(axis=0)
        top_k = 15
        sorted_idx = np.argsort(mean_importance)[-top_k:][::-1].astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(14, 8))

        # 1. Boxplot of top features
        data_for_box = [importance_samples[:, int(i)] for i in sorted_idx]
        bp = axes[0].boxplot(data_for_box, vert=False, patch_artist=True)

        colors = ['#9b59b6' if int(i) < 167 else '#2ecc71' for i in sorted_idx]
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        axes[0].set_yticks(range(1, top_k+1))
        axes[0].set_yticklabels([self.feature_names[int(i)][:20] for i in sorted_idx], fontsize=8)
        axes[0].set_xlabel('Mean |SHAP Value|', fontsize=11)
        axes[0].set_title(f'Feature Importance Stability\n({n_bootstrap} Bootstrap Iterations)',
                         fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()

        # 2. Rank stability
        ranks = np.zeros((n_bootstrap, n_features))
        for i, importance in enumerate(importance_samples):
            ranks[i] = stats.rankdata(-importance)

        mean_rank = ranks.mean(axis=0)
        std_rank = ranks.std(axis=0)

        # Top features by mean rank
        top_by_rank = np.argsort(mean_rank)[:top_k].astype(int)

        axes[1].errorbar(range(top_k), mean_rank[top_by_rank],
                        yerr=std_rank[top_by_rank], fmt='o', capsize=3,
                        color='#3498db', markersize=6)
        axes[1].set_xticks(range(top_k))
        axes[1].set_xticklabels([self.feature_names_short[int(i)] for i in top_by_rank],
                                rotation=45, ha='right', fontsize=8)
        axes[1].set_ylabel('Mean Rank (± std)', fontsize=11)
        axes[1].set_title('Feature Rank Stability', fontsize=12, fontweight='bold')
        axes[1].invert_yaxis()  # Lower rank = more important

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part1_global/1_4_stability.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part1_global/1_4_stability.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 1_4_stability.png/pdf")

    # ============================================================
    # PART 2: FEATURE INTERACTION ANALYSIS
    # ============================================================

    def plot_part2_interactions(self):
        """Part 2: 特征交互分析"""
        print("\n[Part 2: Feature Interaction Analysis]")

        # 2.1 Interaction heatmap
        self._plot_2_1_interaction_heatmap()

        # 2.2 Top interactions
        self._plot_2_2_top_interactions()

        # 2.3 Dependence plots
        self._plot_2_3_dependence_plots()

    def _plot_2_1_interaction_heatmap(self):
        """交互矩阵热图"""
        if self.analyzer.interaction_matrix is None:
            print("  ⚠ No interaction matrix available")
            return

        interaction_matrix = self.analyzer.interaction_matrix

        # Focus on top features
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_k = 20
        sorted_idx = np.argsort(mean_abs_shap)[-top_k:][::-1]

        # Subset matrix
        matrix_subset = interaction_matrix[np.ix_(sorted_idx, sorted_idx)]
        names_subset = [self.feature_names_short[int(i)] for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(12, 10))

        mask = np.triu(np.ones_like(matrix_subset, dtype=bool), k=1)
        sns.heatmap(matrix_subset, mask=mask, xticklabels=names_subset,
                   yticklabels=names_subset, cmap='RdBu_r', center=0,
                   annot=True, fmt='.2f', annot_kws={'size': 7},
                   ax=ax, vmin=-1, vmax=1)

        ax.set_title('SHAP Value Correlations (Top 20 Features)\n(Proxy for Feature Interactions)',
                    fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part2_interaction/2_1_interaction_heatmap.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part2_interaction/2_1_interaction_heatmap.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 2_1_interaction_heatmap.png/pdf")

    def _plot_2_2_top_interactions(self):
        """Top特征交互对"""
        if self.analyzer.interaction_matrix is None:
            return

        interaction_matrix = self.analyzer.interaction_matrix
        n_features = interaction_matrix.shape[0]

        # Find top interactions
        interactions = []
        for i in range(n_features):
            for j in range(i+1, n_features):
                interactions.append({
                    'feature1': i,
                    'feature2': j,
                    'correlation': interaction_matrix[i, j],
                    'abs_correlation': abs(interaction_matrix[i, j])
                })

        interactions = sorted(interactions, key=lambda x: x['abs_correlation'], reverse=True)
        top_k = 20
        top_interactions = interactions[:top_k]

        fig, axes = plt.subplots(1, 2, figsize=(14, 8))

        # Synergistic (positive correlation)
        synergistic = [x for x in top_interactions if x['correlation'] > 0][:10]
        if synergistic:
            labels = [f"{self.feature_names_short[x['feature1']]} ↔ {self.feature_names_short[x['feature2']]}"
                     for x in synergistic]
            values = [x['correlation'] for x in synergistic]

            axes[0].barh(range(len(synergistic)), values, color='#e74c3c', alpha=0.8)
            axes[0].set_yticks(range(len(synergistic)))
            axes[0].set_yticklabels(labels, fontsize=9)
            axes[0].set_xlabel('SHAP Correlation', fontsize=11)
            axes[0].set_title('Top Synergistic Interactions\n(Features contribute together)',
                             fontsize=11, fontweight='bold')
            axes[0].invert_yaxis()

        # Antagonistic (negative correlation)
        antagonistic = [x for x in top_interactions if x['correlation'] < 0][:10]
        if antagonistic:
            labels = [f"{self.feature_names_short[x['feature1']]} ↔ {self.feature_names_short[x['feature2']]}"
                     for x in antagonistic]
            values = [abs(x['correlation']) for x in antagonistic]

            axes[1].barh(range(len(antagonistic)), values, color='#3498db', alpha=0.8)
            axes[1].set_yticks(range(len(antagonistic)))
            axes[1].set_yticklabels(labels, fontsize=9)
            axes[1].set_xlabel('|SHAP Correlation|', fontsize=11)
            axes[1].set_title('Top Antagonistic Interactions\n(Features counteract each other)',
                             fontsize=11, fontweight='bold')
            axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part2_interaction/2_2_top_interactions.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part2_interaction/2_2_top_interactions.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 2_2_top_interactions.png/pdf")

    def _plot_2_3_dependence_plots(self):
        """特征依赖图"""
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_6 = np.argsort(mean_abs_shap)[-6:][::-1].astype(int)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, feat_idx in enumerate(top_6):
            ax = axes[idx]

            feat_values = self.explain_data[:, feat_idx]
            shap_vals = self.shap_values[:, feat_idx]

            # Find best interaction feature
            correlations = []
            for j in range(self.shap_values.shape[1]):
                if j != feat_idx:
                    corr = abs(np.corrcoef(shap_vals, self.explain_data[:, j])[0, 1])
                    correlations.append((j, corr))

            best_interaction = max(correlations, key=lambda x: x[1])[0]
            interaction_values = self.explain_data[:, best_interaction]

            scatter = ax.scatter(feat_values, shap_vals, c=interaction_values,
                               cmap='coolwarm', alpha=0.6, s=20)

            # Trend line
            z = np.polyfit(feat_values, shap_vals, 1)
            p = np.poly1d(z)
            x_line = np.linspace(feat_values.min(), feat_values.max(), 100)
            ax.plot(x_line, p(x_line), 'k--', alpha=0.5, linewidth=2)

            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
            ax.set_xlabel(self.feature_names_short[feat_idx], fontsize=10)
            ax.set_ylabel('SHAP Value', fontsize=10)
            ax.set_title(f'{self.feature_names_short[feat_idx]}\n(colored by {self.feature_names_short[best_interaction]})',
                        fontsize=10, fontweight='bold')

            # Correlation coefficient
            corr = np.corrcoef(feat_values, shap_vals)[0, 1]
            ax.text(0.05, 0.95, f'r={corr:.3f}', transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Feature Dependence Plots (Top 6 Features)', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part2_interaction/2_3_dependence_plots.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part2_interaction/2_3_dependence_plots.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 2_3_dependence_plots.png/pdf")

    # ============================================================
    # PART 3: LOCAL EXPLANATIONS
    # ============================================================

    def plot_part3_local(self):
        """Part 3: 局部解释"""
        print("\n[Part 3: Local Explanations]")

        # 3.1 Representative molecules
        self._plot_3_1_representative_molecules()

        # 3.2 Waterfall plots
        self._plot_3_2_waterfall_plots()

        # 3.3 SHAP profiles by confidence
        self._plot_3_3_confidence_profiles()

    def _plot_3_1_representative_molecules(self):
        """代表性分子解释"""
        categories = self.analyzer.get_prediction_categories()
        probs = self.analyzer.probabilities[:, 1]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        samples = [
            ('High-Conf Toxic (TP)', categories['TP'], True),
            ('High-Conf Non-toxic (TN)', categories['TN'], False),
            ('False Positive', categories['FP'], None),
            ('False Negative', categories['FN'], None),
            ('Borderline Toxic', categories['TP'] + categories['FN'], 'border'),
            ('Borderline Non-toxic', categories['TN'] + categories['FP'], 'border'),
        ]

        for idx, (title, sample_indices, conf_type) in enumerate(samples):
            ax = axes[idx]

            if not sample_indices:
                ax.text(0.5, 0.5, 'No samples', ha='center', va='center', fontsize=12)
                ax.set_title(title, fontsize=11, fontweight='bold')
                continue

            # Select sample based on type
            if conf_type == True:  # High confidence positive
                sample_idx = sample_indices[np.argmax(probs[sample_indices])]
            elif conf_type == False:  # High confidence negative
                sample_idx = sample_indices[np.argmin(probs[sample_indices])]
            elif conf_type == 'border':  # Borderline
                diffs = np.abs(probs[sample_indices] - 0.5)
                sample_idx = sample_indices[np.argmin(diffs)]
            else:  # Error cases - just pick first
                sample_idx = sample_indices[0]

            # Get SHAP values for this sample
            shap_vals = self.shap_values[sample_idx]
            sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:10]

            colors = ['#e74c3c' if v > 0 else '#3498db' for v in shap_vals[sorted_idx]]
            bars = ax.barh(range(10), shap_vals[sorted_idx], color=colors)

            ax.set_yticks(range(10))
            ax.set_yticklabels([self.feature_names_short[int(i)] for i in sorted_idx], fontsize=8)
            ax.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
            ax.set_xlabel('SHAP Value', fontsize=10)

            true_label = 'Toxic' if self.explain_labels[sample_idx] == 1 else 'Non-toxic'
            pred_prob = probs[sample_idx]
            ax.set_title(f'{title}\nTrue: {true_label} | P(Toxic): {pred_prob:.3f}',
                        fontsize=10, fontweight='bold')
            ax.invert_yaxis()

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part3_local/3_1_representative_molecules.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part3_local/3_1_representative_molecules.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 3_1_representative_molecules.png/pdf")

    def _plot_3_2_waterfall_plots(self):
        """Waterfall plots for selected samples"""
        probs = self.analyzer.probabilities[:, 1]

        # Select diverse samples
        samples_idx = [
            np.argmax(probs),  # Highest prob
            np.argmin(probs),  # Lowest prob
            np.argmin(np.abs(probs - 0.5)),  # Most uncertain
        ]

        fig, axes = plt.subplots(1, 3, figsize=(18, 8))

        titles = ['Highest Toxicity Probability', 'Lowest Toxicity Probability', 'Most Uncertain']

        for idx, (sample_idx, title) in enumerate(zip(samples_idx, titles)):
            ax = axes[idx]

            shap_vals = self.shap_values[sample_idx]
            sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:12]

            # Waterfall-style visualization
            cumsum = np.cumsum(shap_vals[sorted_idx])

            # Base value (expected value)
            base_value = 0  # Approximate

            for i, (feat_idx, shap_val) in enumerate(zip(sorted_idx, shap_vals[sorted_idx])):
                start = cumsum[i-1] if i > 0 else base_value
                color = '#e74c3c' if shap_val > 0 else '#3498db'
                ax.barh(i, shap_val, left=start - shap_val, color=color, alpha=0.8)

            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels([self.feature_names_short[int(i)] for i in sorted_idx], fontsize=8)
            ax.set_xlabel('SHAP Value Contribution', fontsize=10)

            pred_prob = probs[sample_idx]
            true_label = 'Toxic' if self.explain_labels[sample_idx] == 1 else 'Non-toxic'
            ax.set_title(f'{title}\nP(Toxic)={pred_prob:.3f} | True: {true_label}',
                        fontsize=10, fontweight='bold')
            ax.invert_yaxis()

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part3_local/3_2_waterfall_plots.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part3_local/3_2_waterfall_plots.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 3_2_waterfall_plots.png/pdf")

    def _plot_3_3_confidence_profiles(self):
        """按置信度分组的SHAP分布"""
        probs = self.analyzer.probabilities[:, 1]

        # Define confidence groups
        groups = {
            'Very Low (0-0.2)': (probs >= 0) & (probs < 0.2),
            'Low (0.2-0.4)': (probs >= 0.2) & (probs < 0.4),
            'Medium (0.4-0.6)': (probs >= 0.4) & (probs < 0.6),
            'High (0.6-0.8)': (probs >= 0.6) & (probs < 0.8),
            'Very High (0.8-1.0)': (probs >= 0.8) & (probs <= 1.0),
        }

        # Get top features
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_8 = np.argsort(mean_abs_shap)[-8:][::-1].astype(int)

        fig, axes = plt.subplots(2, 4, figsize=(16, 10))
        axes = axes.flatten()

        for idx, feat_idx in enumerate(top_8):
            ax = axes[idx]

            data_for_box = []
            labels = []

            for group_name, mask in groups.items():
                if mask.sum() > 0:
                    data_for_box.append(self.shap_values[mask, feat_idx])
                    labels.append(group_name.split()[0])  # Just first word

            bp = ax.boxplot(data_for_box, patch_artist=True)

            colors = plt.cm.RdYlGn(np.linspace(0, 1, len(data_for_box)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_ylabel('SHAP Value', fontsize=9)
            ax.set_title(self.feature_names_short[feat_idx], fontsize=10, fontweight='bold')

        plt.suptitle('SHAP Values by Prediction Confidence (Top 8 Features)',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part3_local/3_3_confidence_profiles.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part3_local/3_3_confidence_profiles.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 3_3_confidence_profiles.png/pdf")

    # ============================================================
    # PART 4: ERROR ANALYSIS
    # ============================================================

    def plot_part4_errors(self):
        """Part 4: 预测错误分析"""
        print("\n[Part 4: Prediction Error Analysis]")

        self._plot_4_1_error_comparison()
        self._plot_4_2_error_features()

    def _plot_4_1_error_comparison(self):
        """正确 vs 错误预测对比"""
        categories = self.analyzer.get_prediction_categories()

        correct_idx = categories['TP'] + categories['TN']
        wrong_idx = categories['FP'] + categories['FN']

        if not correct_idx or not wrong_idx:
            print("  ⚠ Not enough samples for error analysis")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Mean |SHAP| comparison
        correct_shap = np.abs(self.shap_values[correct_idx]).mean(axis=0)
        wrong_shap = np.abs(self.shap_values[wrong_idx]).mean(axis=0)

        # Top features by difference
        diff = wrong_shap - correct_shap
        top_diff = np.argsort(np.abs(diff))[-15:][::-1]

        x = np.arange(len(top_diff))
        width = 0.35

        axes[0, 0].bar(x - width/2, correct_shap[top_diff], width, label='Correct', color='#2ecc71', alpha=0.8)
        axes[0, 0].bar(x + width/2, wrong_shap[top_diff], width, label='Wrong', color='#e74c3c', alpha=0.8)
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels([self.feature_names_short[int(i)] for i in top_diff], rotation=45, ha='right', fontsize=8)
        axes[0, 0].set_ylabel('Mean |SHAP Value|', fontsize=10)
        axes[0, 0].set_title('Feature Importance: Correct vs Wrong Predictions', fontsize=11, fontweight='bold')
        axes[0, 0].legend()

        # 2. Total SHAP magnitude
        correct_total = np.abs(self.shap_values[correct_idx]).sum(axis=1)
        wrong_total = np.abs(self.shap_values[wrong_idx]).sum(axis=1)

        axes[0, 1].boxplot([correct_total, wrong_total], labels=['Correct', 'Wrong'], patch_artist=True)
        axes[0, 1].set_ylabel('Total |SHAP| per Sample', fontsize=10)
        axes[0, 1].set_title('SHAP Magnitude Distribution', fontsize=11, fontweight='bold')

        # Significance test
        stat, pval = stats.mannwhitneyu(correct_total, wrong_total)
        axes[0, 1].text(0.5, 0.95, f'Mann-Whitney p={pval:.4f}', transform=axes[0, 1].transAxes,
                       ha='center', fontsize=10)

        # 3. FP vs FN comparison
        if categories['FP'] and categories['FN']:
            fp_shap = np.abs(self.shap_values[categories['FP']]).mean(axis=0)
            fn_shap = np.abs(self.shap_values[categories['FN']]).mean(axis=0)

            diff_fp_fn = fp_shap - fn_shap
            top_diff_fp_fn = np.argsort(np.abs(diff_fp_fn))[-15:][::-1]

            x2 = np.arange(len(top_diff_fp_fn))
            axes[1, 0].bar(x2 - width/2, fp_shap[top_diff_fp_fn], width, label='False Positive', color='#e67e22', alpha=0.8)
            axes[1, 0].bar(x2 + width/2, fn_shap[top_diff_fp_fn], width, label='False Negative', color='#9b59b6', alpha=0.8)
            axes[1, 0].set_xticks(x2)
            axes[1, 0].set_xticklabels([self.feature_names_short[int(i)] for i in top_diff_fp_fn], rotation=45, ha='right', fontsize=8)
            axes[1, 0].set_ylabel('Mean |SHAP Value|', fontsize=10)
            axes[1, 0].set_title('False Positive vs False Negative', fontsize=11, fontweight='bold')
            axes[1, 0].legend()

        # 4. Error confusion analysis
        accuracy = len(correct_idx) / (len(correct_idx) + len(wrong_idx))
        cm = np.array([[len(categories['TN']), len(categories['FP'])],
                       [len(categories['FN']), len(categories['TP'])]])

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                   xticklabels=['Pred: Non-toxic', 'Pred: Toxic'],
                   yticklabels=['True: Non-toxic', 'True: Toxic'])
        axes[1, 1].set_title(f'Confusion Matrix (Accuracy: {accuracy:.2%})', fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part4_errors/4_1_error_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part4_errors/4_1_error_comparison.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 4_1_error_comparison.png/pdf")

    def _plot_4_2_error_features(self):
        """错误预测的特征分析"""
        categories = self.analyzer.get_prediction_categories()

        if not categories['FP'] or not categories['FN']:
            print("  ⚠ Not enough error samples")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 8))

        # False Positives - why predicted toxic but actually not?
        fp_shap = self.shap_values[categories['FP']].mean(axis=0)
        fp_sorted = np.argsort(fp_shap)[-10:][::-1].astype(int)  # Features pushing toward toxic

        colors_fp = ['#e74c3c' if v > 0 else '#3498db' for v in fp_shap[fp_sorted]]
        axes[0].barh(range(10), fp_shap[fp_sorted], color=colors_fp)
        axes[0].set_yticks(range(10))
        axes[0].set_yticklabels([self.feature_names[int(i)][:25] for i in fp_sorted], fontsize=8)
        axes[0].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        axes[0].set_xlabel('Mean SHAP Value', fontsize=10)
        axes[0].set_title(f'False Positives (n={len(categories["FP"])})\nFeatures Causing Over-prediction',
                         fontsize=11, fontweight='bold')
        axes[0].invert_yaxis()

        # False Negatives - why predicted non-toxic but actually toxic?
        fn_shap = self.shap_values[categories['FN']].mean(axis=0)
        fn_sorted = np.argsort(fn_shap)[:10].astype(int)  # Features pushing away from toxic

        colors_fn = ['#e74c3c' if v > 0 else '#3498db' for v in fn_shap[fn_sorted]]
        axes[1].barh(range(10), fn_shap[fn_sorted], color=colors_fn)
        axes[1].set_yticks(range(10))
        axes[1].set_yticklabels([self.feature_names[int(i)][:25] for i in fn_sorted], fontsize=8)
        axes[1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Mean SHAP Value', fontsize=10)
        axes[1].set_title(f'False Negatives (n={len(categories["FN"])})\nFeatures Causing Under-prediction',
                         fontsize=11, fontweight='bold')
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part4_errors/4_2_error_features.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part4_errors/4_2_error_features.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 4_2_error_features.png/pdf")

    # ============================================================
    # PART 5: MACCS DEEP ANALYSIS
    # ============================================================

    def plot_part5_maccs(self):
        """Part 5: MACCS深度分析"""
        print("\n[Part 5: MACCS Substructure Analysis]")

        self._plot_5_1_maccs_importance()
        self._plot_5_2_toxic_protective()
        self._plot_5_3_maccs_cooccurrence()

    def _plot_5_1_maccs_importance(self):
        """MACCS重要性排名"""
        shap_maccs = self.shap_values[:, :167]
        mean_abs_shap = np.abs(shap_maccs).mean(axis=0)

        top_k = 25
        sorted_idx = np.argsort(mean_abs_shap)[-top_k:][::-1]

        fig, ax = plt.subplots(figsize=(12, 12))

        names = []
        for i in sorted_idx:
            desc = MACCS_KEYS_DESCRIPTIONS.get(int(i), f'Key{i}')
            names.append(f"{i}: {desc[:25]}")

        colors = plt.cm.Reds(np.linspace(0.3, 0.9, top_k))
        bars = ax.barh(range(top_k), mean_abs_shap[sorted_idx], color=colors)

        ax.set_yticks(range(top_k))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel('Mean |SHAP Value|', fontsize=11)
        ax.set_title(f'Top {top_k} Most Important MACCS Substructure Keys\nfor Hepatotoxicity Prediction',
                    fontsize=13, fontweight='bold')
        ax.invert_yaxis()

        for bar, val in zip(bars, mean_abs_shap[sorted_idx]):
            ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=8)

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part5_maccs/5_1_maccs_importance.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part5_maccs/5_1_maccs_importance.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 5_1_maccs_importance.png/pdf")

    def _plot_5_2_toxic_protective(self):
        """毒性vs保护性子结构"""
        shap_maccs = self.shap_values[:, :167]
        mean_shap = shap_maccs.mean(axis=0)

        # Separate toxic (positive) and protective (negative)
        toxic_idx = np.argsort(mean_shap)[-15:][::-1].astype(int)
        protective_idx = np.argsort(mean_shap)[:15].astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(16, 10))

        # Toxic substructures
        toxic_names = [f"{i}: {MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Key')[:20]}" for i in toxic_idx]
        toxic_vals = mean_shap[toxic_idx]

        axes[0].barh(range(15), toxic_vals, color='#e74c3c', alpha=0.8)
        axes[0].set_yticks(range(15))
        axes[0].set_yticklabels(toxic_names, fontsize=9)
        axes[0].set_xlabel('Mean SHAP Value', fontsize=11)
        axes[0].set_title('TOXIC Substructures\n(Positive SHAP → Increase Hepatotoxicity Risk)',
                         fontsize=12, fontweight='bold', color='#c0392b')
        axes[0].invert_yaxis()

        for i, val in enumerate(toxic_vals):
            axes[0].text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=8)

        # Protective substructures
        protective_names = [f"{i}: {MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Key')[:20]}" for i in protective_idx]
        protective_vals = mean_shap[protective_idx]

        axes[1].barh(range(15), np.abs(protective_vals), color='#27ae60', alpha=0.8)
        axes[1].set_yticks(range(15))
        axes[1].set_yticklabels(protective_names, fontsize=9)
        axes[1].set_xlabel('|Mean SHAP Value|', fontsize=11)
        axes[1].set_title('PROTECTIVE Substructures\n(Negative SHAP → Decrease Hepatotoxicity Risk)',
                         fontsize=12, fontweight='bold', color='#27ae60')
        axes[1].invert_yaxis()

        for i, val in enumerate(np.abs(protective_vals)):
            axes[1].text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=8)

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part5_maccs/5_2_toxic_protective.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part5_maccs/5_2_toxic_protective.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 5_2_toxic_protective.png/pdf")

    def _plot_5_3_maccs_cooccurrence(self):
        """MACCS共现分析"""
        maccs_data = self.explain_data[:, :167]
        shap_maccs = self.shap_values[:, :167]

        # Get top important keys
        mean_abs_shap = np.abs(shap_maccs).mean(axis=0)
        top_k = 15
        top_idx = np.argsort(mean_abs_shap)[-top_k:][::-1]

        # Co-occurrence matrix (when both keys are present)
        cooccur = np.zeros((top_k, top_k))
        for i, idx_i in enumerate(top_idx):
            for j, idx_j in enumerate(top_idx):
                if i != j:
                    both_present = (maccs_data[:, idx_i] == 1) & (maccs_data[:, idx_j] == 1)
                    cooccur[i, j] = both_present.mean()

        fig, ax = plt.subplots(figsize=(12, 10))

        names = [f"{i}: {MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Key')[:12]}" for i in top_idx]

        mask = np.eye(top_k, dtype=bool)
        sns.heatmap(cooccur, mask=mask, xticklabels=names, yticklabels=names,
                   cmap='YlOrRd', annot=True, fmt='.2f', annot_kws={'size': 7},
                   ax=ax)

        ax.set_title('MACCS Key Co-occurrence Matrix\n(Top 15 Most Important Keys)',
                    fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part5_maccs/5_3_maccs_cooccurrence.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part5_maccs/5_3_maccs_cooccurrence.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 5_3_maccs_cooccurrence.png/pdf")

    # ============================================================
    # PART 6: PHYSICOCHEMICAL DEEP ANALYSIS
    # ============================================================

    def plot_part6_physico(self):
        """Part 6: 理化属性深度分析"""
        print("\n[Part 6: Physicochemical Properties Analysis]")

        self._plot_6_1_physico_comprehensive()
        self._plot_6_2_nonlinear_effects()
        self._plot_6_3_property_thresholds()

    def _plot_6_1_physico_comprehensive(self):
        """理化属性综合分析"""
        shap_physico = self.shap_values[:, 167:]
        physico_data = self.explain_data[:, 167:]

        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()

        for idx in range(9):
            ax = axes[idx]

            feat_vals = physico_data[:, idx]
            shap_vals = shap_physico[:, idx]

            # Scatter with color by label
            scatter = ax.scatter(feat_vals, shap_vals,
                               c=self.explain_labels, cmap='coolwarm',
                               alpha=0.5, s=20)

            # Trend lines for each class
            for label, color, name in [(0, '#3498db', 'Non-toxic'), (1, '#e74c3c', 'Toxic')]:
                mask = self.explain_labels == label
                if mask.sum() > 5:
                    z = np.polyfit(feat_vals[mask], shap_vals[mask], 2)
                    p = np.poly1d(z)
                    x_line = np.linspace(feat_vals.min(), feat_vals.max(), 100)
                    ax.plot(x_line, p(x_line), color=color, linestyle='--',
                           linewidth=2, alpha=0.8, label=name)

            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
            ax.set_xlabel(f'{PHYSICO_NAMES_SHORT[idx]} (normalized)', fontsize=10)
            ax.set_ylabel('SHAP Value', fontsize=10)
            ax.set_title(PHYSICO_NAMES[idx], fontsize=11, fontweight='bold')
            ax.legend(fontsize=8)

            # Correlation
            corr = np.corrcoef(feat_vals, shap_vals)[0, 1]
            ax.text(0.05, 0.95, f'r={corr:.3f}', transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Physicochemical Properties: Detailed SHAP Analysis',
                    fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part6_physico/6_1_physico_comprehensive.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part6_physico/6_1_physico_comprehensive.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 6_1_physico_comprehensive.png/pdf")

    def _plot_6_2_nonlinear_effects(self):
        """非线性效应检测"""
        shap_physico = self.shap_values[:, 167:]
        physico_data = self.explain_data[:, 167:]

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()

        for idx in range(9):
            ax = axes[idx]

            feat_vals = physico_data[:, idx]
            shap_vals = shap_physico[:, idx]

            # Binned analysis
            n_bins = 10
            bins = np.percentile(feat_vals, np.linspace(0, 100, n_bins+1))
            bin_indices = np.digitize(feat_vals, bins) - 1
            bin_indices = np.clip(bin_indices, 0, n_bins-1)

            bin_means = []
            bin_stds = []
            bin_centers = []

            for b in range(n_bins):
                mask = bin_indices == b
                if mask.sum() > 3:
                    bin_means.append(shap_vals[mask].mean())
                    bin_stds.append(shap_vals[mask].std())
                    bin_centers.append(feat_vals[mask].mean())

            ax.errorbar(bin_centers, bin_means, yerr=bin_stds,
                       fmt='o-', capsize=3, color='#3498db', markersize=6)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel(f'{PHYSICO_NAMES_SHORT[idx]}', fontsize=10)
            ax.set_ylabel('Mean SHAP (± std)', fontsize=10)
            ax.set_title(PHYSICO_NAMES[idx], fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)

        plt.suptitle('Non-linear Effects: Binned SHAP Analysis',
                    fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part6_physico/6_2_nonlinear_effects.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part6_physico/6_2_nonlinear_effects.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 6_2_nonlinear_effects.png/pdf")

    def _plot_6_3_property_thresholds(self):
        """属性阈值效应"""
        shap_physico = self.shap_values[:, 167:]

        # Use raw physicochemical values if available
        if self.analyzer.physico_raw is not None:
            physico_raw = self.analyzer.physico_raw[self.analyzer.explain_idx]
        else:
            physico_raw = self.explain_data[:, 167:]

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()

        for idx in range(9):
            ax = axes[idx]

            feat_vals = physico_raw[:, idx]
            shap_vals = shap_physico[:, idx]

            # Define thresholds based on percentiles
            q25, q50, q75 = np.percentile(feat_vals, [25, 50, 75])

            groups = {
                f'Low (<{q25:.1f})': feat_vals < q25,
                f'Med-Low ({q25:.1f}-{q50:.1f})': (feat_vals >= q25) & (feat_vals < q50),
                f'Med-High ({q50:.1f}-{q75:.1f})': (feat_vals >= q50) & (feat_vals < q75),
                f'High (>{q75:.1f})': feat_vals >= q75
            }

            positions = []
            data = []
            labels = []

            for i, (label, mask) in enumerate(groups.items()):
                if mask.sum() > 3:
                    positions.append(i)
                    data.append(shap_vals[mask])
                    labels.append(label.split('(')[0].strip())

            bp = ax.boxplot(data, positions=positions, patch_artist=True)

            colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
            for patch, color in zip(bp['boxes'], colors[:len(data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylabel('SHAP Value', fontsize=9)
            ax.set_title(PHYSICO_NAMES_SHORT[idx], fontsize=10, fontweight='bold')

        plt.suptitle('Property Threshold Effects on SHAP Values',
                    fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part6_physico/6_3_property_thresholds.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part6_physico/6_3_property_thresholds.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 6_3_property_thresholds.png/pdf")

    # ============================================================
    # PART 7: CLUSTER ANALYSIS
    # ============================================================

    def plot_part7_clusters(self, n_clusters=5):
        """Part 7: 聚类分析"""
        print("\n[Part 7: Cluster Analysis]")

        self._plot_7_1_shap_clusters(n_clusters)
        self._plot_7_2_cluster_profiles(n_clusters)

    def _plot_7_1_shap_clusters(self, n_clusters):
        """基于SHAP值的聚类"""
        # Reduce dimensionality for visualization
        pca = PCA(n_components=min(50, self.shap_values.shape[1]))
        shap_pca = pca.fit_transform(self.shap_values)

        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=Config.SEED, n_init=10)
        clusters = kmeans.fit_predict(shap_pca)

        # t-SNE for visualization
        tsne = TSNE(n_components=2, random_state=Config.SEED, perplexity=30)
        shap_2d = tsne.fit_transform(shap_pca)

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # 1. Colored by cluster
        scatter1 = axes[0].scatter(shap_2d[:, 0], shap_2d[:, 1],
                                  c=clusters, cmap='Set1', alpha=0.6, s=30)
        axes[0].set_xlabel('t-SNE 1', fontsize=11)
        axes[0].set_ylabel('t-SNE 2', fontsize=11)
        axes[0].set_title('SHAP-based Molecule Clusters', fontsize=12, fontweight='bold')

        # Add cluster labels
        for i in range(n_clusters):
            mask = clusters == i
            center = shap_2d[mask].mean(axis=0)
            axes[0].annotate(f'C{i}', center, fontsize=14, fontweight='bold',
                           ha='center', va='center',
                           bbox=dict(boxstyle='circle', facecolor='white', alpha=0.8))

        plt.colorbar(scatter1, ax=axes[0], label='Cluster')

        # 2. Colored by true label
        scatter2 = axes[1].scatter(shap_2d[:, 0], shap_2d[:, 1],
                                  c=self.explain_labels, cmap='coolwarm', alpha=0.6, s=30)
        axes[1].set_xlabel('t-SNE 1', fontsize=11)
        axes[1].set_ylabel('t-SNE 2', fontsize=11)
        axes[1].set_title('True Labels (Same t-SNE)', fontsize=12, fontweight='bold')

        cbar = plt.colorbar(scatter2, ax=axes[1])
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(['Non-toxic', 'Toxic'])

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part7_clusters/7_1_shap_clusters.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part7_clusters/7_1_shap_clusters.pdf', bbox_inches='tight')
        plt.close()

        # Store clusters for further analysis
        self.clusters = clusters
        print("  ✓ 7_1_shap_clusters.png/pdf")

    def _plot_7_2_cluster_profiles(self, n_clusters):
        """聚类特征画像"""
        if not hasattr(self, 'clusters'):
            return

        # Get top features
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_10 = np.argsort(mean_abs_shap)[-10:][::-1].astype(int)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        for cluster_id in range(min(n_clusters, 6)):
            ax = axes[cluster_id]
            mask = self.clusters == cluster_id

            if mask.sum() == 0:
                continue

            cluster_shap = self.shap_values[mask][:, top_10].mean(axis=0)

            colors = ['#e74c3c' if v > 0 else '#3498db' for v in cluster_shap]
            bars = ax.barh(range(10), cluster_shap, color=colors)

            ax.set_yticks(range(10))
            ax.set_yticklabels([self.feature_names_short[int(i)] for i in top_10], fontsize=9)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel('Mean SHAP Value', fontsize=10)

            # Cluster statistics
            n_samples = mask.sum()
            toxic_ratio = self.explain_labels[mask].mean()
            ax.set_title(f'Cluster {cluster_id} (n={n_samples}, {toxic_ratio:.0%} toxic)',
                        fontsize=11, fontweight='bold')
            ax.invert_yaxis()

        plt.suptitle('Cluster SHAP Profiles (Top 10 Features)', fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part7_clusters/7_2_cluster_profiles.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part7_clusters/7_2_cluster_profiles.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 7_2_cluster_profiles.png/pdf")

    # ============================================================
    # PART 8: COMPARATIVE ANALYSIS
    # ============================================================

    def plot_part8_comparative(self):
        """Part 8: 对比分析"""
        print("\n[Part 8: Comparative Analysis]")

        self._plot_8_1_class_comparison()
        self._plot_8_2_feature_directions()

    def _plot_8_1_class_comparison(self):
        """毒性 vs 非毒性对比"""
        toxic_mask = self.explain_labels == 1
        nontoxic_mask = self.explain_labels == 0

        toxic_shap = self.shap_values[toxic_mask].mean(axis=0)
        nontoxic_shap = self.shap_values[nontoxic_mask].mean(axis=0)

        # Get most discriminative features
        diff = toxic_shap - nontoxic_shap
        top_diff_idx = np.argsort(np.abs(diff))[-20:][::-1]

        fig, axes = plt.subplots(1, 2, figsize=(16, 10))

        # 1. Side-by-side comparison
        x = np.arange(20)
        width = 0.35

        axes[0].barh(x - width/2, toxic_shap[top_diff_idx], width,
                    label='Toxic', color='#e74c3c', alpha=0.8)
        axes[0].barh(x + width/2, nontoxic_shap[top_diff_idx], width,
                    label='Non-toxic', color='#3498db', alpha=0.8)

        axes[0].set_yticks(x)
        axes[0].set_yticklabels([self.feature_names[int(i)][:22] for i in top_diff_idx], fontsize=8)
        axes[0].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        axes[0].set_xlabel('Mean SHAP Value', fontsize=11)
        axes[0].set_title('SHAP Values: Toxic vs Non-toxic', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].invert_yaxis()

        # 2. Difference plot
        colors = ['#e74c3c' if d > 0 else '#3498db' for d in diff[top_diff_idx]]
        axes[1].barh(range(20), diff[top_diff_idx], color=colors)
        axes[1].set_yticks(range(20))
        axes[1].set_yticklabels([self.feature_names[int(i)][:22] for i in top_diff_idx], fontsize=8)
        axes[1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('ΔSHAP (Toxic - Non-toxic)', fontsize=11)
        axes[1].set_title('Most Discriminative Features', fontsize=12, fontweight='bold')
        axes[1].invert_yaxis()

        # Add annotations
        axes[1].text(0.02, 0.98, 'Red → More important for Toxic\nBlue → More important for Non-toxic',
                    transform=axes[1].transAxes, fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part8_comparative/8_1_class_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part8_comparative/8_1_class_comparison.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 8_1_class_comparison.png/pdf")

    def _plot_8_2_feature_directions(self):
        """特征效应方向分析"""
        # Calculate direction proportions
        pos_ratio = (self.shap_values > 0).mean(axis=0)

        # Sort by importance
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        top_20 = np.argsort(mean_abs_shap)[-20:][::-1].astype(int)

        fig, ax = plt.subplots(figsize=(12, 10))

        # Stacked bar
        pos_vals = pos_ratio[top_20]
        neg_vals = 1 - pos_ratio[top_20]

        ax.barh(range(20), pos_vals, color='#e74c3c', alpha=0.8, label='Positive (→ Toxic)')
        ax.barh(range(20), -neg_vals, color='#3498db', alpha=0.8, label='Negative (→ Non-toxic)')

        ax.axvline(x=0, color='black', linewidth=1)
        ax.set_yticks(range(20))
        ax.set_yticklabels([self.feature_names[int(i)][:25] for i in top_20], fontsize=9)
        ax.set_xlabel('Proportion of Samples', fontsize=11)
        ax.set_title('Feature Effect Direction (Top 20 Features)', fontsize=13, fontweight='bold')
        ax.set_xlim(-1, 1)
        ax.legend(loc='lower right')
        ax.invert_yaxis()

        # Add percentage labels
        for i, idx in enumerate(top_20):
            ax.text(pos_ratio[idx]/2, i, f'{pos_ratio[idx]:.0%}',
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')
            ax.text(-neg_vals[i]/2, i, f'{neg_vals[i]:.0%}',
                   ha='center', va='center', fontsize=8, color='white', fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part8_comparative/8_2_feature_directions.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part8_comparative/8_2_feature_directions.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 8_2_feature_directions.png/pdf")

    # ============================================================
    # PART 9: PUBLICATION-READY FIGURES
    # ============================================================

    def plot_part9_publication(self):
        """Part 9: 出版质量图表"""
        print("\n[Part 9: Publication-Ready Figures]")

        self._plot_9_1_main_figure()
        self._plot_9_2_supplementary_summary()

    def _plot_9_1_main_figure(self):
        """论文主图（综合8个子图）"""
        fig = plt.figure(figsize=(18, 20))
        gs = GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)

        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)

        # A: Top 15 Feature Importance
        ax_a = fig.add_subplot(gs[0, 0])
        top_15 = np.argsort(mean_abs_shap)[-15:][::-1].astype(int)
        colors = ['#9b59b6' if int(i) < 167 else '#2ecc71' for i in top_15]
        ax_a.barh(range(15), mean_abs_shap[top_15], color=colors)
        ax_a.set_yticks(range(15))
        ax_a.set_yticklabels([self.feature_names_short[int(i)] for i in top_15], fontsize=8)
        ax_a.set_xlabel('Mean |SHAP|', fontsize=10)
        ax_a.set_title('A) Top 15 Feature Importance', fontsize=11, fontweight='bold')
        ax_a.invert_yaxis()

        # Legend for A
        legend_elements = [Patch(facecolor='#9b59b6', label='MACCS'),
                          Patch(facecolor='#2ecc71', label='Physico')]
        ax_a.legend(handles=legend_elements, loc='lower right', fontsize=8)

        # B: Branch Contribution Pie
        ax_b = fig.add_subplot(gs[0, 1])
        shap_maccs = np.abs(self.shap_values[:, :167]).sum(axis=1).mean()
        shap_physico = np.abs(self.shap_values[:, 167:]).sum(axis=1).mean()
        ax_b.pie([shap_maccs, shap_physico], labels=['MACCS', 'Physico'],
                autopct='%1.1f%%', colors=['#9b59b6', '#2ecc71'], explode=(0.02, 0.02))
        ax_b.set_title('B) Feature Branch Contribution', fontsize=11, fontweight='bold')

        # C: Beeswarm for top features
        ax_c = fig.add_subplot(gs[0, 2])
        top_8 = np.argsort(mean_abs_shap)[-8:][::-1].astype(int)

        for i, feat_idx in enumerate(top_8):
            y_vals = np.random.normal(i, 0.15, len(self.shap_values))
            colors_scatter = plt.cm.coolwarm((self.explain_data[:, feat_idx] -
                                              self.explain_data[:, feat_idx].min()) /
                                             (self.explain_data[:, feat_idx].max() -
                                              self.explain_data[:, feat_idx].min() + 1e-8))
            ax_c.scatter(self.shap_values[:, feat_idx], y_vals, c=colors_scatter, alpha=0.4, s=8)

        ax_c.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax_c.set_yticks(range(8))
        ax_c.set_yticklabels([self.feature_names_short[int(i)] for i in top_8], fontsize=8)
        ax_c.set_xlabel('SHAP Value', fontsize=10)
        ax_c.set_title('C) SHAP Distribution (Top 8)', fontsize=11, fontweight='bold')
        ax_c.invert_yaxis()

        # D: MACCS Importance
        ax_d = fig.add_subplot(gs[1, 0])
        shap_maccs_only = self.shap_values[:, :167]
        maccs_importance = np.abs(shap_maccs_only).mean(axis=0)
        top_maccs = np.argsort(maccs_importance)[-10:][::-1].astype(int)

        names = [f"{i}: {MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Key')[:15]}" for i in top_maccs]
        ax_d.barh(range(10), maccs_importance[top_maccs], color='#9b59b6', alpha=0.8)
        ax_d.set_yticks(range(10))
        ax_d.set_yticklabels(names, fontsize=7)
        ax_d.set_xlabel('Mean |SHAP|', fontsize=10)
        ax_d.set_title('D) Top 10 MACCS Keys', fontsize=11, fontweight='bold')
        ax_d.invert_yaxis()

        # E: Physicochemical Importance
        ax_e = fig.add_subplot(gs[1, 1])
        shap_physico_only = self.shap_values[:, 167:]
        physico_importance = np.abs(shap_physico_only).mean(axis=0)
        sorted_physico = np.argsort(physico_importance)[::-1].astype(int)

        ax_e.barh(range(9), physico_importance[sorted_physico], color='#2ecc71', alpha=0.8)
        ax_e.set_yticks(range(9))
        ax_e.set_yticklabels([PHYSICO_NAMES_SHORT[int(i)] for i in sorted_physico], fontsize=9)
        ax_e.set_xlabel('Mean |SHAP|', fontsize=10)
        ax_e.set_title('E) Physicochemical Properties', fontsize=11, fontweight='bold')
        ax_e.invert_yaxis()

        # F: Toxic vs Protective Substructures
        ax_f = fig.add_subplot(gs[1, 2])
        mean_shap_maccs = shap_maccs_only.mean(axis=0)
        toxic_keys = np.argsort(mean_shap_maccs)[-5:][::-1].astype(int)
        protective_keys = np.argsort(mean_shap_maccs)[:5].astype(int)

        all_keys = list(toxic_keys) + list(protective_keys)
        all_vals = list(mean_shap_maccs[toxic_keys]) + list(mean_shap_maccs[protective_keys])
        colors = ['#e74c3c']*5 + ['#3498db']*5

        ax_f.barh(range(10), all_vals, color=colors)
        ax_f.set_yticks(range(10))
        ax_f.set_yticklabels([f"{i}: {MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Key')[:12]}" for i in all_keys], fontsize=7)
        ax_f.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax_f.set_xlabel('Mean SHAP', fontsize=10)
        ax_f.set_title('F) Toxic vs Protective Substructures', fontsize=11, fontweight='bold')
        ax_f.invert_yaxis()

        # G: Top Feature Dependence
        ax_g = fig.add_subplot(gs[2, 0])
        top_feat = top_15[0]
        scatter = ax_g.scatter(self.explain_data[:, top_feat],
                              self.shap_values[:, top_feat],
                              c=self.explain_labels, cmap='coolwarm', alpha=0.5, s=15)
        ax_g.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax_g.set_xlabel(f'{self.feature_names_short[top_feat]}', fontsize=10)
        ax_g.set_ylabel('SHAP Value', fontsize=10)
        ax_g.set_title(f'G) Dependence: {self.feature_names_short[top_feat]}', fontsize=11, fontweight='bold')

        # H: Second top feature
        ax_h = fig.add_subplot(gs[2, 1])
        second_feat = top_15[1]
        ax_h.scatter(self.explain_data[:, second_feat],
                    self.shap_values[:, second_feat],
                    c=self.explain_labels, cmap='coolwarm', alpha=0.5, s=15)
        ax_h.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax_h.set_xlabel(f'{self.feature_names_short[second_feat]}', fontsize=10)
        ax_h.set_ylabel('SHAP Value', fontsize=10)
        ax_h.set_title(f'H) Dependence: {self.feature_names_short[second_feat]}', fontsize=11, fontweight='bold')

        # I: Class comparison
        ax_i = fig.add_subplot(gs[2, 2])
        toxic_mask = self.explain_labels == 1
        nontoxic_mask = self.explain_labels == 0

        toxic_mean = self.shap_values[toxic_mask, :][:, top_8].mean(axis=0)
        nontoxic_mean = self.shap_values[nontoxic_mask, :][:, top_8].mean(axis=0)

        x = np.arange(8)
        width = 0.35
        ax_i.bar(x - width/2, toxic_mean, width, label='Toxic', color='#e74c3c', alpha=0.8)
        ax_i.bar(x + width/2, nontoxic_mean, width, label='Non-toxic', color='#3498db', alpha=0.8)
        ax_i.set_xticks(x)
        ax_i.set_xticklabels([self.feature_names_short[int(i)] for i in top_8], rotation=45, ha='right', fontsize=7)
        ax_i.set_ylabel('Mean SHAP', fontsize=10)
        ax_i.set_title('I) SHAP by True Class', fontsize=11, fontweight='bold')
        ax_i.legend(fontsize=8)
        ax_i.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        # J: Effect direction
        ax_j = fig.add_subplot(gs[3, 0])
        pos_ratio = (self.shap_values[:, top_8] > 0).mean(axis=0)
        ax_j.barh(range(8), pos_ratio, color='#e74c3c', alpha=0.7, label='→ Toxic')
        ax_j.barh(range(8), -(1-pos_ratio), color='#3498db', alpha=0.7, label='→ Non-toxic')
        ax_j.axvline(x=0, color='black', linewidth=1)
        ax_j.set_yticks(range(8))
        ax_j.set_yticklabels([self.feature_names_short[int(i)] for i in top_8], fontsize=8)
        ax_j.set_xlim(-1, 1)
        ax_j.set_xlabel('Proportion', fontsize=10)
        ax_j.set_title('J) Feature Effect Directions', fontsize=11, fontweight='bold')
        ax_j.legend(fontsize=8, loc='lower right')
        ax_j.invert_yaxis()

        # K: Prediction confidence analysis
        ax_k = fig.add_subplot(gs[3, 1])
        probs = self.analyzer.probabilities[:, 1]
        total_shap = np.abs(self.shap_values).sum(axis=1)

        correct = (self.analyzer.predictions == self.explain_labels)
        ax_k.scatter(probs[correct], total_shap[correct], alpha=0.5, s=15,
                    c='#2ecc71', label='Correct')
        ax_k.scatter(probs[~correct], total_shap[~correct], alpha=0.5, s=15,
                    c='#e74c3c', label='Wrong')
        ax_k.set_xlabel('P(Toxic)', fontsize=10)
        ax_k.set_ylabel('Total |SHAP|', fontsize=10)
        ax_k.set_title('K) Confidence vs SHAP Magnitude', fontsize=11, fontweight='bold')
        ax_k.legend(fontsize=8)

        # L: Confusion matrix
        ax_l = fig.add_subplot(gs[3, 2])
        categories = self.analyzer.get_prediction_categories()
        cm = np.array([[len(categories['TN']), len(categories['FP'])],
                       [len(categories['FN']), len(categories['TP'])]])

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_l,
                   xticklabels=['Pred: Non-toxic', 'Pred: Toxic'],
                   yticklabels=['True: Non-toxic', 'True: Toxic'])

        accuracy = (len(categories['TP']) + len(categories['TN'])) / len(self.explain_labels)
        ax_l.set_title(f'L) Confusion Matrix (Acc: {accuracy:.1%})', fontsize=11, fontweight='bold')

        plt.savefig(f'{self.save_dir}/part9_publication/9_1_main_figure.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part9_publication/9_1_main_figure.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 9_1_main_figure.png/pdf")

    def _plot_9_2_supplementary_summary(self):
        """补充材料总结图"""
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)

        # 1. All 176 features importance (sorted)
        sorted_all = np.argsort(mean_abs_shap)[::-1].astype(int)
        axes[0].plot(range(1, 177), mean_abs_shap[sorted_all], 'b-', linewidth=1.5)
        axes[0].axhline(y=np.mean(mean_abs_shap), color='r', linestyle='--',
                       label=f'Mean: {np.mean(mean_abs_shap):.4f}')
        axes[0].set_xlabel('Feature Rank', fontsize=10)
        axes[0].set_ylabel('Mean |SHAP Value|', fontsize=10)
        axes[0].set_title('All Features Importance (Sorted)', fontsize=11, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Mark top 20
        axes[0].axvline(x=20, color='green', linestyle=':', label='Top 20')
        axes[0].fill_between(range(1, 21), 0, mean_abs_shap[sorted_all][:20],
                            alpha=0.3, color='green')

        # 2. Cumulative importance
        cumsum = np.cumsum(mean_abs_shap[sorted_all]) / np.sum(mean_abs_shap)
        axes[1].plot(range(1, 177), cumsum, 'b-', linewidth=2)
        axes[1].axhline(y=0.8, color='r', linestyle='--', label='80%')
        axes[1].axhline(y=0.9, color='orange', linestyle='--', label='90%')

        n_80 = np.argmax(cumsum >= 0.8) + 1
        n_90 = np.argmax(cumsum >= 0.9) + 1

        axes[1].axvline(x=n_80, color='r', linestyle=':', alpha=0.5)
        axes[1].axvline(x=n_90, color='orange', linestyle=':', alpha=0.5)
        axes[1].set_xlabel('Number of Features', fontsize=10)
        axes[1].set_ylabel('Cumulative Importance', fontsize=10)
        axes[1].set_title(f'Cumulative (80%@{n_80}, 90%@{n_90} features)', fontsize=11, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # 3. MACCS distribution
        maccs_importance = mean_abs_shap[:167]
        axes[2].hist(maccs_importance, bins=30, color='#9b59b6', alpha=0.7, edgecolor='white')
        axes[2].axvline(np.mean(maccs_importance), color='red', linestyle='--',
                       label=f'Mean: {np.mean(maccs_importance):.4f}')
        axes[2].set_xlabel('Mean |SHAP Value|', fontsize=10)
        axes[2].set_ylabel('Count', fontsize=10)
        axes[2].set_title('MACCS Key Importance Distribution', fontsize=11, fontweight='bold')
        axes[2].legend()

        # 4. Physico bar (with error bars from bootstrap)
        physico_importance = mean_abs_shap[167:]
        physico_std = np.abs(self.shap_values[:, 167:]).std(axis=0) / np.sqrt(len(self.shap_values))

        sorted_idx = np.argsort(physico_importance)[::-1].astype(int)
        axes[3].barh(range(9), physico_importance[sorted_idx],
                    xerr=physico_std[sorted_idx], capsize=3,
                    color='#2ecc71', alpha=0.8)
        axes[3].set_yticks(range(9))
        axes[3].set_yticklabels([PHYSICO_NAMES_SHORT[int(i)] for i in sorted_idx])
        axes[3].set_xlabel('Mean |SHAP| ± SE', fontsize=10)
        axes[3].set_title('Physicochemical Importance', fontsize=11, fontweight='bold')
        axes[3].invert_yaxis()

        # 5. SHAP variance
        shap_var = self.shap_values.var(axis=0)
        top_var = np.argsort(shap_var)[-15:][::-1].astype(int)

        axes[4].barh(range(15), shap_var[top_var], color='#f39c12', alpha=0.8)
        axes[4].set_yticks(range(15))
        axes[4].set_yticklabels([self.feature_names_short[int(i)] for i in top_var], fontsize=8)
        axes[4].set_xlabel('SHAP Variance', fontsize=10)
        axes[4].set_title('Most Variable Features', fontsize=11, fontweight='bold')
        axes[4].invert_yaxis()

        # 6. Summary statistics table
        ax_table = axes[5]
        ax_table.axis('off')

        # Calculate statistics
        n_toxic = (self.explain_labels == 1).sum()
        n_nontoxic = (self.explain_labels == 0).sum()
        accuracy = (self.analyzer.predictions == self.explain_labels).mean()

        categories = self.analyzer.get_prediction_categories()
        precision = len(categories['TP']) / (len(categories['TP']) + len(categories['FP']) + 1e-8)
        recall = len(categories['TP']) / (len(categories['TP']) + len(categories['FN']) + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        stats_text = f"""
        SHAP ANALYSIS SUMMARY
        =====================
        
        Samples Analyzed: {len(self.explain_labels)}
          - Toxic: {n_toxic} ({n_toxic/len(self.explain_labels):.1%})
          - Non-toxic: {n_nontoxic} ({n_nontoxic/len(self.explain_labels):.1%})
        
        Model Performance:
          - Accuracy: {accuracy:.4f}
          - Precision: {precision:.4f}
          - Recall: {recall:.4f}
          - F1 Score: {f1:.4f}
        
        Feature Analysis:
          - Total features: 176 (167 MACCS + 9 Physico)
          - Features for 80% importance: {n_80}
          - Features for 90% importance: {n_90}
          
        Top 5 Most Important:
          1. {self.feature_names[int(sorted_all[0])][:30]}
          2. {self.feature_names[int(sorted_all[1])][:30]}
          3. {self.feature_names[int(sorted_all[2])][:30]}
          4. {self.feature_names[int(sorted_all[3])][:30]}
          5. {self.feature_names[int(sorted_all[4])][:30]}
        """

        ax_table.text(0.1, 0.95, stats_text, transform=ax_table.transAxes,
                     fontsize=9, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/part9_publication/9_2_supplementary_summary.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{self.save_dir}/part9_publication/9_2_supplementary_summary.pdf', bbox_inches='tight')
        plt.close()
        print("  ✓ 9_2_supplementary_summary.png/pdf")

    # ============================================================
    # GENERATE ALL
    # ============================================================

    def generate_all_visualizations(self):
        """生成所有可视化"""
        self.plot_part1_global_importance()
        self.plot_part2_interactions()
        self.plot_part3_local()
        self.plot_part4_errors()
        self.plot_part5_maccs()
        self.plot_part6_physico()
        # self.plot_part7_clusters()
        self.plot_part8_comparative()
        self.plot_part9_publication()


# ============================================================
# TABLE GENERATOR
# ============================================================

class TableGenerator:
    """生成数据表格"""

    def __init__(self, analyzer, save_dir='output_shap_mlp/data/tables'):
        self.analyzer = analyzer
        self.save_dir = save_dir
        self.feature_names = get_feature_names()

    def generate_all_tables(self):
        """生成所有表格"""
        print("\n[Generating Tables]")

        self._generate_feature_importance_table()
        self._generate_maccs_table()
        self._generate_physico_table()
        self._generate_summary_report()

    def _generate_feature_importance_table(self):
        """全特征重要性表"""
        shap_vals = self.analyzer.shap_values

        records = []
        for i in range(176):
            mean_shap = shap_vals[:, i].mean()
            mean_abs_shap = np.abs(shap_vals[:, i]).mean()
            std_shap = shap_vals[:, i].std()
            pos_ratio = (shap_vals[:, i] > 0).mean()

            feature_type = 'MACCS' if i < 167 else 'Physicochemical'

            records.append({
                'Feature_Index': i,
                'Feature_Name': self.feature_names[i],
                'Feature_Type': feature_type,
                'Mean_SHAP': mean_shap,
                'Mean_Abs_SHAP': mean_abs_shap,
                'Std_SHAP': std_shap,
                'Positive_Ratio': pos_ratio
            })

        df = pd.DataFrame(records)
        df = df.sort_values('Mean_Abs_SHAP', ascending=False)
        df['Importance_Rank'] = range(1, len(df) + 1)

        df.to_csv(f'{self.save_dir}/all_features_importance.csv', index=False)
        print(f"  ✓ all_features_importance.csv ({len(df)} features)")

    def _generate_maccs_table(self):
        """MACCS详细表"""
        shap_maccs = self.analyzer.shap_values[:, :167]

        records = []
        for i in range(167):
            records.append({
                'MACCS_Key': i,
                'Description': MACCS_KEYS_DESCRIPTIONS.get(int(i), 'Unknown'),
                'Mean_SHAP': shap_maccs[:, i].mean(),
                'Mean_Abs_SHAP': np.abs(shap_maccs[:, i]).mean(),
                'Std_SHAP': shap_maccs[:, i].std(),
                'Positive_Ratio': (shap_maccs[:, i] > 0).mean(),
                'Effect_Direction': 'Toxic' if shap_maccs[:, i].mean() > 0 else 'Protective'
            })

        df = pd.DataFrame(records)
        df = df.sort_values('Mean_Abs_SHAP', ascending=False)
        df['Rank'] = range(1, len(df) + 1)

        df.to_csv(f'{self.save_dir}/maccs_keys_importance.csv', index=False)
        print(f"  ✓ maccs_keys_importance.csv")

    def _generate_physico_table(self):
        """理化属性表"""
        shap_physico = self.analyzer.shap_values[:, 167:]

        records = []
        for i in range(9):
            records.append({
                'Property': PHYSICO_NAMES[int(i)],
                'Property_Short': PHYSICO_NAMES_SHORT[int(i)],
                'Mean_SHAP': shap_physico[:, i].mean(),
                'Mean_Abs_SHAP': np.abs(shap_physico[:, i]).mean(),
                'Std_SHAP': shap_physico[:, i].std(),
                'Positive_Ratio': (shap_physico[:, i] > 0).mean(),
                'Effect_Direction': 'Toxic' if shap_physico[:, i].mean() > 0 else 'Protective'
            })

        df = pd.DataFrame(records)
        df = df.sort_values('Mean_Abs_SHAP', ascending=False)
        df['Rank'] = range(1, len(df) + 1)

        df.to_csv(f'{self.save_dir}/physicochemical_importance.csv', index=False)
        print(f"  ✓ physicochemical_importance.csv")

    def _generate_summary_report(self):
        """生成文字总结报告"""
        shap_vals = self.analyzer.shap_values
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        sorted_idx = np.argsort(mean_abs_shap)[::-1].astype(int)

        categories = self.analyzer.get_prediction_categories()
        accuracy = (len(categories['TP']) + len(categories['TN'])) / len(self.analyzer.explain_labels)

        report = []
        report.append("="*70)
        report.append("DEEP SHAP ANALYSIS REPORT - All-MLP Model")
        report.append("="*70)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Model: All-MLP (256-128-64)")
        report.append(f"Task: Hepatotoxicity Prediction")

        report.append("\n" + "-"*70)
        report.append("1. OVERVIEW")
        report.append("-"*70)
        report.append(f"  Total samples analyzed: {len(self.analyzer.explain_labels)}")
        report.append(f"  Toxic samples: {(self.analyzer.explain_labels == 1).sum()}")
        report.append(f"  Non-toxic samples: {(self.analyzer.explain_labels == 0).sum()}")
        report.append(f"  Model accuracy: {accuracy:.4f}")

        report.append("\n" + "-"*70)
        report.append("2. FEATURE IMPORTANCE")
        report.append("-"*70)

        # Branch contribution
        maccs_contrib = np.abs(shap_vals[:, :167]).sum(axis=1).mean()
        physico_contrib = np.abs(shap_vals[:, 167:]).sum(axis=1).mean()
        total = maccs_contrib + physico_contrib

        report.append(f"\n  Feature Branch Contribution:")
        report.append(f"    MACCS (167 features): {maccs_contrib/total*100:.1f}%")
        report.append(f"    Physicochemical (9 features): {physico_contrib/total*100:.1f}%")

        report.append(f"\n  Top 10 Most Important Features:")
        for rank, idx in enumerate(sorted_idx[:10], 1):
            report.append(f"    {rank}. {self.feature_names[int(idx)]}: {mean_abs_shap[int(idx)]:.4f}")

        # MACCS analysis
        report.append("\n" + "-"*70)
        report.append("3. MACCS SUBSTRUCTURE ANALYSIS")
        report.append("-"*70)

        mean_shap_maccs = shap_vals[:, :167].mean(axis=0)
        toxic_keys = np.argsort(mean_shap_maccs)[-5:][::-1].astype(int)
        protective_keys = np.argsort(mean_shap_maccs)[:5].astype(int)

        report.append("\n  Top 5 TOXIC Substructures (increase hepatotoxicity risk):")
        for idx in toxic_keys:
            desc = MACCS_KEYS_DESCRIPTIONS.get(int(idx), 'Unknown')
            report.append(f"    Key {idx} ({desc}): SHAP = {mean_shap_maccs[int(idx)]:.4f}")

        report.append("\n  Top 5 PROTECTIVE Substructures (decrease hepatotoxicity risk):")
        for idx in protective_keys:
            desc = MACCS_KEYS_DESCRIPTIONS.get(int(idx), 'Unknown')
            report.append(f"    Key {idx} ({desc}): SHAP = {mean_shap_maccs[int(idx)]:.4f}")

        # Physicochemical analysis
        report.append("\n" + "-"*70)
        report.append("4. PHYSICOCHEMICAL PROPERTY ANALYSIS")
        report.append("-"*70)

        physico_importance = np.abs(shap_vals[:, 167:]).mean(axis=0)
        physico_mean = shap_vals[:, 167:].mean(axis=0)
        sorted_physico = np.argsort(physico_importance)[::-1].astype(int)

        report.append("\n  Properties ranked by importance:")
        for rank, idx in enumerate(sorted_physico, 1):
            direction = "↑ Toxic" if physico_mean[int(idx)] > 0 else "↓ Non-toxic"
            report.append(f"    {rank}. {PHYSICO_NAMES[int(idx)]}: |SHAP| = {physico_importance[int(idx)]:.4f} ({direction})")

        report.append("\n" + "="*70)
        report.append("END OF REPORT")
        report.append("="*70)

        report_text = "\n".join(report)

        with open(f'{self.save_dir}/shap_analysis_report.txt', 'w') as f:
            f.write(report_text)

        print(f"  ✓ shap_analysis_report.txt")

        # Also print
        print("\n" + report_text)

        return report_text


# ============================================================
# MAIN EXPERIMENT RUNNER
# ============================================================

class SHAPExperimentRunner:
    """SHAP实验运行器"""

    def __init__(self, data_path, target_column='HEPATOTOXICITY_MODEL'):
        self.data_path = data_path
        self.target_column = target_column
        self.device = Config.DEVICE

    def run(self):
        """运行完整实验"""
        # 1. Load data
        self._load_data()

        # 2. Train or load model
        self._prepare_model()

        # 3. Run SHAP analysis
        self._run_shap_analysis()

        # 4. Generate visualizations
        self._generate_visualizations()

        # 5. Generate tables
        self._generate_tables()

    def _load_data(self):
        """加载数据"""
        print("\n" + "="*70)
        print("LOADING DATA")
        print("="*70)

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

        # Extract features
        extractor = FeatureExtractor()
        features = extractor.extract_all_features(df)

        self.combined_features = features['combined']
        self.labels = df['label'].values
        self.smiles = df['SMILES'].values
        self.physico_raw = features['physico_raw']

        # Split
        indices = np.arange(len(self.labels))
        train_val_idx, test_idx = train_test_split(
            indices, test_size=Config.TEST_SIZE,
            stratify=self.labels, random_state=Config.SEED
        )
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=Config.VAL_SIZE,
            stratify=self.labels[train_val_idx], random_state=Config.SEED
        )

        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx

        print(f"Split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    def _prepare_model(self):
        """准备模型"""
        print("\n" + "="*70)
        print("PREPARING MODEL")
        print("="*70)

        self.model = AllMLP(
            input_dim=Config.TOTAL_DIM,
            hidden_dims=Config.MLP_HIDDEN_DIMS,
            num_classes=2,
            dropout=Config.DROPOUT
        )

        # Try to load existing model
        model_paths = [
            '/Users/karcenzheng/Downloads/毕业论文/郑嘉诚毕业论文新2/干实验部分/ablation_experiments_for_mol_prediction/data/models/All_MLP_model.pth',
            '/Users/karcenzheng/Downloads/毕业论文/郑嘉诚毕业论文新2/干实验部分/cmnpd_dataset_analysis_and_model_comparison/data/models/All_MLP_model.pth',
        ]

        loaded = False
        for path in model_paths:
            if os.path.exists(path):
                try:
                    checkpoint = torch.load(path, map_location=self.device)
                    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                        self.model.load_state_dict(checkpoint['model_state_dict'])
                    else:
                        self.model.load_state_dict(checkpoint)
                    print(f"  ✓ Loaded model from: {path}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"  ✗ Failed to load {path}: {e}")

        if not loaded:
            print("  Training new All-MLP model...")

            # Create dataloaders
            train_dataset = TensorDataset(
                torch.tensor(self.combined_features[self.train_idx], dtype=torch.float32),
                torch.tensor(self.labels[self.train_idx], dtype=torch.long)
            )
            val_dataset = TensorDataset(
                torch.tensor(self.combined_features[self.val_idx], dtype=torch.float32),
                torch.tensor(self.labels[self.val_idx], dtype=torch.long)
            )

            train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

            trainer = MLPTrainer(self.device)
            self.model = trainer.train(self.model, train_loader, val_loader,
                                       epochs=Config.MAX_EPOCHS, patience=Config.PATIENCE)

            # Save model
            os.makedirs('output_shap_mlp/data/models', exist_ok=True)
            torch.save(self.model.state_dict(), 'output_shap_mlp/data/models/all_mlp_model.pth')
            print("  ✓ Model saved")

        self.model = self.model.to(self.device)
        self.model.eval()

        # Verify on test set
        self._verify_model()

    def _verify_model(self):
        """验证模型"""
        print("\n  Verifying model on test set...")

        test_features = torch.tensor(self.combined_features[self.test_idx], dtype=torch.float32)
        test_labels = self.labels[self.test_idx]

        self.model.eval()
        with torch.no_grad():
            test_features_device = test_features.to(self.device)
            outputs = self.model(test_features_device)
            preds = outputs.argmax(dim=1).cpu().numpy()
            probs = F.softmax(outputs, dim=1).cpu().numpy()

        acc = accuracy_score(test_labels, preds)
        auc = roc_auc_score(test_labels, probs[:, 1])
        f1 = f1_score(test_labels, preds)

        print(f"  Test Accuracy: {acc:.4f}")
        print(f"  Test AUC: {auc:.4f}")
        print(f"  Test F1: {f1:.4f}")

    def _run_shap_analysis(self):
        """运行SHAP分析"""
        self.analyzer = DeepSHAPAnalyzer(
            model=self.model,
            features=self.combined_features,
            labels=self.labels,
            device=self.device,
            train_idx=self.train_idx,
            val_idx=self.val_idx,
            test_idx=self.test_idx,
            smiles=self.smiles,
            physico_raw=self.physico_raw
        )

        # Compute SHAP values
        self.analyzer.compute_shap_values(
            n_background=Config.SHAP_BACKGROUND_SAMPLES,
            n_explain=Config.SHAP_EXPLAIN_SAMPLES
        )

        # Compute interactions
        self.analyzer.compute_shap_interactions(
            n_samples=Config.SHAP_INTERACTION_SAMPLES
        )

        # Save SHAP values
        shap_save = {
            'shap_values': self.analyzer.shap_values,
            'explain_data': self.analyzer.explain_data,
            'explain_labels': self.analyzer.explain_labels,
            'explain_idx': self.analyzer.explain_idx,
            'predictions': self.analyzer.predictions,
            'probabilities': self.analyzer.probabilities,
            'interaction_matrix': self.analyzer.interaction_matrix,
            'feature_names': self.analyzer.feature_names
        }

        with open('output_shap_mlp/data/shap_values/shap_results.pkl', 'wb') as f:
            pickle.dump(shap_save, f)
        print("  ✓ SHAP values saved")

    def _generate_visualizations(self):
        """生成可视化"""
        visualizer = SHAPVisualizationEngine(self.analyzer)
        visualizer.generate_all_visualizations()

    def _generate_tables(self):
        """生成表格"""
        generator = TableGenerator(self.analyzer)
        generator.generate_all_tables()


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()
    create_directories()

    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  Deep SHAP Analysis for All-MLP Model".center(68) + "█")
    print("█" + "  Comprehensive Interpretability Study".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    print(f"\nDevice: {Config.DEVICE}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Find data
    data_path = None
    for p in ['CMNPD_1.0_calc_prop.csv', 'CMNPD_1_0_calc_prop.csv',
              '/mnt/user-data/uploads/CMNPD_1_0_calc_prop.csv']:
        if os.path.exists(p):
            data_path = p
            break

    if data_path is None:
        print("ERROR: Data file not found!")
        return

    print(f"Data: {data_path}")

    # Run
    runner = SHAPExperimentRunner(data_path)
    runner.run()

    elapsed = time.time() - start_time

    print("\n" + "█"*70)
    print(f"█  COMPLETE! Total time: {format_time(elapsed)}".ljust(69) + "█")
    print("█"*70)

    print("\n" + "="*70)
    print("OUTPUT SUMMARY")
    print("="*70)
    print("""
📊 FIGURES (30+ plots):
    output_shap_mlp/figures/
    ├── part1_global/        # Global feature importance
    ├── part2_interaction/   # Feature interactions
    ├── part3_local/         # Local explanations
    ├── part4_errors/        # Error analysis
    ├── part5_maccs/         # MACCS substructure analysis
    ├── part6_physico/       # Physicochemical analysis
    ├── part7_clusters/      # Cluster analysis
    ├── part8_comparative/   # Comparative analysis
    └── part9_publication/   # Publication-ready figures
        ├── 9_1_main_figure.pdf    ← Main paper figure
        └── 9_2_supplementary.pdf  ← Supplementary

📋 TABLES:
    output_shap_mlp/data/tables/
    ├── all_features_importance.csv
    ├── maccs_keys_importance.csv
    ├── physicochemical_importance.csv
    └── shap_analysis_report.txt

💾 RAW DATA:
    output_shap_mlp/data/shap_values/shap_results.pkl
""")


if __name__ == "__main__":
    main()
