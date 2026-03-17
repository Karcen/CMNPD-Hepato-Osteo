import sys
import json
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit import DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import QED
from sklearn.preprocessing import RobustScaler
import os

# ==================== SMILES Tokenizer (仅保留用于可能的扩展) ====================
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
        return np.array(tokens, dtype=np.float32)

# ==================== SimpleMLPModel (输入维度改为176) ====================
class SimpleMLPModel(torch.nn.Module):
    def __init__(self, input_dim=176, hidden_dims=[256, 128, 64], num_classes=2, dropout=0.4):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                torch.nn.Linear(prev_dim, hidden_dim),
                torch.nn.BatchNorm1d(hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        layers.append(torch.nn.Linear(prev_dim, num_classes))
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# ==================== 特征提取（只用 MACCS + Physico，总176维） ====================
def extract_features(smiles_list):
    # MACCS fingerprints (167维)
    maccs = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol:
            fp = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros(167, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            maccs.append(arr)
        else:
            print(f"警告: SMILES 无法解析: {s}")
            maccs.append(np.zeros(167, dtype=np.float32))
    maccs = np.array(maccs)

    # Physicochemical properties (9维) - 已修复LogP计算报错
    physico = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol:
            mw = rdMolDescriptors.CalcExactMolWt(mol)                    # 分子量
            alogp = rdMolDescriptors.CalcCrippenDescriptors(mol)[0]      # 修复：标准函数获取LogP（元组第0位）
            rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)      # 可旋转键
            hba = rdMolDescriptors.CalcNumHBA(mol)                       # 氢键受体
            hbd = rdMolDescriptors.CalcNumHBD(mol)                       # 氢键供体
            psa = rdMolDescriptors.CalcTPSA(mol)                         # 极性表面积
            arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)      # 芳香环数
            heavy_atoms = mol.GetNumHeavyAtoms()                         # 重原子数
            qed = QED.qed(mol)                                           # QED
            physico.append([mw, alogp, rot_bonds, hba, hbd, psa, arom_rings, heavy_atoms, qed])
        else:
            print(f"Warning: SMILES cannot be parsed: {s}")
            physico.append([0.0] * 9)
    physico = np.array(physico, dtype=np.float32)

    # 标准化 Physico（RobustScaler，和训练一致）
    scaler = RobustScaler()
    physico = scaler.fit_transform(physico)

    # 拼接：MACCS (167) + Physico (9) = 176维
    features = np.concatenate([maccs, physico], axis=1)
    return features

# ==================== 预测函数 ====================
def predict(model_path, input_json):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型（兼容多种保存格式）
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # 注意输入维度是176！
    model = SimpleMLPModel(input_dim=176)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 读取输入JSON
    if not os.path.exists(input_json):
        print(f"Error: The file {input_json} cannot be found!")
        sys.exit(1)

    with open(input_json, 'r', encoding='utf-8') as f:
        compounds = json.load(f)

    smiles_list = [c['SMILES'] for c in compounds]
    names = [c.get('name', f'Compound_{i+1}') for i, c in enumerate(compounds)]

    # 提取特征
    features = extract_features(smiles_list)
    features_tensor = torch.tensor(features, dtype=torch.float32).to(device)

    # 预测
    with torch.no_grad():
        outputs = model(features_tensor)
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()  # 阳性类（true/hepatotoxic）的概率
        preds = (probs > 0.5).astype(int)

    # 输出结果
    print("\n=== Liver Toxicity Prediction Results ===\n")
    for name, pred, prob in zip(names, preds, probs):
        toxicity = 'true (High Liver Toxicity)' if pred == 1 else 'false (Low Liver Toxicity)'
        print(f"{name}")
        print(f"   Predicted Liver Toxicity: {toxicity}")
        print(f"   Positive Probability: {prob:.4f}\n")

# ==================== 主入口 ====================
if __name__ == "__main__":
    # 自动使用当前目录下的文件，无需命令行参数
    model_path = "All_MLP_model.pth"
    input_json = "input.json"

    if not os.path.exists(model_path):
        print(f"Error: The model file {model_path} cannot be found! Please confirm that the file is in the current directory.")
        sys.exit(1)

    predict(model_path, input_json)
