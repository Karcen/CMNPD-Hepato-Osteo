# Liver Toxicity Prediction Tool for Chemical Compounds

## Overview
This tool is designed to predict the liver toxicity of chemical compounds using a machine learning model. It takes SMILES (Simplified Molecular-Input Line-Entry System) strings as input, extracts molecular features, and outputs predictions on whether the compound exhibits high or low liver toxicity, along with the corresponding probability.

The prediction model is a Multilayer Perceptron (MLP) that combines 167-dimensional MACCS fingerprints and 9-dimensional physicochemical properties, resulting in a 176-dimensional input feature vector for toxicity prediction.


## Dependencies
To run this tool, the following libraries are required:
- Python 3.x
- PyTorch (for model inference)
- NumPy (for numerical operations)
- RDKit (for molecular feature extraction)
- scikit-learn (for feature scaling)
- JSON (for input/output handling)

Install dependencies via pip (note: RDKit may require specific installation steps, e.g., via conda):
```bash
pip install torch numpy scikit-learn
conda install -c conda-forge rdkit  # Recommended for RDKit installation
```


## Usage
1. **Prepare Input File**: Create a JSON file (default: `input.json`) containing the compounds to be predicted. Each entry must include a "SMILES" string, and an optional "name" for identification.

2. **Model File**: Ensure the pre-trained model file (`All_MLP_model.pth`) is in the same directory as the script.

3. **Run Prediction**: Execute the script using Python:
   ```bash
   python main_prediction.py
   ```


## Input Format
The input JSON file (`input.json`) should follow this structure:
```json
[
  {
    "name": "Compound Name (optional)",
    "SMILES": "Valid SMILES string (required)"
  },
  {
    "name": "Another Compound",
    "SMILES": "C1=CC=CC=C1"  // Example: Benzene
  }
]
```


## Output Explanation
The tool prints prediction results to the console, including:
- Compound name (or default "Compound_X" if not provided)
- Predicted liver toxicity: "true (High Liver Toxicity)" or "false (Low Liver Toxicity)"
- Positive probability: The probability of the compound being hepatotoxic (threshold = 0.5)

## Example Input
```json
[
  {
    "name": "Biselyngbyaside",
    "SMILES": "C/C=C/C/C(=C\\[C@H]1C/C=C/C=C/C[C@@H](/C=C(/[C@H](C/C=C/[C@H](CC(=O)O1)O[C@H]2[C@@H]([C@H]([C@@H]([C@H](O2)CO)O)OC)O)OC)\\C)C)/C"
  },
  {
    "name": "Largazole",
    "SMILES": "CCCCCCCC(=O)SCC/C=C/[C@@H]1CC(=O)NCC2=NC(=CS2)C3=N[C@@](CS3)(C(=O)N[C@H](C(=O)O1)C(C)C)C"
  },
  {
    "name": "Norzoanthamine",
    "SMILES": "CC1CC2CN3C(C1)(O2)CCC4(C35CC6(C7CC(=CC(=O)C7CC(=O)C6C4(C8(C5O8)O)C)C)C)C"
  },
  {
    "name": "Benzene",
    "SMILES": "C1=CC=CC=C1"
  },
  {
    "name": "CARBON TETRACHLORIDE",
    "SMILES": "C(Cl)(Cl)(Cl)Cl"
  },
  {
    "name": "Acetaminophen",
    "SMILES": "CC(=O)NC1=CC=C(C=C1)O"
  },
  {
    "name": "Ethanol",
    "SMILES": "CCO"
  }
]
```

## Example Output
```
=== Liver Toxicity Prediction Results ===

Biselyngbyaside
   Predicted Liver Toxicity: false (Low Liver Toxicity)
   Positive Probability: 0.1186

Largazole
   Predicted Liver Toxicity: false (Low Liver Toxicity)
   Positive Probability: 0.1016

Norzoanthamine
   Predicted Liver Toxicity: false (Low Liver Toxicity)
   Positive Probability: 0.1059

Benzene
   Predicted Liver Toxicity: true (High Liver Toxicity)
   Positive Probability: 0.8266

CARBON TETRACHLORIDE
   Predicted Liver Toxicity: true (High Liver Toxicity)
   Positive Probability: 0.9219

Acetaminophen
   Predicted Liver Toxicity: true (High Liver Toxicity)
   Positive Probability: 0.8903

Ethanol
   Predicted Liver Toxicity: true (High Liver Toxicity)
   Positive Probability: 0.8338
```


## Technical Details
- **Feature Extraction**: Combines two types of molecular features:
  - 167-dimensional MACCS fingerprints (structural features)
  - 9-dimensional physicochemical properties (molecular weight, LogP, rotatable bonds, H-bond acceptors/donors, TPSA, aromatic rings, heavy atom count, QED), standardized using `RobustScaler`.

- **Model Architecture**: A SimpleMLPModel with:
  - Input dimension: 176
  - Hidden layers: [256, 128, 64] (with BatchNorm, ReLU, and Dropout)
  - Output: 2 classes (hepatotoxic/non-hepatotoxic)


## References
| Compound Name          | PubChem Information                                                                 | References                                                                                                                                                                                                 | Is Marine-Derived Anti-Osteoporotic Research Molecule |
|-------------------------|-------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------|
| Biselyngbyaside         | CID 44140287; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Biselyngbyaside)         | 1. National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 44140287, Biselyngbyaside. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Biselyngbyaside.<br>2. Yonezawa, T., et al. (2012). Biselyngbyaside, isolated from marine cyanobacteria, inhibits osteoclastogenesis and induces apoptosis in mature osteoclasts. *Journal of cellular biochemistry*, 113(2), 440–448. https://doi.org/10.1002/jcb.23213 | Yes (Marine cyanobacterium *Lyngbya sp.*)            |
| Largazole               | CID 24757913; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Largazole)             | 1. National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 24757913, Largazole. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Largazole.<br>2. Lee, S. U., et al. (2011). In Vitro and In Vivo Osteogenic Activity of Largazole. *ACS medicinal chemistry letters*, 2(3), 248–251. https://doi.org/10.1021/ml1002794 | Yes (Marine cyanobacterium *Symploca sp.*)            |
| Norzoanthamine          | CID 197700; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Norzoanthamine)          | 1. National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 197700, Norzoanthamine. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Norzoanthamine.<br>2. Kinugawa, M., Fukuzawa, S., & Tachibana, K. (2009). Skeletal protein protection: the mode of action of an anti-osteoporotic marine alkaloid, norzoanthamine. *Journal of bone and mineral metabolism*, 27(3), 303–314. https://doi.org/10.1007/s00774-009-0049-7 | Yes (Soft coral *Zoanthus sp.*)                      |
| Benzene                 | CID 241; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Benzene)                     | National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 241, Benzene. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Benzene.                                                                                   | No (Control Compound)                               |
| CARBON TETRACHLORIDE    | CID 5943; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Carbon-tetrachloride)      | National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 5943, Carbon Tetrachloride. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Carbon-tetrachloride.                                                         | No (Control Compound)                               |
| Acetaminophen           | CID 1983; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Acetaminophen)             | National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 1983, Acetaminophen. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Acetaminophen.                                                                       | No (Control Compound)                               |
| Ethanol                 | CID 702; [Link](https://pubchem.ncbi.nlm.nih.gov/compound/Ethanol)                     | National Center for Biotechnology Information (2025). PubChem Compound Summary for CID 702, Ethanol. Retrieved December 29, 2025 from https://pubchem.ncbi.nlm.nih.gov/compound/Ethanol.                                                                                   | No (Control Compound)                               |