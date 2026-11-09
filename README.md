# CMNPD Hepato–Osteo: Molecular Prediction and Zebrafish Assay Analysis

This repository contains the code, data, and results for the computational experiments section of the graduation thesis. It includes two main analysis modules: SHAP explainability analysis for molecular property prediction and in vitro zebrafish assay analysis.

## Directory Structure

### 1. SHAP_explainability_analysis/

This directory contains explainability analysis of machine learning models based on SHAP (SHapley Additive exPlanations).

- **output_shap_mlp/**: Analysis results output directory
  - **data/**: Data files
    - **shap_values/**: SHAP value calculation results
    - **tables/**: Feature importance tables and analysis reports
  - **figures/**: Visualization results
    - **figures_all/**: All figures combined
    - **part1_global/**: Global feature analysis
    - **part2_interaction/**: Feature interaction analysis
    - **part3_local/**: Local explanation analysis
    - **part4_errors/**: Error analysis
    - **part5_maccs/**: MACCS fingerprint analysis
    - **part6_physico/**: Physicochemical property analysis
    - **part8_comparative/**: Comparative analysis
    - **part9_publication/**: Publication-ready figures
- **shap_interpretability_analysis.py**: SHAP explainability analysis script

### 2. InVitro_Assay_Analysis/

This directory contains the zebrafish in vitro assay analysis, including YOLO-based liver detection and hepatotoxicity assessment.

- **figures/**: Generated figures from analysis
- **labels/**: YOLO annotation labels
  - **train/**: Training annotations (image files and label files)
- **microscope_observation/**: Raw microscope images of zebrafish
- **runs/**: YOLO training results
  - **detect/zebrafish_detector2/**: Trained detector weights and evaluation metrics
- **YOLO_Train.py**: YOLO model training script
- **YOLO_annotation.py**: Annotation tool for YOLO training
- **analysis_hepatotoxicity.py**: Hepatotoxicity analysis script
- **analysis_zebrafish.py**: Zebrafish liver injury scoring script
- **morphology_data.csv**: Morphology scoring data
- **zebrafish_data.yaml**: YOLO data configuration

## Core Files

### Data Files
- **CMNPD_1.0_calc_prop.csv**: Calculated molecular physicochemical properties data
- **morphology_data.csv**: Zebrafish morphology scoring data

### Analysis Scripts
- **shap_interpretability_analysis.py**: Python script for performing SHAP explainability analysis on molecular property prediction models
- **YOLO_Train.py**: Python script for training YOLOv8 model on zebrafish detection
- **YOLO_annotation.py**: Python script for annotating zebrafish images for YOLO training
- **analysis_hepatotoxicity.py**: Python script for analyzing zebrafish hepatotoxicity assay data
- **analysis_zebrafish.py**: Python script for automated zebrafish liver injury scoring

## Running Environment

The project requires Python with the following main dependencies:

- Python 3.8+
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- SHAP
- Matplotlib
- Seaborn
- OpenCV
- Ultralytics (YOLOv8)
- RDKit

## How to Run

### SHAP Explainability Analysis

1. Navigate to the `SHAP_explainability_analysis` directory
2. Run `python shap_interpretability_analysis.py`
3. Results will be saved in the `output_shap_mlp` directory

### YOLO Training for Zebrafish Detection

1. Navigate to the `InVitro_Assay_Analysis` directory
2. Run `python YOLO_Train.py`
3. Trained model weights will be saved in `runs/detect/zebrafish_detector/weights/`

### Zebrafish Liver Injury Analysis

1. Navigate to the `InVitro_Assay_Analysis` directory
2. Run `python analysis_zebrafish.py`
3. Results and figures will be saved in the current directory

### Hepatotoxicity Analysis

1. Navigate to the `InVitro_Assay_Analysis` directory
2. Ensure `morphology_data.csv` exists in the directory
3. Run `python analysis_hepatotoxicity.py`
4. Results will be saved in `figures/` directory

## Results Description

### SHAP Explainability Analysis Results
- **Feature Importance**: Identification of molecular features that most influence model predictions
- **Feature Interactions**: Analysis of interactions between features
- **Local Explanations**: Detailed explanations for individual molecule predictions
- **Error Analysis**: Analysis of reasons for model prediction errors
- **MACCS Fingerprint Analysis**: Analysis of the importance of MACCS molecular fingerprints
- **Physicochemical Property Analysis**: Analysis of the impact of molecular physicochemical properties on predictions

### Zebrafish Assay Analysis Results
- **Liver Detection**: YOLO-based automated liver detection in zebrafish images
- **Liver Injury Scoring**: Automated scoring of liver damage severity
- **Dose-Response Analysis**: Survival rate analysis and LC50 calculation
- **Morphology Analysis**: Statistical analysis of liver morphology scores

## Notes

- All file paths in the scripts are relative paths for portability
- Please ensure all required dependencies are installed before running the analysis
- Some analyses may require significant computational resources and time
- The trained YOLO model weights are included in `runs/detect/zebrafish_detector2/weights/best.pt`

## License

This project is for academic purposes only. Please contact the author for permission to use or distribute the code and data.

## Contact

For questions or issues, please contact the repository owner.