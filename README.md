# Data-Centric XAI: How Data Quality Affects Model Performance & Explainability

This project investigates the impact of **data cleaning** and **label noise** on machine learning model performance and SHAP-based interpretability, using the IBM HR Employee Attrition dataset as the benchmark.

---

## 🎯 Research Question

> *How does systematic data corruption — missing values and label flipping — affect predictive accuracy and SHAP feature importance explanations, and can a cleaning pipeline recover both?*

---

## 📁 Project Structure

```
data-centric-xai/
│
├── data/
│   ├── WA_Fn-UseC_-HR-Employee-Attrition.csv        # Original IBM HR dataset (1470 rows, 35 cols)
│   ├── cleaned_dataset.csv                            # ⚠️ See issue log — file mismatch detected
│   ├── noisy_dataset_10_percent_missing.csv           # 10% rows with missing values (1323 rows)
│   ├── noisy_dataset_20_percent.csv                   # 20% label noise (flipped Attrition)
│   ├── noisy_dataset_20_percent_missing.csv           # 20% missing values injected
│   ├── noisy_dataset_30_percent.csv                   # 30% label noise (flipped Attrition)
│   └── noisy_dataset_30_percent_missing.csv           # 30% missing values injected
│
├── notebooks/
│   ├── 01_data_noise_simulation.ipynb                 # Noise injection pipeline
│   └── 03_data_cleaning_pipeline.ipynb                # Data cleaning & imputation steps
│
├── shap_outputs/
│   ├── baseline_shap_summary.png                      # SHAP summary on clean data
│   └── phase4_shap_summary.png                        # SHAP summary post-cleaning
│
├── figures/
│   └── accuracy_vs_cleaning_stage.png                 # Accuracy trend across phases
│
├── models/
│   └── baseline_model.pkl                             # Serialized baseline Random Forest
│
├── requirements.txt                                   # Python dependencies
└── README.md
```

---

## 🔬 Methodology

### Phase 1 — Baseline
Train a Random Forest classifier on the clean original dataset. Record accuracy and generate SHAP explanations as the reference benchmark.

### Phase 2 — Noise Simulation
Two types of noise are injected independently and in combination:
- **Missing values**: Rows or specific fields are randomly nullified at 10%, 20%, and 30% rates.
- **Label noise**: The `Attrition` target column (Yes/No) is randomly flipped at 20% and 30% rates to simulate annotation errors.

### Phase 3 — Degraded Model Evaluation
Models are retrained on each noisy variant. Accuracy and SHAP feature rankings are compared against the baseline to measure degradation.

### Phase 4 — Cleaning Pipeline
A cleaning pipeline (notebook `03`) applies imputation, outlier handling, and label correction heuristics. Post-cleaning models are evaluated against Phase 1 and 3 metrics.

---

## 📊 Key Findings

- **Label noise** at 20–30% causes a significant drop in both accuracy and SHAP consistency — the model learns corrupted decision boundaries.
- **Missing value imputation** at 10–20% is largely recoverable, but 30% missing leads to structural information loss.
- **Post-cleaning SHAP plots** (`phase4_shap_summary.png`) align more closely with the baseline than the noisy-model plots, confirming the cleaning pipeline restores interpretability.
- The `accuracy_vs_cleaning_stage.png` chart summarises the accuracy trajectory across all phases.

---

## ⚠️ Known Issues & File Anomalies

The following discrepancies were detected during project review and should be corrected before finalising the repository:

| File | Issue | Recommended Fix |
|------|-------|-----------------|
| `cleaned_dataset.csv` | Contains `requirements.txt` content, not CSV data | Replace with the actual cleaned HR dataset |
| `____requirements.txt` | Contains README markdown, not package list | Replace with `pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib`, `seaborn`, `joblib`, `jupyter` |
| `01_data_noise_simulation.ipynb` | Detected as a UTF-8 CSV file, not a Jupyter notebook | Re-export the notebook correctly from Jupyter |
| `03_data_cleaning_pipeline.ipynb` | Detected as a PNG image file | Re-export the notebook correctly from Jupyter |
| `noisy_dataset_10_percent_missing.csv` | Has 1323 rows instead of 1470 (147 rows dropped); `EmployeeCount` and `StandardHours` columns are entirely null | Decide if row-dropping is intentional; document it explicitly. Consider imputing constant columns rather than nullifying them. |

---

## 🛠️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/your-username/data-centric-xai.git
cd data-centric-xai

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt** should contain:
```
pandas
numpy
scikit-learn
shap
matplotlib
seaborn
joblib
jupyter
```

---

## ▶️ Running the Notebooks

Run in order for full reproducibility:

```bash
jupyter notebook
```

| Order | Notebook | Description |
|-------|----------|-------------|
| 1 | `01_data_noise_simulation.ipynb` | Generates all noisy dataset variants from the original |
| 2 | `03_data_cleaning_pipeline.ipynb` | Applies cleaning pipeline and saves restored dataset |

> **Note**: Notebook `02` appears to be missing from the repository — if it covers model training, ensure it is committed.

---


## 🔑 Dependencies

| Library | Purpose |
|---------|---------|
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | Model training & evaluation |
| `shap` | SHAP-based explainability |
| `matplotlib` / `seaborn` | Visualisation |
| `joblib` | Model serialisation |
| `jupyter` | Notebook execution |

---

## 📄 License

This project is for academic research purposes. The IBM HR dataset is publicly available under the terms of its original source.
