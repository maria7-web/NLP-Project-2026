# News Category Classification Using Natural Language Processing

This project is part of the **DS 450 (Natural Language Processing)** course at Jordan University of Science and Technology (JUST). It classifies English news articles into five target categories: **Politics**, **Wellness**, **Entertainment**, **Travel**, and **Business**.

The system compares a classical baseline model (**TF-IDF + Multinomial Naive Bayes**) with a neural model (**BiLSTM**, planned for Milestone 3) on fixed, reproducible data splits, and includes a **Streamlit** web application (`app.py`) for interactive predictions.

## Dataset Information
- **Dataset:** News Category Dataset v3 (`News_Category_Dataset_v3.json`)
- **Source Link:** https://www.kaggle.com/datasets/rmisra/news-category-dataset
- **License / Terms of Use:** Attribution 4.0 International (CC BY 4.0)
- **Input Text:** Combined news `headline` and `short_description`
- **Target Categories:** `Politics`, `Wellness`, `Entertainment`, `Travel`, `Business`
- **Splits:** Fixed `train.csv`, `validation.csv`, and `test.csv` stored under `data/processed/`

## Installation
1. Ensure **Python 3.10+** is installed.
2. Clone the private repository and navigate into the project folder:
   ```bash
   git clone https://github.com/maria7-web/NLP-Project-2026.git
   ```
3. Create and activate a virtual environment (recommended), then install exact dependencies:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## How to Run (Step-by-Step)
1. **Exploratory Data Analysis (EDA):** Open and run `notebooks/01_eda.ipynb`.
2. **Preprocessing & Splitting:** Place `News_Category_Dataset_v3.json` in `data/raw/` and run:
   ```bash
   python src/preprocess.py
   ```
3. **Train Classical Baseline Model:**
   ```bash
   python src/train_baseline.py
   ```
4. **Evaluate Baseline Model:**
   ```bash
   python src/evaluate.py
   ```
5. **Train Neural Model (Milestone 3):**
   ```bash
   python src/train_neural.py
   ```
6. **Run Streamlit App:**
   ```bash
   streamlit run app.py
   ```

## Baseline Results Summary
- **Classical Model:** TF-IDF + Multinomial Naive Bayes (`models/tfidf_multinomial_nb.joblib`)
- **Training Accuracy:** `93.3%` (`0.933`)
- **Test Accuracy:** `0.8757`
- **Test Macro-F1:** `0.875872`
- **Test Macro Precision:** `0.877758`
- **Test Macro Recall:** `0.875706`
- **Saved Artifacts:** `reports/classical_baseline_results.csv`, `reports/error_analysis_examples.csv`, and figures under `reports/figures/` (`figure1_class_distribution.png`, `figure2_validation_confusion_matrix.png`, `figure3_baseline_results.png`).


## Repository Structure
```text
NLP-Project-2026/
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── preprocess.py
│   ├── train_baseline.py
│   ├── train_neural.py
│   └── evaluate.py
├── models/
├── reports/
│   └── figures/
├── README.md
├── requirements.txt
├── app.py
├── AI_USE.md
└── CONTRIBUTIONS.md
```