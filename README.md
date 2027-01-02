# News Category Classification Using Natural Language Processing

**Course:** DS 450 – Natural Language Processing  
**University:** Jordan University of Science and Technology (JUST)

This project builds an end-to-end NLP system to classify English news articles into five categories using classical machine-learning and a neural-network model. It includes data exploration, text preprocessing, model training and evaluation, error analysis, and an interactive Streamlit application.

## 1. Project Overview

The system classifies news text into:

- BUSINESS
- ENTERTAINMENT
- SPORTS
- TRAVEL
- WELLNESS

The input combines the article's `headline` and `short_description`.

Three models are implemented and compared:

1. TF-IDF + Multinomial Naive Bayes
2. TF-IDF + Logistic Regression
3. BiLSTM (Bidirectional Long Short-Term Memory)

## 2. Dataset

- **Dataset:** News Category Dataset v3
- **File:** `News_Category_Dataset_v3.json`
- **Source:** [Kaggle – News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
- **Original dataset:** 209,527 articles across 42 categories.
- **Selected sample:** 25,000 articles (5,000 per selected category).
- **Random state:** 42.
- **After preprocessing and duplicate removal:** 24,989 records.

### Dataset split

| Split | Records | Percentage |
|---|---:|---:|
| Training | 17,491 | 70% |
| Validation | 3,749 | 15% |
| Testing | 3,749 | 15% |
| **Total** | **24,989** | **100%** |

The data was split using stratified sampling.

## 3. Text Preprocessing

The preprocessing pipeline includes HTML entity decoding, Unicode normalization, HTML tag and URL removal, lowercasing, number replacement, accent removal, special-character cleaning, whitespace normalization, and removal of empty or duplicate text records.

## 4. Models

### 4.1 Multinomial Naive Bayes

The classical pipeline uses TF-IDF features and Multinomial Naive Bayes.

### 4.2 Logistic Regression

The second classical model uses TF-IDF features and Logistic Regression.

### 4.3 BiLSTM

The neural model uses a TextVectorization layer, an embedding layer, a bidirectional LSTM, dropout regularization, and a dense softmax output layer for the five categories.

The final saved metadata records the neural configuration as `[32, 0.4, 32]`. The neural model is included in the comparison and remains available in the application.

## 5. Model Evaluation

Model selection was based on **Validation Macro-F1**, not the test set. The test set was used for final evaluation.

### Validation results

| Model | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| Naive Bayes | **0.8661** | **0.8657** |
| Logistic Regression | 0.8632 | 0.8631 |
| BiLSTM | 0.8389 | 0.8384 |

### Final test results

| Model | Training Accuracy | Test Accuracy | Macro Precision | Macro Recall | Test Macro-F1 | Generalization Gap |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 0.9144 | **0.8698** | **0.8725** | 0.8698 | **0.8699** | 0.0445 |
| Logistic Regression | 0.9013 | 0.8538 | 0.8549 | 0.8538 | 0.8539 | 0.0475 |
| BiLSTM | 0.9535 | 0.8384 | 0.8391 | 0.8383 | 0.8382 | 0.1152 |

Naive Bayes was selected as the deployment model because it achieved the highest Validation Macro-F1 (0.8657). It also achieved the highest test accuracy and test Macro-F1 among the evaluated models.

BiLSTM achieved higher training accuracy but had a larger generalization gap, indicating a greater tendency to overfit.

## 6. Error Analysis

The notebook extracts 15 incorrectly classified examples from the selected Naive Bayes model for review. The manual error-type and explanation fields should be completed after reviewing those examples. The previous error-analysis file associated with BiLSTM should not be presented as the final Naive Bayes error analysis.

## 7. Streamlit Application

The Streamlit application supports all three trained models:

- Naive Bayes
- Logistic Regression
- BiLSTM

Users can enter a news headline and description, select a model, and view the predicted category and model confidence scores. The default deployment model is Naive Bayes, as specified in `models/metadata.json`.

The displayed confidence is a model score and is not a guarantee that a prediction is correct.

### Run locally

1. Clone or download the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run:

```bash
streamlit run app.py
```

4. Open `http://localhost:8501` in a browser.

## 8. Main Project Files

The repository includes the notebook, Streamlit application, saved models, metadata, evaluation reports, and generated figures. File and folder names in the repository should be checked against the actual uploaded repository contents.

## Dataset Source

[News Category Dataset v3 – Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
