# NLP-Project-2026
Natural Language Processing Course Project

# News Category Classification Using Natural Language Processing

**Course:** DS 450 – Natural Language Processing  
**University:** Jordan University of Science and Technology (JUST)

This project builds an end-to-end Natural Language Processing (NLP) system to classify English news articles into five categories. It includes data exploration, preprocessing, classical machine learning, deep learning, model evaluation, error analysis, and an interactive Streamlit application.

## 1. Project Overview

The system classifies news articles into five categories:

- Business
- Entertainment
- Sports
- Travel
- Wellness

The input text combines the article's `headline` and `short_description`.

Three models are implemented and compared:

1. TF-IDF + Multinomial Naive Bayes
2. TF-IDF + Logistic Regression
3. BiLSTM (Bidirectional Long Short-Term Memory)

The project uses fixed, stratified training, validation, and testing datasets to ensure reproducibility.

## 2. Dataset Information

- **Dataset:** News Category Dataset v3
- **File:** `News_Category_Dataset_v3.json`
- **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
- **Original Dataset:** 209,527 articles across 42 categories.
- **Selected Sample:** 25,000 articles.
- **Selected Categories:** Business, Entertainment, Sports, Travel, Wellness.
- **Sampling:** 5,000 articles per category.
- **Random State:** 42.

### Dataset Distribution

| Category | Articles |
|---|---:|
| Business | 5,000 |
| Entertainment | 5,000 |
| Sports | 5,000 |
| Travel | 5,000 |
| Wellness | 5,000 |
| **Total** | **25,000** |

After preprocessing and duplicate removal, 24,989 records remain.

## 3. Exploratory Data Analysis (EDA)

The EDA stage includes:

- Dataset inspection and exploration.
- Category distribution analysis.
- Selection of five target categories.
- Random sampling of 5,000 articles per category.
- Headline and description analysis.
- Text length analysis.
- Word frequency analysis.
- Missing values and duplicate detection.

## 4. Text Preprocessing

The preprocessing pipeline applies the following operations:

1. HTML entity decoding.
2. Unicode normalization.
3. HTML tag removal.
4. URL removal.
5. Lowercase conversion.
6. Number replacement using `numtoken`.
7. Accent removal.
8. Special character cleaning.
9. Whitespace normalization.
10. Duplicate and empty text removal.

The final cleaned dataset contains 24,989 records.

## 5. Data Splitting

The dataset is divided using stratified sampling with `random_state=42`.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 17,491 | 70% |
| Validation | 3,749 | 15% |
| Testing | 3,749 | 15% |
| **Total** | **24,989** | **100%** |

The notebook also checks for overlapping cleaned text between the splits.

## 6. Machine Learning Models

### 6.1 Multinomial Naive Bayes

The first model uses a Scikit-learn pipeline consisting of:

- TF-IDF Vectorizer.
- Maximum features: 20,000.
- Unigrams.
- English stop-word removal.
- `min_df=3`.
- `max_df=0.95`.
- `sublinear_tf=True`.
- Multinomial Naive Bayes with `alpha=2`.

### 6.2 Logistic Regression

The second classical model uses:

- TF-IDF Vectorizer.
- Maximum features: 20,000.
- Unigrams.
- English stop-word removal.
- `max_iter=1000`.
- `random_state=42`.
- `C=0.25`.

### 6.3 BiLSTM Neural Network

The neural model is implemented using TensorFlow and Keras.

Its architecture includes:

- TextVectorization layer.
- Maximum vocabulary size: 15,000.
- Sequence length: 100.
- Embedding dimension: 128.
- Bidirectional LSTM layer.
- Dropout regularization.
- Dense output layer.
- Softmax activation for five categories.

The final tuning stage compares:

- 32 LSTM units with 0.3 dropout.
- 64 LSTM units with 0.3 dropout.
- 64 LSTM units with 0.5 dropout.

The selected configuration uses 64 LSTM units and 0.3 dropout.

Training configuration:

- Optimizer: Adam.
- Learning rate: 0.001.
- Batch size: 64.
- Maximum epochs: 15.
- Early stopping patience: 2.

## 7. Model Evaluation

The models are evaluated using:

- Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1-score.
- Generalization Gap.

### Final Test Results

| Model | Training Accuracy | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.9144 | **0.8698** | 0.8725 | 0.8698 | **0.8699** |
| BiLSTM | 0.9737 | 0.8656 | 0.8661 | 0.8656 | 0.8657 |
| Logistic Regression | 0.9013 | 0.8538 | 0.8549 | 0.8538 | 0.8539 |

Multinomial Naive Bayes achieved the highest test accuracy and Macro F1-score in this experiment.

BiLSTM achieved the highest training accuracy, but also showed a larger generalization gap.

## 8. Error Analysis

The project includes error analysis to understand incorrect predictions.

Generated files include:

- `reports/error_analysis_examples.csv`
- `reports/final_error_analysis.csv`

The analysis includes:

- Original article text.
- Cleaned text.
- Actual category.
- Predicted category.
- Incorrect predictions.

Manual error type and explanation fields can be completed by reviewing the misclassified examples.

## 9. Streamlit Web Application

An interactive web application is generated using Streamlit.

The application allows users to:

1. Select one of the three trained models.
2. Enter a news headline and description.
3. Submit the text for classification.
4. View the predicted news category.
5. View confidence scores for all five categories.

The application supports:

- Naive Bayes.
- Logistic Regression.
- BiLSTM.

The displayed confidence is a model output and is not a guarantee that a prediction is correct.

### Run the Application

```bash
streamlit run app.py
```

The application requires the trained model files and metadata stored in the `models/` directory.

## 10. Installation and Execution

### Requirements

- Python 3.10+
- Jupyter Notebook or Google Colab.
- Packages listed in `requirements.txt`.
- Internet access for downloading the dataset.

### Clone the Repository

```bash
git clone https://github.com/maria7-web/NLP-Project-2026.git

cd NLP-Project-2026
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

1. Open the project notebook in Jupyter or Google Colab.
2. Execute the notebook cells in order.
3. Download and explore the dataset.
4. Perform preprocessing and data splitting.
5. Train the classical machine learning models.
6. Train and tune the BiLSTM model.
7. Evaluate all models.
8. Generate error analysis and visualizations.
9. Generate the Streamlit application.
10. Run the application using:

```bash
streamlit run app.py
```

## 11. Repository Structure

```text
NLP-Project-2026/
│
├── data/
│   ├── raw/
│   │   └── News_Category_Dataset_v3.json
│   │
│   └── processed/
│       ├── selected_news_25000.csv
│       ├── cleaned_news.csv
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── notebooks/
│   └── project_notebook.ipynb
│
├── models/
│   ├── tfidf_multinomial_nb.joblib
│   ├── tfidf_logistic_regression.joblib
│   ├── bilstm.keras
│   └── metadata.json
│
├── reports/
│   ├── error_analysis_examples.csv
│   ├── neural_tuning.csv
│   ├── final_results.csv
│   ├── three_models_comparison.csv
│   ├── final_error_analysis.csv
│   │
│   └── figures/
│       ├── figure2_validation_confusion_matrix.png
│       ├── figure2_validation_confusion_matrix_lr.png
│       ├── figure3_baseline_results.png
│       ├── neural_loss.png
│       ├── neural_accuracy.png
│       ├── test_BiLSTM.png
│       ├── accuracy_comparison.png
│       └── training_test_comparison.png
│
├── app.py
├── requirements.txt
├── AI_USE.md
├── CONTRIBUTIONS.md
└── README.md
```

## 12. Reproducibility

To ensure reproducibility:

- Fixed random states are used during sampling and splitting.
- Stratified splitting preserves category distribution.
- TensorFlow/Keras random seeds are configured.
- The same data splits are used for model comparison.

## 13. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Natural Language Processing
- TF-IDF
- Multinomial Naive Bayes
- Logistic Regression
- BiLSTM
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook
- Google Colab

## 14. Acknowledgements

This project was developed as part of the DS 450 Natural Language Processing course at Jordan University of Science and Technology (JUST).

Dataset source: [News Category Dataset v3 – Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
