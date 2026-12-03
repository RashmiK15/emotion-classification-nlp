# Emotion Classification in NLP

## Overview
This project explores emotion classification in text using traditional machine learning and transformer-based approaches. The objective is to classify text into six emotion categories: sadness, joy, love, anger, fear, and surprise.

## Dataset
- **Source:** [Hugging Face – dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)
- **Training samples:** 16,000
- **Validation samples:** 2,000
- **Test samples:** 2,000
- **Emotion classes:** Sadness, Joy, Love, Anger, Fear, Surprise

## Methodology
1. Exploratory Data Analysis (EDA)
2. Data cleaning and preprocessing
3. TF-IDF feature extraction
4. Logistic Regression baseline model
5. Fine-tuning DistilBERT for sequence classification
6. Model evaluation and comparison

## Models and Technologies
- **Baseline model:** TF-IDF + Logistic Regression
- **Transformer model:** DistilBERT
- **Programming language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, PyTorch, Hugging Face Transformers
- **Tools:** Jupyter Notebook, Git

## Results

| Model | Test Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 86.20% | 79.32% |
| Fine-tuned DistilBERT | 91.70% | 87.31% |

DistilBERT outperformed the traditional machine learning baseline in both test accuracy and macro-F1 score.

## Evaluation
Model performance was evaluated using:
- Accuracy
- Precision
- Recall
- Macro-F1 score
- Confusion matrix

## Repository Structure

```text
emotion-classification-nlp/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_baseline.ipynb
│   └── 03_distilbert.ipynb
└── README.md
```
