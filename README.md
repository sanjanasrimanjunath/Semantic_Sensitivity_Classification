# Semantic_Sensitivity_Classification

## 📌 Project Overview

This project focuses on classifying individual text tokens into three sensitivity categories: **Low, Medium, and High**, using Natural Language Processing (NLP) and Machine Learning techniques.

The system analyses textual features, extracts meaningful patterns using TF-IDF vectorization, and applies machine learning classification algorithms to predict the sensitivity level of each token.

## 🎯 Objectives

- Classify text tokens into Low, Medium, and High sensitivity levels.
- Apply NLP techniques for text preprocessing and feature extraction.
- Train and evaluate multiple machine learning classification models.
- Compare model performance using standard evaluation metrics.
- Identify the best-performing model for sensitivity classification.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **NLP:** TF-IDF Vectorization
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Google Colab

## 📂 Dataset Description

The project uses a labelled dataset containing 6,451 text tokens.

The dataset includes:
- `token`: Individual words or text tokens.
- `sensitivity_level`: Corresponding sensitivity category.

### Sensitivity Categories

| Category | Description |
|---|---|
| Low | Low-sensitivity tokens |
| Medium | Moderately sensitive tokens |
| High | High-sensitivity tokens |

### Dataset Distribution

| Category | Count |
|---|---:|
| Low | 2,984 |
| Medium | 2,040 |
| High | 1,427 |
| Total | 6,451 |

## ⚙️ Methodology

### 1. Data Preprocessing
- Loaded and explored the labelled dataset.
- Handled missing values and duplicate records.
- Standardized sensitivity labels.
- Encoded categorical labels into numerical values.

### 2. Feature Extraction

Implemented TF-IDF vectorization using:

- **Character-level TF-IDF:** Character n-grams ranging from 2 to 5.
- **Word-level TF-IDF:** Word unigrams and bigrams.

Both feature representations were combined using `FeatureUnion` to capture different textual patterns.

### 3. Train-Test Split

The dataset was divided into:
- Training set: 90%
- Testing set: 10%

Stratified splitting was used to maintain class distribution.

### 4. Machine Learning Algorithms

Five classification algorithms were implemented:

1. Logistic Regression
2. Linear Support Vector Machine (SVM)
3. Multinomial Naive Bayes
4. Complement Naive Bayes
5. SGD Classifier

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 📊 Model Performance

The following accuracy scores were obtained during model evaluation:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 50.31% |
| Linear SVM | 53.25% |
| Multinomial Naive Bayes | 52.32% |
| Complement Naive Bayes | 50.62% |
| SGD Classifier | 53.10% |

**Best Performing Model:** Linear Support Vector Machine (SVM), achieving 53.25% accuracy.

## 📈 Visualizations

The notebook includes:
- Sensitivity class distribution.
- Confusion matrices.
- Model accuracy comparison.
- Precision, recall, and F1-score comparison.

## 🚀 How to Run

1. Clone the repository:

```bash
git clone https://github.com/sanjanasrimanjunath/Semantic_Sensitivity_Classification.git
```

2. Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

3. Open `Sensitivity_Classification.ipynb` in Google Colab.

4. Upload the dataset.

5. Execute the notebook cells sequentially to perform preprocessing, feature extraction, model training, and evaluation.


