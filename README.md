# Project NLP - Movie Sentiment Analysis

A Natural Language Processing project that predicts movie review sentiment (positive/negative) using a **custom-built Naive Bayes classifier** trained on the [IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).

## Overview

This project implements a complete NLP pipeline from scratch:

1. **Data Preparation** - Text cleaning, tokenization, and label encoding
2. **Custom Model** - Naive Bayes classifier with Laplace smoothing (no sklearn NB used)
3. **Evaluation & Optimization** - 5-Fold Cross-Validation, Grid Search over alpha hyperparameters, F1-Macro scoring
4. **Explainability** - Visualization of the most influential positive and negative words

## Project Structure

```
Project_NLP/
├── main.py               # Entry point - runs the full pipeline
├── data_prep.py          # Data loading, cleaning, tokenization, and feature engineering
├── model.py              # Custom Naive Bayes classifier implementation
├── model_evaluation.py   # Cross-validation, grid search, metrics, and explainability plot
├── requirements.txt      # Python dependencies
└── IMDB Dataset.csv      # Dataset (not included - see Setup)
```

## How It Works

### Data Preparation (`data_prep.py`)
- Loads the IMDB dataset (50K movie reviews)
- Splits into 80% train / 20% test
- Cleans text: lowercasing, HTML tag removal, non-alphabetic character removal
- Tokenizes reviews into word lists (Bag of Words)
- Encodes labels: `positive` -> 1, `negative` -> 0

### Custom Naive Bayes (`model.py`)
- Trains by counting word frequencies per class (positive/negative)
- Predicts using **log-probabilities** to prevent numerical underflow
- Applies **Laplace smoothing** (configurable alpha) to handle unseen words

### Evaluation Pipeline (`model_evaluation.py`)
- Wraps the custom model in a sklearn-compatible interface
- Runs **GridSearchCV** with 5-fold cross-validation over alpha values: `[0.1, 0.5, 1.0, 2.0, 5.0]`
- Reports F1-Macro score and full classification report
- Generates a horizontal bar chart showing the top words driving sentiment

## Setup

### Prerequisites
- Python 3.8+
- The [IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) CSV file placed in the project root

### Installation

```bash
git clone https://github.com/amithaphiloni/Project_NLP.git
cd Project_NLP
pip install -r requirements.txt
```

### Download the Dataset

Download `IMDB Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place it in the project root directory.

### Run

```bash
python main.py
```

## Output

The pipeline will print:
- Data preparation summary (sample counts, cleaning examples)
- Best hyperparameter (alpha) found via cross-validation
- Experiment results table comparing all alpha values
- Top 5 predictions vs actual labels
- F1-Macro score and full classification report
- A bar chart visualizing the most influential words for each sentiment class

## Technologies

- **Python** - Core language
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation
- **scikit-learn** - Cross-validation, grid search, and evaluation metrics
- **Matplotlib** - Explainability visualization

## Authors

- [Amith Aphiloni](https://github.com/amithaphiloni)
- [Ido Izraelov](https://github.com/idoizraelov)
- [Itay Izraelov](https://github.com/itay-izraelov)
- [Arik Moshav](https://github.com/ArikMoshav)
