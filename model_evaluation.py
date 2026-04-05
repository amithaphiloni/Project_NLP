import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, classification_report
from sklearn.base import BaseEstimator, ClassifierMixin
from model import NaiveBayesClassifier


class CustomNBWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.model = None

    def fit(self, X, y):
        self.model = NaiveBayesClassifier(alpha=self.alpha)
        self.model.train(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.model.predict(X)


def run_experiment_pipeline(X_train, y_train, X_test, y_test):
    print("\n=== Starting Evaluation & Optimization Pipeline ===")

    base_model = CustomNBWrapper()

    param_grid = {
        'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]
    }

    grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid, cv=5, scoring='f1_macro')
    grid_search.fit(X_train, y_train)

    print("\n[+] Training completed! Best parameters found:")
    print(grid_search.best_params_)

    results_df = pd.DataFrame(grid_search.cv_results_)
    clean_results = results_df[['param_alpha', 'mean_test_score', 'rank_test_score']].sort_values(by='rank_test_score')
    print("\n[+] Experiment Results Table:")
    print(clean_results.to_string(index=False))

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average='macro')

    print("\n--- Final Results ---")
    print(f"F1-Macro Score: {f1:.3f}")
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\n[+] Generating Custom Model Explainability Plot...")

    nb_model = best_model.model
    pos_words = nb_model.pos_word_counts
    neg_words = nb_model.neg_word_counts

    word_scores = {}
    all_words = set(list(pos_words.keys()) + list(neg_words.keys()))
    for word in all_words:
        p_count = pos_words.get(word, 0)
        n_count = neg_words.get(word, 0)
        if p_count + n_count > 500:
            word_scores[word] = p_count / (p_count + n_count)

    sorted_words = sorted(word_scores.items(), key=lambda x: x[1])
    top_neg = sorted_words[:10]
    top_pos = sorted_words[-10:]

    words = [w[0] for w in top_neg] + [w[0] for w in top_pos]
    scores = [w[1] for w in top_neg] + [w[1] for w in top_pos]

    plt.figure(figsize=(10, 6))
    colors = ['red' if s < 0.5 else 'blue' for s in scores]
    plt.barh(words, scores, color=colors)
    plt.axvline(0.5, color='black', linestyle='--')
    plt.title("Top Words Driving Sentiment (Custom Explainability)")
    plt.xlabel("Sentiment Ratio (0 = Negative, 1 = Positive)")
    plt.tight_layout()
    plt.show()