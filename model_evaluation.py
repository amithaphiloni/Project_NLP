import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, classification_report
from sklearn.base import BaseEstimator, ClassifierMixin
from model import NaiveBayesClassifier


# Wrapper class to make our custom model work with sklearn tools
class CustomNBWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.model = None

    def fit(self, X, y):
        # Initialize and train our custom Naive Bayes model
        self.model = NaiveBayesClassifier(alpha=self.alpha)
        self.model.train(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        # Use our custom model to make predictions
        return self.model.predict(X)


def run_experiment_pipeline(X_train, y_train, X_test, y_test):
    print("\n=== Starting Evaluation & Optimization Pipeline ===")

    base_model = CustomNBWrapper()

    # Requirement 6.c: Test different hyperparameters (alpha values)
    param_grid = {
        'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]
    }

    # Requirement 6.a: 5-Fold Cross Validation and Grid Search
    # scoring='f1_macro' meets the quality metric requirement
    grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid, cv=5, scoring='f1_macro')
    grid_search.fit(X_train, y_train)

    print("\n[+] Training completed! Best parameters found:")
    print(grid_search.best_params_)

    # Requirement 6.g: Present experiment results in a DataFrame
    results_df = pd.DataFrame(grid_search.cv_results_)
    clean_results = results_df[['param_alpha', 'mean_test_score', 'rank_test_score']].sort_values(by='rank_test_score')
    print("\n[+] Experiment Results Table:")
    print(clean_results.to_string(index=False))

    # Requirement 4 & 5: Predict on test set using the best model
    # Note: GridSearchCV automatically retrains the best model on the entire train set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)


    #Print the first 5 predictions (Requirement Part 5)

    print("\n[+] Top 5 Predictions vs Actual Labels (Test Set):")
    for i in range(5):
        print(f"Review {i + 1} -> Predicted: {y_pred[i]}, Actual: {y_test[i]}")

    # Requirement 5: Evaluate the model
    f1 = f1_score(y_test, y_pred, average='macro')

    print("\n--- Final Results ---")
    print(f"F1-Macro Score: {f1:.3f}")
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred))

    # Requirement 6.f: Explainability - Understanding important features
    print("\n[+] Generating Custom Model Explainability Plot...")

    nb_model = best_model.model
    pos_words = nb_model.pos_word_counts
    neg_words = nb_model.neg_word_counts

    word_scores = {}
    all_words = set(list(pos_words.keys()) + list(neg_words.keys()))

    # Calculate sentiment ratio for words that appear more than 500 times (to ignore rare words)
    for word in all_words:
        p_count = pos_words.get(word, 0)
        n_count = neg_words.get(word, 0)
        if p_count + n_count > 500:
            word_scores[word] = p_count / (p_count + n_count)

    # Sort words by score (0 = very negative, 1 = very positive)
    sorted_words = sorted(word_scores.items(), key=lambda x: x[1])
    top_neg = sorted_words[:10]
    top_pos = sorted_words[-10:]

    words = [w[0] for w in top_neg] + [w[0] for w in top_pos]
    scores = [w[1] for w in top_neg] + [w[1] for w in top_pos]

    # Plot the results
    plt.figure(figsize=(10, 6))
    colors = ['red' if s < 0.5 else 'blue' for s in scores]
    plt.barh(words, scores, color=colors)
    plt.axvline(0.5, color='black', linestyle='--')
    plt.title("Top Words Driving Sentiment (Custom Explainability)")
    plt.xlabel("Sentiment Ratio (0 = Negative, 1 = Positive)")
    plt.tight_layout()
    plt.show()