import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
import shap
import matplotlib.pyplot as plt


def run_experiment_pipeline():
    print("1. Loading data...")
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("2. Defining temporary model...")
    model = LogisticRegression(max_iter=1000)

    print("3. Starting automatic parameter search (Grid Search)...")
    param_grid = {
        'C': [0.1, 1, 10],
        'solver': ['liblinear', 'lbfgs']
    }

    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='f1_macro')
    grid_search.fit(X_train, y_train)

    print("\n[+] Training completed! Best parameters found:")
    print(grid_search.best_params_)

    print("\n[+] BONUS: Generating Experiment Results Table...")
    results_df = pd.DataFrame(grid_search.cv_results_)
    display_columns = ['param_C', 'param_solver', 'mean_test_score', 'rank_test_score']
    clean_results = results_df[display_columns].sort_values(by='rank_test_score')
    print(clean_results.to_string(index=False))

    print("\n4. Testing the best model on Test data...")
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average='macro')

    print("\n--- Final Results ---")
    print(f"F1-Macro Score: {f1:.3f}")
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\n[+] BONUS: Generating SHAP Explainability Plot...")
    explainer = shap.Explainer(best_model, X_train)
    shap_values = explainer(X_test)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiment_pipeline()