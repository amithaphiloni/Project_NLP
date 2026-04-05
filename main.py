from data_prep import X_train, X_test, y_train, y_test
import model_evaluation


def main():
    print("\n" + "=" * 50)
    print("--- Project NLP: Movie Success Prediction ---")
    print("=" * 50)

    # The data is already fully cleaned, encoded, and tokenized in data_prep.py
    # We simply pass it directly to the evaluation pipeline

    model_evaluation.run_experiment_pipeline(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()