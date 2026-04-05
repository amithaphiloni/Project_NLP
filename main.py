import data_prep
import model_evaluation

def main():
    print("\n--- Project NLP: Movie Success Prediction ---")

    y_train = data_prep.train_data['sentiment'].map({'positive': 1, 'negative': 0}).values
    y_test = data_prep.test_data['sentiment'].map({'positive': 1, 'negative': 0}).values

    X_train = data_prep.train_data['clean_text'].apply(lambda x: x.split()).values
    X_test = data_prep.test_data['clean_text'].apply(lambda x: x.split()).values

    model_evaluation.run_experiment_pipeline(X_train, y_train, X_test, y_test)

if __name__ == "__main__":
    main()