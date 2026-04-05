from model import NaiveBayesClassifier
import data_prep # This runs the cleaning and splitting
import numpy as np

def main():
    print("\n--- Project NLP: Movie Success Prediction ---")

    # 1. Preparing the data for our model
    # Convert 'positive'/'negative' to 1/0
    y_train = data_prep.train_data['sentiment'].map({'positive': 1, 'negative': 0}).values
    y_test = data_prep.test_data['sentiment'].map({'positive': 1, 'negative': 0}).values

    # Tokenize (split sentences into lists of words)
    X_train = data_prep.train_data['clean_text'].apply(lambda x: x.split()).values
    X_test = data_prep.test_data['clean_text'].apply(lambda x: x.split()).values

    # 2. Training (Your part)
    clf = NaiveBayesClassifier(alpha=1.0)
    print("Training the Naive Bayes model from scratch...")
    clf.train(X_train, y_train)

    # 3. Prediction
    print("Predicting on test set...")
    preds = clf.predict(X_test)

    # 4. Evaluation (Results)
    accuracy = np.mean(preds == y_test)
    print(f"\nFinal Accuracy: {accuracy:.2%}")

if __name__ == "__main__":
    main()