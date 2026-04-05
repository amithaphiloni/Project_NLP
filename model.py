import numpy as np

class NaiveBayesClassifier:
    def __init__(self, alpha= 1.0):
        """
        intializing the model
        there may be words that will be  seen for the first time
        alpha -helps the model to solve that problem that the predict will give us 0 probability by adding the parameter alpha

        """
        self.alpha = alpha
        # dictionaries that have the positive and negetive words
        self.pos_word_counts = {}
        self.neg_word_counts = {}
        # counters of the positive nad the negetive reviews
        self.pos_review_count = 0
        self.neg_review_count = 0

    def train(self, X, y):
           """
           Counting how many times each word showed for positive and negative review.
           X = The data of the reviews
           y = The labels of the reviews
           """
           print("Starting training process...")
           for review, label in zip(X, y):
               if label == 1:  # positive review
                   self.pos_review_count += 1
                   for word in review:
                       self.pos_word_counts[word] = self.pos_word_counts.get(word, 0) + 1
               else:  # negative review
                   self.neg_review_count += 1
                   for word in review:
                       self.neg_word_counts[word] = self.neg_word_counts.get(word, 0) + 1

           print(
               f"Training finished! Found {len(self.pos_word_counts)} positive words and {len(self.neg_word_counts)} negative words.")

    def predict(self, X):
        """
        Calculates the probability of each review and predicts its label.
        Uses log probabilities to avoid underflow.
        Underflow - when we multiply many times fractions and we get such a small number that
        the computer sees it as 0
        we solve it by using the log function
        X = List of reviews to classify
        self = "the memory / the brain we are working on"
        Returns a numpy array of predicitons
        """
        #Pre-calculation for Laplace Smoothing
        """
        Laplace Smoothing = A trick to solve the problem of unseen words to have type of "fake"(at least 1 ) value
        because unseen words probabilty = 0
        we calculate the total number of words in each class (Positive/Negative)
        """
        total_pos_words = sum(self.pos_word_counts.values())
        total_neg_words = sum(self.neg_word_counts.values())

        # Combine all unique words from both positive and negative dictionaries
        # we use a set because we dont want duplicates
        all_unique_words = set(list(self.pos_word_counts.keys()) + list(self.neg_word_counts.keys()))
        # The 'vocab_size' represents the total number of unique features (V).
        # This is a critical parameter for the Laplace Smoothing formula.
        vocab_size = len(all_unique_words)

        # The 'Prior' is the baseline probability of a class before looking at the words.
        # For example, if 80% of reviews are positive, the model starts with a bias toward 'Positive'.
        total_reviews = self.pos_review_count + self.neg_review_count
        log_prior_pos = np.log(self.pos_review_count / total_reviews)
        log_prior_neg = np.log(self.neg_review_count / total_reviews)
        # Initialize a list to hold the final predicted labels (0 or 1)
        predictions = []

       #classifcation process , run on the loop and understand which class each review in X
        for review in X:
            # Initialize the class scores with the log-prior probabilities.
            # to prevent underflow
            pos_score = log_prior_pos
            neg_score = log_prior_neg

            for word in review:
                # Iterate through every word in the current review
                # We calculate the probability of the word given the class: P(word|class).
                # Formula: (word_count + alpha) / (total_words_in_class + alpha * vocab_size)
                word_pos_count = self.pos_word_counts.get(word, 0)
                # Update Positive Score:
                # We fetch the word count from our dict
                # If the word is unknown, .get(word, 0) returns 0.
                # the main formula, we are using += and not *= because of log rules
                #            ---------------Numerator ------------  --------------- Denominator -------------
                pos_score += np.log((word_pos_count + self.alpha) / (total_pos_words + self.alpha * vocab_size))

                # Update Negative Score
                word_neg_count = self.neg_word_counts.get(word, 0)
                neg_score += np.log((word_neg_count + self.alpha) / (total_neg_words + self.alpha * vocab_size))

            # The final disicion
            if pos_score > neg_score:
                predictions.append(1)
            else:
                predictions.append(0)

        return np.array(predictions)