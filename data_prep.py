import pandas as pd
from sklearn.model_selection import train_test_split
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the IMDB dataset from the CSV file
df = pd.read_csv('IMDB Dataset.csv')

# Split the data into Training set (80%) and Test set (20%)
# Note: We split it only once as required by the assignment
train_data, test_data = train_test_split(df, test_size=0.2, random_state=42)

# Print the first 5 rows of the Training set
print("--- Training Data (First 5 Rows) ---")
print(train_data.head())

# Print the first 5 rows of the Test set
print("\n--- Test Data (First 5 Rows) ---")
print(test_data.head())

#Function to clean the reviews
def clean_review(text):
    # Convert all text to lowercase
    text = text.lower()
    # Remove HTML tags like <br />
    text = re.sub(r'<br\s*/?>', ' ', text)
    # Remove everything that is not an English letter or a space
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove extra white spaces between words
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\nCleaning the text... ")

# Apply the cleaning function to both datasets
# We create a new column 'clean_text' so we don't lose the original text yet
train_data['clean_text'] = train_data['review'].apply(clean_review)
test_data['clean_text'] = test_data['review'].apply(clean_review)

# Show 2 examples BEFORE and AFTER cleaning
print("\n---Before and After ---")
for i in range(2):
    print(f"\nExample {i+1}:")
    print(f"Original: {train_data['review'].iloc[i]}")
    print(f"Cleaned:  {train_data['clean_text'].iloc[i]}")

    # Bonus: Feature Engineering - Length of the review
    # We count how many words are in each clean review
    train_data['review_len'] = train_data['clean_text'].apply(lambda x: len(x.split()))
    test_data['clean_text_len'] = test_data['review'].apply(lambda x: len(x.split()))

    print(f"Average review length in train: {train_data['review_len'].mean():.2f} words")



    #Initialize the TF-IDF Vectorizer
    #We limit to the top 5000 most frequent words so the computer runs it faster
    vectorizer = TfidfVectorizer(max_features=5000)

    print("\nConverting clean text to a mathematical matrix (TF-IDF)...")

    # Learn the vocabulary from the training set and transform it into a matrix
    # IMPORTANT: We use fit_transform() ONLY on the training data
    X_train = vectorizer.fit_transform(train_data['clean_text'])

    # Transform the test set based on the vocabulary we already learned
    # IMPORTANT: We use transform() (without fit) on the test data
    X_test = vectorizer.transform(test_data['clean_text'])

    # Save the true answers (labels) in separate variables
    # 'sentiment' is the column that says "positive" or "negative"
    y_train = train_data['sentiment']
    y_test = test_data['sentiment']

    # Print the shape of our new matrices to verify it worked
    print(f"Training matrix shape: {X_train.shape}")
    print(f"Test matrix shape: {X_test.shape}")
    print("Feature Engineering is COMPLETE!")