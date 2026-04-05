import pandas as pd
from sklearn.model_selection import train_test_split
import re

# Load the IMDB dataset from the CSV file
df = pd.read_csv('IMDB Dataset.csv', encoding='latin-1')

# Split the data into Training set (80%) and Test set (20%)
# Note: We split it only once as required by the assignment
train_data, test_data = train_test_split(df, test_size=0.2, random_state=42)

# Print the first 5 rows of the Training set
print("--- Training Data (First 5 Rows) ---")
print(train_data.head())

# Print the first 5 rows of the Test set
print("\n--- Test Data (First 5 Rows) ---")
print(test_data.head())

# Function to clean the reviews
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
test_data['review_len'] = test_data['clean_text'].apply(lambda x: len(x.split()))

print(f"\nAverage review length in train: {train_data['review_len'].mean():.2f} words")


print("\nEncoding labels and Tokenizing text...")

# Label Encoding: Convert target to 1 (positive) and 0 (negative)
# This is required for calculating the F1-Score evaluation metric
label_map = {'positive': 1, 'negative': 0}
y_train = train_data['sentiment'].map(label_map).values
y_test = test_data['sentiment'].map(label_map).values

# Tokenization: Convert the clean string into a list of words (Bag of Words approach)
# Our Custom Naive Bayes model expects a list of tokens, NOT a TF-IDF matrix
X_train = train_data['clean_text'].apply(lambda x: x.split()).values
X_test = test_data['clean_text'].apply(lambda x: x.split()).values

print(f"Total training samples ready: {len(X_train)}")
print(f"Total test samples ready: {len(X_test)}")
print("Data Preparation is COMPLETE!")