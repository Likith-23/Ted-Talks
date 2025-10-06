# --- Setup and Library Imports ---
import sys # Imports the 'sys' module, which provides access to system-specific parameters and functions, primarily used here for sys.exit().
import pandas as pd # Imports the popular 'pandas' library for data manipulation and analysis, aliasing it as 'pd'.
from sklearn.model_selection import train_test_split # Imports the 'train_test_split' function from scikit-learn to divide data into training and testing sets.
from sklearn.feature_extraction.text import TfidfVectorizer # Imports 'TfidfVectorizer' to convert text into numerical features using the TF-IDF method.
from sklearn.naive_bayes import MultinomialNB # Imports the 'MultinomialNB' (Multinomial Naive Bayes) classifier, a common model for text classification.
from sklearn.metrics import accuracy_score, classification_report # Imports functions to evaluate the model's performance.
import os # Imports the 'os' module, which provides a way of interacting with the operating system, used here for checking the current directory.

# --- Working Directory Check ---
print("Current working directory:", os.getcwd()) # Prints the current directory where the script is running. This is helpful for debugging file paths.

# --- Data Loading ---
# Load data
try: # Starts a 'try' block to handle potential errors during file loading.
    fake_data = pd.read_csv("C:/Users/likith sai raj/Desktop/Ted Talks/Ted project 2/Fake.csv") # Attempts to load the 'Fake.csv' file into a pandas DataFrame.
    true_data = pd.read_csv("C:/Users/likith sai raj/Desktop/Ted Talks/Ted project 2/True.csv") # Attempts to load the 'True.csv' file into a pandas DataFrame.
except FileNotFoundError: # Catches the specific 'FileNotFoundError' if the files are not found at the specified path.
    print("Error: Make sure 'True.csv' and 'Fake.csv' are in the same directory as this script.") # Prints an error message.
    sys.exit() # Terminates the script execution cleanly due to the missing files.

# --- Data Preprocessing and Labeling ---
# Label the datasets correctly
fake_data['label'] = 0 # Creates a new column 'label' in the fake data and assigns the value 0 to all rows (representing 'Fake News').
true_data['label'] = 1 # Creates a new column 'label' in the true data and assigns the value 1 to all rows (representing 'True News').

# Combine and shuffle
data = pd.concat([true_data, fake_data]).dropna(subset=['text']) # Combines the true and fake DataFrames into a single 'data' DataFrame and removes any rows where the 'text' column is missing.
data = data.sample(frac=1, random_state=42).reset_index(drop=True) # Randomly shuffles all rows in the 'data' DataFrame (frac=1 means 100% of data) and resets the index.

# --- Data Splitting ---
# Split
X = data['text'] # Assigns the text content (features) to the variable X.
y = data['label'] # Assigns the corresponding labels (target variable) to the variable y.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # Splits the data into 80% for training and 20% for testing, ensuring the split is reproducible (random_state=42).

# --- Feature Vectorization (Text to Numbers) ---
# Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7) # Initializes the TF-IDF vectorizer, ignoring common English stop words and terms that appear in more than 70% of the documents (max_df=0.7).
X_train_vectorized = vectorizer.fit_transform(X_train) # Fits the vectorizer on the training text data (learns the vocabulary) and transforms the text into a numerical TF-IDF matrix.
X_test_vectorized = vectorizer.transform(X_test) # Transforms the test text data into a numerical TF-IDF matrix using the vocabulary learned from the training data.

# --- Model Training ---
# Train model
model = MultinomialNB() # Initializes the Multinomial Naive Bayes classification model.
model.fit(X_train_vectorized, y_train) # Trains the Naive Bayes model using the vectorized training data (features) and their corresponding labels.

# --- Model Evaluation ---
# Evaluate
predictions = model.predict(X_test_vectorized) # Uses the trained model to make predictions on the vectorized test data.
print("Accuracy:", accuracy_score(y_test, predictions)) # Calculates and prints the overall accuracy of the model on the test set.
print("\nClassification Report:\n", classification_report(y_test, predictions)) # Calculates and prints a detailed report showing precision, recall, and F1-score for each class (0 and 1).

# --- Prediction Function ---
# Predict function
def predict_fake_news(text, model, vectorizer): # Defines a function that takes an article text, the trained model, and the vectorizer as input.
    text_vectorized = vectorizer.transform([text]) # Transforms the single input text into a numerical vector using the *same* fitted vectorizer.
    prediction = model.predict(text_vectorized) # Gets the model's prediction (0 or 1) for the vectorized input text.
    return "Fake News" if prediction[0] == 0 else "True News" # Returns a human-readable string based on the model's numerical prediction.

# --- Example Usage ---
# Example usage
sample_article = "The world is on the brink of a new era of space exploration, with new technology making it easier than ever to reach for the stars." # Defines the first example article.
print("\nPrediction for sample article 1:", predict_fake_news(sample_article, model, vectorizer)) # Calls the function to predict the label for the first sample and prints the result.

sample_article2 = "Pigeons Form Labor Union, Demand Paid Vacation and Wi-Fi in City Parks" # Defines the second example article.
print("\nPrediction for sample article 2:", predict_fake_news(sample_article2, model, vectorizer))