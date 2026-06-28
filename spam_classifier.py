import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
# Load the dataset
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

# Display the first 5 rows
print(df.head())
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 10 Rows:")
print(df.head(10))

print("\nMissing Values:")
print(df.isnull().sum())
# Convert labels into numbers
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

print("\nAfter Converting Labels:")
print(df.head())
# Separate input (message) and output (label)
X = df['message']
y = df['label']

print("\nFirst Email:")
print(X.iloc[0])

print("\nFirst Label:")
print(y.iloc[0])
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Messages:", len(X_train))
print("Testing Messages:", len(X_test))
# Create the TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert training and testing text into numerical features
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

print("\nTraining Feature Shape:")
print(X_train_features.shape)

print("\nTesting Feature Shape:")
print(X_test_features.shape)
# Create the Naive Bayes model
model = MultinomialNB()
# Train the model
model.fit(X_train_features, y_train)

print("\nModel trained successfully!")
# Predict using the test data
prediction = model.predict(X_test_features)

print("\nFirst 10 Predictions:")
print(prediction[:10])
# ---------------- STEP 10 ----------------
# Calculate the accuracy of the model

accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy:")
print(accuracy)
# ---------------- STEP 11 ----------------
# Test the model with your own email

new_email = [
    "Hi Viswa, are we meeting tomorrow at 10 AM?"
]

# Convert email into TF-IDF features
new_email_features = vectorizer.transform(new_email)

# Predict
result = model.predict(new_email_features)

# Display prediction
if result[0] == 1:
    print("\nPrediction: Spam Email")
else:
    print("\nPrediction: Ham Email")
# Save the trained model
joblib.dump(model, "spam_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and Vectorizer saved successfully!")


