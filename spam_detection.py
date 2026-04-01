import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset (small but enough)
data = {
    'message': [
        'Win money now', 'Hello how are you', 'Claim your prize',
        'Let’s meet tomorrow', 'Free entry in contest',
        'Call me later', 'Congratulations you won',
        'Are you coming today'
    ],
    'label': [1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.25, random_state=42
)

# Convert text to numbers
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test your own message
msg = ["Win a free iPhone now"]
msg_vec = vectorizer.transform(msg)
print("Prediction (1=Spam, 0=Not Spam):", model.predict(msg_vec))