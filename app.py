# ================================
# 1. Import Libraries
# ================================
import streamlit as st
import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt

# ================================
# 2. Load Dataset
# ================================
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# ================================
# 3. Preprocessing
# ================================
nltk.download('stopwords')

def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return ' '.join(words)

df['clean_message'] = df['message'].apply(clean_text)

# ================================
# 4. Vectorization
# ================================
cv = CountVectorizer()
X = cv.fit_transform(df['clean_message'])
y = df['label']

# ================================
# 5. Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 6. Model Training
# ================================
model = MultinomialNB()
model.fit(X_train, y_train)

# ================================
# 7. Predictions
# ================================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# ================================
# 8. Streamlit UI
# ================================
st.title("Spam Mail Classifier (NLP + Naive Bayes)")

st.write("### Model Performance")
st.write(f"Accuracy: {accuracy:.2f}")

# Confusion Matrix Plot
fig, ax = plt.subplots()
ax.imshow(cm)

for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, cm[i][j], ha="center", va="center")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")

st.pyplot(fig)

# ================================
# 9. User Input
# ================================
st.write("### Test Your Message")

input_msg = st.text_area("Enter your message:")

if st.button("Predict"):
    clean = clean_text(input_msg)
    vec = cv.transform([clean])
    result = model.predict(vec)[0]

    if result == "spam":
        st.error("This is SPAM")
    else:
        st.success("This is HAM (Not Spam)")