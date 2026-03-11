import pandas as pd
import numpy as np
import streamlit as st
import pickle
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
nltk.download('punkt')
nltk.download('stopwords')

from sklearn.feature_extraction.text import TfidfVectorizer

# Loading the dataset
data = pd.read_csv("crsa_reviews_dataset.csv") 

#to clean text and removing any punctuations in dataset
def preprocess_input(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text) 
    return text

#tfidf for tokenization and stop word remolval internally
tfidf = TfidfVectorizer(lowercase=True)  
X = tfidf.fit_transform(data['Review'].apply(preprocess_input))
y = data['Sentiment']

#training and testing and spliting data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# for creating a model and training 
model = MultinomialNB()
model.fit(X_train, y_train)

# to predict,evaluate, accuracy
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

#using pickle
import pickle

# for Saving the model
with open('sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# for Saving vectorizer
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)


stop_words = set(stopwords.words('english'))

# Load model and vectorizer
with open('sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

#using streamlit for displaying on web
st.title("Customer Review Sentiment Analyzer")

#for user input
user_input = st.text_area("Enter your review:")

def preprocess_input(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text
# to predict the sentiment of given review
if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.write("Please enter some text!")
    else:
        processed = preprocess_input(user_input)
        vect = tfidf.transform([processed])
        prediction = model.predict(vect)
        st.write("Predicted Sentiment:", prediction[0])
