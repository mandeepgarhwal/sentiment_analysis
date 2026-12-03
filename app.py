import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

model = load_model("simplernn_imdb.h5")

def decode_function(coded_data):
    return ' '.join(reverse_word_index.get(i-3, "?") for i in coded_data)

def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen= 500)
    return padded_review

def predict_sentiment(review):
    input_text = preprocess_text(review)
    prediction = model.predict(input_text)
    sentiment = "positive" if prediction[0][0] > 0.5 else "negative"
    return sentiment, prediction[0][0]

import streamlit as st

st.title("IMDB movie review sentiment analysis")
st.write("Enter a movie review to classify it as positive or negative")

user_input = st.text_area("movie review")

if st.button("classify"):
    sentiment, score = predict_sentiment(user_input)
    st.write(f"Movie review is {sentiment} with score {score*100 } ")
else:
    st.write("Please enter a review.")