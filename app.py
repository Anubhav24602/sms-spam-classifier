
import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Page configuration
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩",
    layout="centered"
)

# Download required NLTK resources
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    return True

download_nltk()

# Text preprocessing
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    words = nltk.word_tokenize(text)

    words = [
        word for word in words
        if word.isalnum()
    ]

    words = [
        word for word in words
        if word not in stopwords.words("english")
        and word not in string.punctuation
    ]

    words = [ps.stem(word) for word in words]

    return " ".join(words)

# Load your trained model and vectorizer
@st.cache_resource
def load_models():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer

model, vectorizer = load_models()

# Application interface
st.title("📩 SMS Spam Classifier")

st.write(
    "Enter your SMS message below "
    "to identify whether it is Spam or Ham."
)

message = st.text_area(
    "Enter your message:",
    placeholder="Type your SMS message here..."
)

if st.button("Predict", type="primary"):

    if message.strip():

        transformed_message = transform_text(message)

        vector_input = vectorizer.transform(
            [transformed_message]
        )

        prediction = model.predict(vector_input)[0]

        if prediction == 1:
            st.error("🚨 Spam Message!")

        else:
            st.success("✅ Ham Message - Not Spam!")

    else:
        st.warning("Please enter a message.")
