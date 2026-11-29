import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('punkt_tab')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import numpy as np

# Initialize stopwords for English and the WordNet lemmatizer
STOP_WORDS = set(stopwords.words('english'))  # Use a set for faster lookup
LEMMATIZER = WordNetLemmatizer()

def preprocess_example(example):
    """
    Preprocess a single example for use with the Hugging Face datasets map method.

    Steps:
    1. Tokenize the text using NLTK's word tokenizer.
    2. Convert words to lowercase.
    3. Remove stopwords.
    4. Lemmatize words.

    Args:
    - example (dict): A dictionary containing a "text" field with the sentence to process.

    Returns:
    - dict: A dictionary with the text replaced by preprocessed tokens.
    """
    # Tokenize the text
    words = word_tokenize(example['text'])

    # Preprocess words: lowercase, remove stopwords, and lemmatize
    preprocessed_tokens = [
        LEMMATIZER.lemmatize(word.lower())
        for word in words
        if word.lower() not in STOP_WORDS
    ]

    # Return the updated example with tokens
    return {"tokens": preprocessed_tokens}
