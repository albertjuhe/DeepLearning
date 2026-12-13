import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer
import numpy as np
from NLP.NlpCommon.VocabularyUtils import compute_vocabulary, coverage
from transformers import AutoTokenizer

stop_words = list(stopwords.words('english')) #About 150 stopwords
lemmatizer = WordNetLemmatizer()

def tokenize_sentence(sentence):
    return  nltk.word_tokenize(sentence)

def preprocess_sentence(sentence):
    return  [lemmatizer.lemmatize(word.lower()) for word in sentence if not word in stop_words]

def coverage_analysis(train_sents, valid_sents):
    vocabulary = compute_vocabulary(train_sents)
    cov = coverage(valid_sents, vocabulary)
    print("Vocabulary size:", len(vocabulary))
    print("Coverage split:", cov)

    # ' '.join(s) reconstruye el texto original: "This movie isn't good.".
    # tokenize_sentence: tokenitza pero amb una funcio que no elimina stopwords ni fa lemmatization.
    train_sents_token = [tokenize_sentence(' '.join(s)) for s in train_sents]
    valid_sents_token = [tokenize_sentence(' '.join(s)) for s in valid_sents]
    vocabulary = compute_vocabulary(train_sents_token)
    # vocabulary = reduce_vocabulary(vocabulary, 5000 )
    cov = coverage(valid_sents_token, vocabulary)
    print("Vocabulary size:", len(vocabulary))
    print("Coverage tokenize:", cov)

    train_sents_token_full = [preprocess_sentence(s) for s in train_sents_token]
    valid_sents_token_full = [preprocess_sentence(s) for s in valid_sents_token]
    vocabulary = compute_vocabulary(train_sents_token_full)
    print("Vocabulary size:", len(vocabulary))
    cov = coverage(valid_sents_token_full, vocabulary)
    print("Coverage tokenize:", cov)

def reduce_vocabulary(vocabulary,size=5000):
    sorted_vocab = sorted(vocabulary.items(), key=lambda x: x[1], reverse=True)
    items = sorted_vocab[:size]

    voc_dic = {}
    for items in items:
       voc_dic[items[0]] = items[1]

    return voc_dic


def tokenize_with_pretrained(model_name, sentences):
    # Load the tokenizer corresponding to the given model name.
    # This retrieves a pretrained tokenizer with its associated vocabulary and tokenization rules.
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Check if the sentences are provided as lists of tokens.
    # If so, join them into raw text strings (because the tokenizer expects plain text).
    if isinstance(sentences[0], list):
        sentences = [" ".join(s) for s in sentences]

    # Tokenize the sentences:
    # - 'padding=True' ensures all sequences are padded to the same length.
    # - 'truncation=True' limits sequences that are too long.
    # - 'max_length=512' sets the maximum allowed length of each tokenized sentence.
    encoded = tokenizer(sentences,
                        padding=True,
                        truncation=True,
                        max_length=512)

    # Convert the token IDs back into token strings.
    # This returns a list where each element corresponds to the tokenized representation of a sentence.
    return [tokenizer.convert_ids_to_tokens(ids) for ids in encoded["input_ids"]]

