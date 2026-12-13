import torch
from datasets import load_dataset
from DatasetGenerator import MyDataset

# Load dataset using its fully qualified name to avoid HfUriError
dataset = load_dataset("stanfordnlp/imdb")
import random
import itertools
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from common.torchDevice import DeviceHelper
from Tokenizer import compute_vocabulary, coverage
from transformers import AutoTokenizer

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


def main():
    device = DeviceHelper._set_device_()

    train_sents, valid_sents, train_targets, valid_targets, test_sents, test_targets = MyDataset()
    # Tokenize with BERT-base-uncased and XLM-RoBERTa-base
    bert_tokenized_train = tokenize_with_pretrained("bert-base-uncased", train_sents)
    # xlmr_tokenized_train = tokenize_with_pretrained("xlm-roberta-base", train_tok_sents)

    bert_tokenized_valid = tokenize_with_pretrained("bert-base-uncased", valid_sents)
    # xlmr_tokenized_valid = tokenize_with_pretrained("xlm-roberta-base", valid_tok_sents)

    bert_tokenized_test = tokenize_with_pretrained("bert-base-uncased", test_sents)
    # xlmr_tokenized_test = tokenize_with_pretrained("xlm-roberta-base", test_tok_sents)

    bert_vocabulary = compute_vocabulary(bert_tokenized_train)
    cov = coverage(bert_tokenized_valid, bert_vocabulary)
    print("Vocabulary size:", len(bert_vocabulary))
    print("Coverage tokenize:", cov)



if __name__ == "__main__":
    main()