import torch
from datasets import load_dataset
from DatasetGenerator import MyDataset

import random
import itertools
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from common.torchDevice import DeviceHelper
from Tokenizer import compute_vocabulary, tokenize_sentence,tokenize_with_pretrained
from transformers import AutoTokenizer
from sklearn.ensemble import RandomForestClassifier

def idx_voc(tok_voc):
    f = {}
    for n, item in enumerate(tok_voc):
        f[item] = n

    return f

def bag_of_words(splits,voc):
  voc = idx_voc(voc)
  bow_splits = []
  for split in splits:
    bow = []
    for sent in split:
      vector = [0] * len(voc)
      for s in sent:
        try:
          vector[voc[s]] += 1
        except:
          vector[voc['<unk>']] += 1
      bow.append(vector)
    bow_splits.append(bow)

  return bow_splits

def get_accuracy(preds,labels):
    return sum([p == l for p,l in zip(preds,labels)])/len(preds)*100

def preprocess_data(data):
    # Check if the data is sparse (i.e., has a toarray() method)
    if hasattr(data, "toarray"):
        return data.toarray()
    else:
        return np.array(data, dtype='float')

def trainRandomForestClassifier(train_targets, test_targets, train_idx, test_idx, SEED):
    # Preprocess both train and test data
    train_idx = preprocess_data(train_idx)
    test_idx = preprocess_data(test_idx)

    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=SEED)
    clf.fit(train_idx, train_targets)

    preds = clf.predict(test_idx)
    print('Accuracy', get_accuracy(preds, test_targets), '%')