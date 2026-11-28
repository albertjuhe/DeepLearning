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
from Tokenizer import coverage_analysis


def main():
    device = DeviceHelper._set_device_()

    train_sents, valid_sents, train_targets, valid_targets, test_sents, test_targets = MyDataset()
    coverage_analysis(train_sents, valid_sents)

if __name__ == "__main__":
    main()