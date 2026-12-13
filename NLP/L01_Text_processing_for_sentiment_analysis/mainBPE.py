import torch
from datasets import load_dataset
from DatasetGenerator import MyDataset
from NLP.NlpCommon.VocabularyUtils import coverage

# Load dataset using its fully qualified name to avoid HfUriError
dataset = load_dataset("stanfordnlp/imdb")
import random
import itertools
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from common.torchDevice import DeviceHelper
from Tokenizer import coverage_analysis
from Tokenizer import tokenize_sentence
from ForestClassifier import trainRandomForestClassifier, bag_of_words, compute_vocabulary


def main():
    device = DeviceHelper._set_device_()

    # train_sents, valid_sents, train_targets, valid_targets, test_sents, test_targets = MyDataset()
    # train_tok_sents = [tokenize_sentence(' '.join(s)) for s in train_sents]
    # valid_tok_sents = [tokenize_sentence(' '.join(s)) for s in valid_sents]
    # test_tok_sents = [tokenize_sentence(' '.join(s)) for s in test_sents]

    # with open('./data/train.txt', 'w+') as tr:
    #     for s in train_tok_sents:
    #         print(' '.join(s), file=tr)

    # with open('./data/valid.txt', 'w+') as vl:
    #     for s in valid_tok_sents:
    #         print(' '.join(s), file=vl)

    # with open('./data/test.txt', 'w+') as ts:
    #     for s in test_tok_sents:
    #         print(' '.join(s), file=ts)

    # Lee únicamente train.txt y aprende 1.000 reglas de fusión (-s 1000 significa 1.000 merge operations,
    # lo que generará un vocabulario de aproximadamente 1.000 subpalabras + los caracteres individuales base).
    # subword-nmt learn-bpe -s 1000 < train.txt > bpe1000.codes
    # subword-nmt apply-bpe -c bpe1000.codes < train.txt > train.bpe.txt
    # subword-nmt apply-bpe -c bpe1000.codes < valid.txt > valid.bpe.txt
    # subword-nmt apply-bpe -c bpe1000.codes < test.txt > test.bpe.txt
    # Toma el archivo de reglas que acabas de generar (bpe1000.codes) y lo usa como diccionario de corte
    # para segmentar los tres conjuntos de datos (train, valid y test), guardando el resultado en .bpe.txt.
    # Para poder reconstruir el texto original (detokenizar):
    # Cuando el modelo de traducción o generación de texto termine de predecir tokens,
    # necesita saber si dos tokens iban juntos formando una sola palabra o separados por un espacio:
    # v@@ a -> Se unen quitando @@ -> va (una sola palabra).v a (sin @@) ->
    # Se mantienen separados -> v a (dos tokens independientes).

    # llegim els fitxers
    train_bpe_sents = []
    with open('./data/train.bpe.txt', 'r') as tr:
        for line in tr:
            train_bpe_sents.append(line.replace('\n','').split())

    valid_bpe_sents = []
    with open('./data/valid.bpe.txt', 'r') as vl:
        for line in vl:
            valid_bpe_sents.append(line.replace('\n','').split())

    test_bpe_sents = []
    with open('./data/test.bpe.txt', 'r') as ts:
        for line in ts:
            test_bpe_sents.append(line.replace('\n','').split())

    bpe_voc = compute_vocabulary(train_bpe_sents)
    cov = coverage(valid_bpe_sents, bpe_voc)
    print("Vocabulary size:", len(bpe_voc))
    print("Coverage tokenize:", cov)

    train_idx, valid_idx, test_idx = bag_of_words(
        [train_bpe_sents, valid_bpe_sents, test_bpe_sents], bpe_voc)

    _, _, train_targets, _, _, test_targets = MyDataset()
    trainRandomForestClassifier(train_targets=train_targets, test_targets=test_targets, train_idx=train_idx, test_idx=test_idx, SEED=0)




if __name__ == "__main__":
    main()