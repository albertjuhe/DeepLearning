import torch
from common.torchDevice import DeviceHelper
from Tokenizer import compute_vocabulary, tokenize_sentence
from ForestClassifier import bag_of_words, trainRandomForestClassifier
from DatasetGenerator import MyDataset

def main():
    device = DeviceHelper._set_device_()

    train_sents, valid_sents, train_targets, valid_targets, test_sents, test_targets = MyDataset()

    train_sents_token = [tokenize_sentence(' '.join(s)) for s in train_sents]
    valid_sents_token = [tokenize_sentence(' '.join(s)) for s in valid_sents]
    test_sents_token = [tokenize_sentence(' '.join(s)) for s in test_sents]
    tok_voc = compute_vocabulary(train_sents_token)

    train_idx,valid_idx,test_idx = bag_of_words([train_sents_token,valid_sents_token,test_sents_token], tok_voc)

    # RandomForestClassifier mide el sentimiento (0=negativo, 1=positivo) de las reseñas de películas
    trainRandomForestClassifier(train_targets=train_targets, test_targets=test_targets, train_idx=train_idx, test_idx=test_idx, SEED=0)

if __name__ == "__main__":
    main()