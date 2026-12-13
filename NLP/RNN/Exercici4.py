import torch
import torch.nn as nn
import torch.nn.functional as F
from NLP.RNN.CharLSTM import CharLSTM
from NLP.RNN.textUtils import prepare_sequence, gen_text
from TrainCharLSTM import train


def main():

    with open('episode1_english.txt', 'r') as txt_f:
        training_data = [l.rstrip() for l in txt_f if l.rstrip() != '']

    training_data = '$'.join(training_data)

    # Idexem cada paraula de l'arxiu
    char2idx = {}
    for word in training_data:
        if word not in char2idx:
            char2idx[word] = len(char2idx)

    # girem perqeu primer estigui l'índex i després el caràcter
    idx2char = dict((v, k) for k, v in char2idx.items())
    VOCAB_SIZE = len(char2idx)
    RNN_SIZE = 1024
    MLP_SIZE = 2048
    SEQ_LEN = 50
    print('Number of found vocabulary tokens: ', VOCAB_SIZE)

    model = CharLSTM(VOCAB_SIZE, RNN_SIZE, MLP_SIZE)
    # ------- sense entrenar --------------------
    print(gen_text(model, 'Monica was ', char2idx, idx2char))

    # ------- PREPAREM ENTRENAMENT --------------------
    BATCH_SIZE = 64
    T = len(training_data)
    CHUNK_SIZE = T // BATCH_SIZE
    # let's first chunk the huge train sequence into BATCH_SIZE sub-sequences
    trainset = [training_data[beg_i:end_i] \
                for beg_i, end_i in zip(range(0, T - CHUNK_SIZE, CHUNK_SIZE),
                                        range(CHUNK_SIZE, T, CHUNK_SIZE))]
    print('Original training string len: ', T)
    print('Sub-sequences len: ', CHUNK_SIZE)

    train(
        model = model,
        device='cpu',
        vocab_size=VOCAB_SIZE,
        rnn_size=RNN_SIZE,
        mlp_size=MLP_SIZE,
        sql_len=SEQ_LEN,
        chunk_size=CHUNK_SIZE,
        char2idx=char2idx,
        trainset=trainset,
        idx2char=idx2char,
    )
    # entrenat
    print(gen_text(model, 'Monica was ', char2idx, idx2char))





if __name__ == '__main__':
    main()