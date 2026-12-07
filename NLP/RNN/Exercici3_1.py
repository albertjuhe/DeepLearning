import torch
import torch.nn as nn


def main():
    # we will work with 10 input features
    NUM_FEATS = 10
    # and sequences of length 25
    SEQ_LEN = 25
    # and 5 samples per batch
    BATCH_SIZE = 5
    # and 128 neurons
    HIDDEN_SIZE = 128

    # Bidirectional RNN TODO
    bi_rnn = nn.RNN(NUM_FEATS, HIDDEN_SIZE, num_layers=3, bidirectional=True, batch_first=True)
    xt_bf = torch.randn( BATCH_SIZE, SEQ_LEN, NUM_FEATS)
    # forward xt_bf
    bi_ht, bi_state = bi_rnn(xt_bf)
    print('Bidirectional RNN layer >> bi_ht.shape: ', bi_ht.shape)
    print('Bidirectional RNN layer >> bi_state.shape: ', bi_state.shape)


if __name__ == '__main__':
    main()