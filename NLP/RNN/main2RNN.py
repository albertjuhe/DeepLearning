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

    # 2 Layer RNN
    rnn2 = nn.RNN(NUM_FEATS, HIDDEN_SIZE, num_layers=2)
    xt = torch.randn(SEQ_LEN, BATCH_SIZE, NUM_FEATS)
    ht, state = rnn2(xt)
    print('RNN 2 layers >> ht.shape: ', ht.shape)
    print('RNN 2 layers >> state.shape: ', state.shape)

    # Batch Size first RNN
    xt_bf = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATS)
    rnn3 = nn.RNN(NUM_FEATS, HIDDEN_SIZE, num_layers=2, batch_first=True)
    ht, state = rnn3(xt_bf)
    print('RNN 2 layers, batch_first >> ht.shape: ', ht.shape)
    print('RNN 2 layers, batch_first >> state.shape: ', state.shape)

if __name__ == '__main__':
    main()