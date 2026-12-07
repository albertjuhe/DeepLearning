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

    # The first RNN contains a single layer
    rnn1 = nn.RNN(NUM_FEATS, HIDDEN_SIZE)
    print(rnn1)

    # Now let's build a random input tensor to forward through it
    xt = torch.randn(SEQ_LEN, BATCH_SIZE, NUM_FEATS)
    ht, state = rnn1(xt)
    # ht -> es la sortida de la RNN, que conté les representacions ocultes per a cada pas de temps de la seqüència.
    # state -> és l'estat final de la RNN després de processar tota la seqüència, que pot ser utilitzat per inicialitzar l'estat de la RNN en la següent seqüència si es volen processar seqüències de manera contínua.
    print('Output h[t] tensor shape: ', ht.shape)
    print('Output state tensor shape: ', state.shape)

if __name__ == '__main__':
    main()