import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
from timeit import default_timer as timer
from NLP.RNN.MyUnidirectionalRNN import MyUnidirectionalRNN


def main():
    torch.manual_seed(1)
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'
        torch.cuda.manual_seed_all(1)

    # To correctly assess the answer, we build an example RNN with 10 inputs and 32 neurons
    rnn = MyUnidirectionalRNN(10, 32)
    # Then we will forward some random sequences, each of length 15
    # 5 -> batch_size: Estás metiendo 5 secuencias a la vez en el lote.
    # 15 -> seq_len: Cada secuencia tiene 15 pasos de tiempo ($t_0, t_1, \dots, t_{14}$), como indica el comentario (each of length 15).
    # 10 -> num_feats (input_size): Cada elemento en cada paso de tiempo viene representado por un vector de 10 características, que coincide exactamente con el primer parámetro que le diste al crear la red: MyUnidirectionalRNN(10, 32).
    xt = torch.randn(5, 15, 10)
    # The returned tensor will be h[t]
    ht = rnn(xt)
    assert ht.shape[0] == 5 and ht.shape[1] == 15 and ht.shape[2] == 32, \
        'Something went wrong within the RNN :('
    print('Success! Output shape: {} sequences, each of length {}, each ' \
          'token with {} dims'.format(ht.shape[0], ht.shape[1], ht.shape[2]))

if __name__ == '__main__':
    main()