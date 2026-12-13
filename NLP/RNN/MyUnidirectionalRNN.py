import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
from timeit import default_timer as timer

class MyUnidirectionalRNN(nn.Module):

  def __init__(self, num_feats, rnn_size=128):
    super().__init__()
    self.rnn_size = rnn_size

    # Definition of the RNN parameters with the use of Linear layers:

    # Define the input activation matrix W
    self.W = nn.Linear(num_feats, rnn_size, bias=False)

    # TODO: Define the hidden activation matrix U
    self.U = nn.Linear(in_features=rnn_size, out_features =rnn_size, bias=False)

    # Define the bias
    self.b = nn.Parameter(torch.zeros(1, rnn_size))

  def forward(self, x, state=None):
    # Assuming x is of shape [batch_size, seq_len, num_feats]
    # shape 0 -> batch_size
    # shape 1 -> seq_lens -> cuants passos de temps tens, paraules d'una frase
    # shape 2 -> num_feats -> mida embeding
    # interpreatció xs
    # i tu batch tiene 5 frases:
    # Frase 0: "El gato come pescado..."
    # Frase 1: "Me gusta mucho programar..."
    # Frase 2: "Hoy hace buen tiempo..."
    # Frase 3: "La red neuronal aprende..."
    # Frase 4: "Mañana tenemos el examen..."
    # Entonces xs[0] contiene la 1.ª palabra de las 5 frases a la vez:
    # Fila 0 -> "El", Fila 1 -> "Me", Fila 2 -> "Hoy", Fila 3 -> "La", Fila 4 -> "Mañana"
    xs = torch.chunk(x, x.shape[1], dim=1)
    hts = []
    if state is None:
      state = self.init_state(x.shape[0])
    ht = state
    for xt in xs:
      # turn x[t] into shape [batch_size, num_feats] to be projected
      xt = xt.squeeze(1)
      # RNN formulation
      ht = F.tanh(self.W(xt) + self.U(ht) + self.b)
      # give the temporal dimension back to h[t] to be cated
      hts.append(ht.unsqueeze(1))
    hts = torch.cat(hts, dim=1)
    return hts

  def init_state(self, batch_size):
    return torch.zeros(batch_size, self.rnn_size)
