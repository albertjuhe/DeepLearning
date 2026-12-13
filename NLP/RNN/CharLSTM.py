import torch
import torch.nn as nn

class CharLSTM(nn.Module):

    def __init__(self, vocab_size, rnn_size, mlp_size):
        super().__init__()
        self.rnn_size = rnn_size

        # TODO: Define the LSTM
        self.lstm = nn.LSTM(vocab_size, rnn_size, batch_first=True)

        self.dout = nn.Dropout(0.4)

        # TODO: Create an MLP with a hidden layer of mlp_size neurons that maps
        # from the RNN hidden state space to the output space of vocab_size
        self.mlp = nn.Sequential(
          nn.Linear(rnn_size, mlp_size),
          nn.ReLU(),
          nn.Dropout(0.4),
          nn.Linear(mlp_size, vocab_size),
          nn.LogSoftmax(dim=-1)
        )

    def forward(self, sentence, state=None):
        bsz, slen, vocab = sentence.shape
        ht, state = self.lstm(sentence, state)
        ht = self.dout(ht)
        h = ht.contiguous().view(-1, self.rnn_size)
        logprob = self.mlp(h)

        return logprob, state