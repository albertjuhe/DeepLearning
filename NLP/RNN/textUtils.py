import torch
import torch.nn as nn
import torch.nn.functional as F

RNN_SIZE = 1024
MLP_SIZE = 2048

def prepare_sequence(seq, char2idx, onehot=True):
    # convert sequence of words to indices
    idxs = [char2idx[c] for c in seq]
    idxs = torch.tensor(idxs, dtype=torch.long)
    if onehot:
      # conver to onehot (if input to network)
      ohs = F.one_hot(idxs, len(char2idx)).float()
      return ohs
    else:
      return idxs

def gen_text(model, seed, char2idx, idx2char, num_chars=150):
  model.eval()
  # Here we don't need to train, so the code is wrapped in torch.no_grad()
  with torch.no_grad():
      inputs = prepare_sequence(seed, char2idx)
      # fill the RNN memory with the seed sentence
      seed_pred, state = model(inputs.unsqueeze(0))
      # now begin looping with feedback char by char from the last prediction
      preds = seed
      curr_pred = torch.argmax(seed_pred[-1, :])
      curr_pred = idx2char[curr_pred.item()]
      preds += curr_pred
      for _ in range(num_chars):

        # TODO: Get the next char prediction from the model given the current prediction and current state
        inputs =  prepare_sequence(curr_pred, char2idx)
        curr_pred, state = model(inputs.unsqueeze(0), state)

        curr_pred = torch.argmax(curr_pred[-1, :])
        curr_pred = idx2char[curr_pred.item()]
        if curr_pred == '$':
          # special token to add newline char
          preds += '\n'
        else:
          preds += curr_pred
      return preds