from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch

def collate_batch(batch, vocab):
    """
    Collate function to prepare batches for the DataLoader.

    Args:
    - batch (list of dict): A batch of examples, where each example is a dictionary
                            containing "tokens" (list of str) and "label" (int or float).

    Returns:
    - padded_texts (torch.Tensor): A tensor of shape (batch_size, max_seq_length) with
                                   token indices padded to the same length.
    - labels (torch.Tensor): A tensor of shape (batch_size,) with labels as float values.
    """
    # Define processing pipelines for text and labels
    text_pipeline = lambda tokens: vocab(tokens)  # Convert tokens to indices using the vocabulary
    label_pipeline = lambda label: torch.tensor(label, dtype=torch.float)  # Convert labels to float tensors

    # Apply pipelines to create tensors for texts and labels
    text_tensors = [torch.tensor(text_pipeline(item["tokens"])) for item in batch]
    label_tensors = [label_pipeline(item["label"]) for item in batch]

    # Pad text sequences to the same length and convert labels to a tensor
    padded_texts = pad_sequence(text_tensors, batch_first=True)
    labels = torch.tensor(label_tensors)

    return padded_texts, labels