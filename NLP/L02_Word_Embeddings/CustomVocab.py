import collections
from typing import Iterable, List, Optional

class CustomVocab:
    def __init__(self, vocab_dict, specials):
        self.stoi = vocab_dict  # String to Index
        # Create Index to String list (assuming dict is ordered by index 0..N)
        self.itos = list(vocab_dict.keys())
        self.default_index = None

    def __len__(self):
        return len(self.stoi)

    def __contains__(self, token):
        return token in self.stoi

    def __getitem__(self, token):
        # Return the index if found, otherwise the default_index
        return self.stoi.get(token, self.default_index)

    def set_default_index(self, index):
        self.default_index = index

    def get_itos(self):
        return self.itos

    def __call__(self, tokens):
        """
        Allows the vocab object to be called like a function.
        - If input is a list of tokens: returns a list of indices.
        - If input is a single string: returns a single index.
        """
        if isinstance(tokens, str):
            return self[tokens]

        # Assume it's a list/iterable of tokens
        return [self[token] for token in tokens]

def build_vocab_from_iterator(iterator, specials=None, max_tokens=None):
    counter = collections.Counter()
    for tokens in iterator:
        counter.update(tokens)

    # Sort by frequency (descending)
    sorted_by_freq = counter.most_common()

    # Create the vocab dictionary
    vocab_dict = {}
    idx = 0

    # Add specials first
    if specials:
        for s in specials:
            if s not in vocab_dict:
                vocab_dict[s] = idx
                idx += 1

    # Add regular tokens until max_tokens is reached
    for token, count in sorted_by_freq:
        if max_tokens and len(vocab_dict) >= max_tokens:
            break
        if token not in vocab_dict:
            vocab_dict[token] = idx
            idx += 1
    # el vocab_dict es un diccionario que mapea cada token a un índice único, comenzando con los tokens especiales y luego agregando los tokens más frecuentes hasta alcanzar el límite de max_tokens si se especifica.
    return CustomVocab(vocab_dict, specials)
