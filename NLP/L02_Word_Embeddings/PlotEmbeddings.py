import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Plot the reduced embeddings
def plot_embeddings(embeddings, vocab, num_words):
    plt.figure(figsize=(10, 10))
    words = list(vocab.get_itos()[:num_words])  # Get the top words in the vocabulary
    for i, word in enumerate(words):
        if i >= len(embeddings):
            break
        x, y = embeddings[i]
        plt.scatter(x, y)
        plt.text(x + 0.02, y + 0.02, word, fontsize=9)
    plt.title("2D Visualization of Word Embeddings")
    plt.show()