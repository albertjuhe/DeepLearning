from sklearn.metrics.pairwise import cosine_similarity

def compute_analogy(word1, word2, word3, word_vectors):
    """
    Computes the analogy: word1 - word2 + word3 = ? using embeddings from KeyedVectors.

    Args:
    word1 (str): The first word in the analogy (e.g., 'king').
    word2 (str): The second word in the analogy (e.g., 'man').
    word3 (str): The third word in the analogy (e.g., 'woman').
    word_vectors (gensim.models.KeyedVectors): Trained word embeddings.

    Returns:
    str: The word most similar to the analogy vector.
    float: The similarity score of the closest word.
    """
    # Ensure words are in vocabulary
    if not all(word in word_vectors for word in [word1, word2, word3]):
        raise ValueError("One or more words are not in the vocabulary.")

    # Find the most similar word, excluding the input words
    most_similar = word_vectors.most_similar(positive=[word1, word3], negative=[word2], topn=10)
    for word, similarity in most_similar:
        if word not in [word1, word2, word3]:
            return word, similarity

    # Return a default in case no word is found
    return None, 0.0