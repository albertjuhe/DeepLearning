from gensim.models import KeyedVectors


def create_gensim_vectors(vocab, embeddings):
    # TODO: # Convert embeddings into a KeyedVectors format for similarity calculations
    # embeddings.shape[1]: La matriz embedding_weights tiene forma (tamaño_vocabulario, dimensión_embedding)
    # (por ejemplo, (10000, 300)). Con .shape[1] extraes dinámicamente esa dimensión (300)
    # sin tener que escribirla a mano.
    word_vectors =  word_vectors = KeyedVectors(vector_size=embeddings.shape[1])

    for idx, word in enumerate(vocab.get_itos()):
        word_vectors.add_vector(word, embeddings[idx])
    return word_vectors

# Using cosine similarity to find similar words
def find_similar_words(word_vectors, word, topn=5):
    """
    Finds the most similar words to the given vector using cosine similarity.

    """
    if word in word_vectors.key_to_index:
        print(f"Top {topn} similar words to '{word}':")
        for similar_word, similarity in word_vectors.most_similar(word, topn=topn):
            print(f"  {similar_word}: {similarity:.2f}")
    else:
        print(f"'{word}' not in vocabulary.")
