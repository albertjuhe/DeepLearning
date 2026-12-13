from DatasetIMDB import IMDBDataset
from Tokenizer import preprocess_example
from CustomVocab  import build_vocab_from_iterator
from CollateBatch import collate_batch
from functools import partial
from torch.utils.data import DataLoader
from SentimentModel import SentimentModel
import pytorch_lightning as pl
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from PlotEmbeddings import plot_embeddings
from GenesimVectors import create_gensim_vectors, find_similar_words
from ComputeAnalogy import compute_analogy



def yield_tokens(data_iter, token_field="tokens"):
    """
    Generator to yield tokens from a dataset for vocabulary building.
    """
    for example in data_iter:
        yield example[token_field]

def main():
    print("Start Embedding...")
    datasetIMDB = IMDBDataset()
    dataset = datasetIMDB.map(
        preprocess_example,
        num_proc=4  # Use multiprocessing for efficiency
    )
    # Define constants
    MAX_TOKENS = 25000  # Limit the maximum size of the vocabulary
    SPECIAL_TOKENS = ["<unk>"]  # Special tokens for handling unknown words

    # Build the vocabulary from the training dataset
    # Note: Ensure 'dataset' is loaded in a previous cell
    vocab = build_vocab_from_iterator(
        yield_tokens(dataset["train"], token_field="tokens"),
        specials=SPECIAL_TOKENS,
        max_tokens=MAX_TOKENS
    )

    # Set default index for unknown tokens
    vocab.set_default_index(vocab["<unk>"])

    # Print vocabulary statistics
    print(f"Vocabulary size: {len(vocab)}")
    print(f"First 10 tokens in vocabulary: {vocab.get_itos()[:10]}")

    # Create DataLoaders for training and validation datasets
    BATCH_SIZE = 64  # Define batch size
    collate_fn = partial(collate_batch, vocab=vocab)

    train_dataloader = DataLoader(
        dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,  # Shuffle the training dataset for better generalization
        collate_fn=collate_fn  # Use the custom collate function
    )

    #  texts contiene 64 reseñas, porque BATCH_SIZE = 64.

    valid_dataloader = DataLoader(
        dataset["valid"],
        batch_size=BATCH_SIZE,
        shuffle=False,  # No need to shuffle the validation dataset
        collate_fn=collate_fn
    )

    test_dataloader = DataLoader(
        dataset["test"],
        batch_size=BATCH_SIZE,
        shuffle=False,  # No need to shuffle the test dataset
        collate_fn=collate_fn
    )

    # Iterate through one batch of the training DataLoader
    for batch_idx, (texts, labels) in enumerate(train_dataloader):
        print(f"Batch {batch_idx + 1} from the training DataLoader:")
        print(f"Texts (padded): \n{texts}")
        print(f"Labels: \n{labels}")

        # Stop after the first batch for illustration
        break

    # Texts (padded):
    #   tensor([[  472,    27,   753,  ...,     0,     0,     0], <- reseña 1
    #           [    0,   866,   192,  ...,     0,     0,     0],
    #           [  338,    12,   685,  ...,     0,     0,     0],
    #           ...,
    #           [   47,   570,  6810,  ...,     0,     0,     0],
    #           [  289,     1,  6832,  ...,     0,     0,     0],
    #           [  657, 13193,     8,  ...,     0,     0,     0]])
    #   Labels:
    #   tensor([0., 0., 1., 0., 1., 0., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1.,
    #           0., 0., 0., 0., 1., 1., 0., 0., 0., 1., 0., 1., 1., 0., 0., 0., 1., 0.,
    #           0., 1., 1., 1., 1., 0., 1., 0., 1., 1., 0., 1., 0., 1., 0., 0., 0., 0.,
    #           1., 0., 0., 0., 0., 0., 1., 1., 1., 0.])
    #    Texts
    #
    #   • Cada fila es una reseña y cada número es el índice de una palabra del vocabulario. La primera reseña empieza por 472, 27, 753....
    #   • Los ... son porque PyTorch abrevia al imprimir. No se ve la forma, pero será (64, longitud_máxima). Puedes comprobarla con print(texts.shape).
    #   • Los 0 del final son relleno, porque las reseñas cortas se completan hasta la longitud de la más larga.
    #   • La segunda fila empieza por 0. Eso es una palabra desconocida (<unk>), porque 0 es su índice. Es la ambigüedad que comenté antes: el 0 sirve a la vez para desconocidas y para relleno.
    #   • Los números grandes, como 13193, son palabras poco frecuentes. Los pequeños, como 8 (movie), son las más frecuentes.
    #
    #   Labels
    #
    #   • Son 64 valores, uno por reseña, en el mismo orden que las filas de texts.
    #   • 0. es reseña negativa y 1. es positiva.
    #   • Están bastante equilibrados, unos 25 unos y 39 ceros. En el dataset completo debería ser aproximadamente 50/50.

    # Train and Evaluate the Model
    # Initialize the model with appropriate dimensions
    EMBED_DIM = 300  # the dimension of the vectors matriu de pesos que se aprende durante el entrenamiento
    OUTPUT_DIM = 1  # the dimension of the labels (binary in this case)
    # La matriz es W de forma (len vocabulari = 25000, matriu pesos = 300):
    #
    #   one-hot (1 × 25000)  @  W (25000 × 300)  =  vector (1 × 300)
    #
    #   Como el one-hot tiene un único 1 en la posición del índice (por ejemplo la 8) y
    #   ceros en el resto, el producto devuelve la fila 8 de W.
    #   Por eso nn.Embedding no hace la multiplicación: va directamente a esa fila, con el
    #   mismo resultado y mucho más rápido.
    #
    #   Una precisión: el 300 no es la matriz entera. La matriz es (vocab_size × 300), y el 300 es solo una de sus dos dimensiones. Cada fila de W es el vector aprendido de una palabra.


    model = SentimentModel(vocab_size=len(vocab), embed_dim=EMBED_DIM, output_dim=OUTPUT_DIM)

    # Initialize the PyTorch Lightning Trainer
    NUM_EPOCHS = 5  # total number of epochs
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)

    # Train the model
    trainer.fit(model, train_dataloader, valid_dataloader)

    # Evaluate the model on the test dataset
    trainer.test(model, test_dataloader)

    # TODO: Extract the learned embeddings from the previous trained model
    # embedding_weights es la tabla de embeddings entrenada, convertida en un array de NumPy. Tiene forma (25000, 300), con una fila por cada palabra del vocabulario.
    #
    # La fila i es el vector de 300 números de la palabra con índice i.
    # Por ejemplo, embedding_weights[8] es el vector de movie.
    # Son los mismos pesos de la matriz W de antes.
    # Empezaron con valores aleatorios y el entrenamiento los fue ajustando para clasificar bien el sentimiento.
    #
    # Es lo que el modelo "ha aprendido" sobre cada palabra.
    # Por eso se pasa a PCA y se dibuja: para ver si palabras parecidas, como good y great, quedan cerca.
    #
    embedding_weights = model.embedding.weight.detach().cpu().numpy()

    # Reduce dimensionality to 2D using PCA
    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embedding_weights)
    # plot_embeddings(reduced_embeddings,vocab,400)  # Plot the first 200 words in the vocabulary

    # Create KeyedVectors instance
    word_vectors = create_gensim_vectors(vocab, embedding_weights)
    # Find similar words to a few selected terms
    words = ["movie", "happy", "sad", "actor", "love"]
    for word in words:
        find_similar_words(word_vectors, word, topn=5)

    # The classical, non sentiment-related, analogy: "king" - "man" + "woman" = ?
    word1, word2, word3 = "king", "man", "woman"
    result_word, similarity = compute_analogy(word1, word2, word3, word_vectors)
    print(f"Analogy: {word1} - {word2} + {word3} = {result_word} (similarity: {similarity:.4f})")

    # TODO: A sentiment-related, analogy: "happy" - "positive" + "negative" = ?
    word1, word2, word3 = "happy", "positive", "negative"
    result_word, similarity = compute_analogy(word1, word2, word3, word_vectors)

    print(f"Analogy: {word1} - {word2} + {word3} = {result_word} (similarity: {similarity:.4f})")



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

