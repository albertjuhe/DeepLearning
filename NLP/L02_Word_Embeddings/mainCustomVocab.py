from DatasetIMDB import IMDBDataset
from Tokenizer import preprocess_example
from CustomVocab  import build_vocab_from_iterator
from CollateBatch import collate_batch
from functools import partial
from torch.utils.data import DataLoader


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



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

