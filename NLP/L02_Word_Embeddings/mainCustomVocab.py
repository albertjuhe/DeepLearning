from DatasetIMDB import IMDBDataset
from Tokenizer import preprocess_example
from CustomVocab  import build_vocab_from_iterator
from CollateBatch import collate_batch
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

    train_dataloader = DataLoader(
        dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,  # Shuffle the training dataset for better generalization
        collate_fn=collate_batch  # Use the custom collate function
    )

    valid_dataloader = DataLoader(
        dataset["valid"],
        batch_size=BATCH_SIZE,
        shuffle=False,  # No need to shuffle the validation dataset
        collate_fn=collate_batch
    )

    test_dataloader = DataLoader(
        dataset["test"],
        batch_size=BATCH_SIZE,
        shuffle=False,  # No need to shuffle the test dataset
        collate_fn=collate_batch
    )


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

