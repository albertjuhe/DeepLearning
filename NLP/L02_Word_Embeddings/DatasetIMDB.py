from datasets import load_dataset
from pprint import pprint
import random
from datasets import DatasetDict

def IMDBDataset():
    SEED = 0

    """
    Load the IMDB dataset and return it as a DatasetDict.
    """
    # Load the IMDB dataset from HuggingFace's datasets library
    dataset = load_dataset("stanfordnlp/imdb")

    # Split dataset into train, validation, and test
    # We reduce the number of examples to speed up the process
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 25000
    #     })
    #     test: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 25000
    #     })
    #     unsupervised: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 50000
    #     })
    # })
    NUM_EXAMPLE = 10000
    train_data = dataset['train'].shuffle(seed=SEED).select(range(NUM_EXAMPLE))
    test_data = dataset['test'].shuffle(seed=SEED).select(range(NUM_EXAMPLE))

    random.seed(SEED)
    test_data, valid_data = test_data.train_test_split(test_size=0.5, seed=SEED).values()

    # Print dataset information
    # print("Dataset structure:")
    # print(dataset)

    return  DatasetDict({
        'train': train_data,
        'valid': valid_data,
        'test': test_data
    })

