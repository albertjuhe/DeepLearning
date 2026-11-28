from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Load dataset using its fully qualified name to avoid HfUriError

def MyDataset():
    """
    Load the IMDB dataset and return it as a DatasetDict.
    """
    dataset = load_dataset("stanfordnlp/imdb")
    SEED = 0

    train_data = dataset["train"]
    test_data = dataset["test"]
    train_split = list(train_data)
    test_split = list(test_data)
    train_sents = [t["text"].split() for t in train_split]
    test_sents = [t["text"].split() for t in test_split]

    train_targets = [t["label"] for t in train_split]
    test_targets = [t["label"] for t in test_split]


    # A partir del conjunto de entrenamiento, separamos un conjunto de validación (25% del total)
    train_sents, valid_sents, train_targets, valid_targets = train_test_split(train_sents,
                                                                              train_targets,
                                                                              test_size=0.25,
                                                                              random_state=SEED)

    return  train_sents, valid_sents, train_targets, valid_targets,test_sents, test_targets