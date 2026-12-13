from DatasetIMDB import IMDBDataset
from Tokenizer import preprocess_example

def main():
    print("Start Embedding...")
    datasetIMDB = IMDBDataset()
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 10000
    #     })
    #     valid: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 5000
    #     })
    #     test: Dataset({
    #         features: ['text', 'label'],
    #         num_rows: 5000
    #     })
    # })
    # print(datasetIMDB)
    # Apply preprocessing to the dataset
    # Se procesan las 3 particiones a la vez:
    # Tanto train (10.000 filas),
    # como valid (5.000 filas) y test (5.000 filas) reciben la nueva columna 'tokens'.
    dataset = datasetIMDB.map(
        preprocess_example,
        num_proc=4  # Use multiprocessing for efficiency
    )
    # queda como:
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text', 'label', 'tokens'],
    #         num_rows: 10000
    #     })
    #     valid: Dataset({
    #         features: ['text', 'label', 'tokens'],
    #         num_rows: 5000
    #     })
    #     test: Dataset({
    #         features: ['text', 'label', 'tokens'],
    #         num_rows: 5000
    #     })
    # })

    print("Tokenizing...")


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

