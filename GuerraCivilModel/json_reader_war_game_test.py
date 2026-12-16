from JsonReaderWarGame import JsonReaderWarGame

def json_reader_test():
    jsonReader = JsonReaderWarGame()

    data = jsonReader.load("data/R30_2026-12-15T23-44-28_30102.jsonl")

    assert(len(data) == 1)

if __name__ == "__main__":
    json_reader_test()