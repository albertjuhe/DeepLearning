# 1. Simulamos cómo queda dataset["train"] después de hacer el .map()
dataset_train = [
    {"text": "The movie was great!", "label": 1, "tokens": ["movie", "great", "!"]},
    {"text": "Awful acting and boring plot.", "label": 0, "tokens": ["awful", "acting", "boring", "plot", "."]},
    {"text": "Best film ever!", "label": 1, "tokens": ["best", "film", "ever", "!"]}
]

# 2. Definimos la función generadora
def yield_tokens(data_iter):
    for example in data_iter:
        yield example["tokens"]

# 3. Creamos el generador (aquí todavía NO se ejecuta el bucle)
generador = yield_tokens(dataset_train)
print("Tipo de objeto:", type(generador))

# 4. Pedimos los elementos uno a uno con next()
print("1ª llamada:", next(generador))
print("2ª llamada:", next(generador))
print("3ª llamada:", next(generador))