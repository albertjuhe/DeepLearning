import sys
import types
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parents[1]
for p in (str(MODULE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


class _Any:
    """Objeto comodín: acepta cualquier llamada y cualquier atributo."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Any()

    def __getattr__(self, name):
        return _Any()


def _modulo_falso(nombre):
    modulo = types.ModuleType(nombre)
    modulo.__getattr__ = lambda attr: _Any
    modulo.__path__ = []
    return modulo


_STUBS = [
    "torch",
    "datasets",
    "transformers",
    "matplotlib",
    "matplotlib.pyplot",
    "sklearn",
    "sklearn.model_selection",
    "sklearn.ensemble",
    "common",
    "common.torchDevice",
    "DatasetGenerator",
    "Tokenizer",
]

# ForestClassifier importa torch/datasets/transformers/sklearn y Tokenizer, que
# llama a nltk.download() al importarse. bag_of_words no necesita nada de eso,
# así que se sustituyen por dobles antes de importarlo: rápido y sin red.
_previos = {nombre: sys.modules.get(nombre) for nombre in _STUBS}
for _nombre in _STUBS:
    sys.modules[_nombre] = _modulo_falso(_nombre)

from NLP.NlpCommon.VocabularyUtils import compute_vocabulary  # noqa: E402

sys.modules["Tokenizer"].compute_vocabulary = compute_vocabulary
sys.modules["Tokenizer"].tokenize_sentence = lambda s: s.split()
sys.modules["Tokenizer"].tokenize_with_pretrained = lambda *a, **k: []

from ForestClassifier import bag_of_words  # noqa: E402


def tearDownModule():
    for nombre, previo in _previos.items():
        if previo is None:
            sys.modules.pop(nombre, None)
        else:
            sys.modules[nombre] = previo


def _indices(voc):
    """Mismo criterio que idx_voc(): el índice es la posición en la iteración."""
    return {token: i for i, token in enumerate(voc)}


def _no_cero(vector):
    return {i: n for i, n in enumerate(vector) if n != 0}


class TestBagOfWords(unittest.TestCase):
    """bag_of_words([train, valid, test], vocab) -> ([vec], [vec], [vec]).

    Cada split es una lista de frases, cada frase una lista de tokens y cada
    vector es denso con una posición por token del vocabulario.
    """

    def setUp(self):
        self.voc = {"<unk>": 99999999, "the": 5, "cat": 3, "sat": 1}
        self.idx = _indices(self.voc)

    def test_devuelve_un_split_por_cada_split_de_entrada(self):
        train, valid, test = bag_of_words(
            [[["the","cat","is","playing"]], [["cat","is","not","a","dog"]], [["man","sat","in","roof"]]], self.voc
        )

        self.assertEqual([len(train), len(valid), len(test)], [1, 1, 1])

    def test_cuenta_una_vez_cada_palabra(self):
        train, _, _ = bag_of_words([[["the", "cat", "sat"]], [], []], self.voc)

        vector = train[0]
        self.assertEqual(vector[self.idx["the"]], 1)
        self.assertEqual(vector[self.idx["cat"]], 1)
        self.assertEqual(vector[self.idx["sat"]], 1)
        self.assertEqual(vector[self.idx["<unk>"]], 0)

    def test_suma_repeticiones(self):
        train, _, _ = bag_of_words([[["the", "cat", "the", "the"]], [], []], self.voc)

        vector = train[0]
        self.assertEqual(vector[self.idx["the"]], 3)
        self.assertEqual(vector[self.idx["cat"]], 1)

    def test_palabra_desconocida_cuenta_como_unk(self):
        train, _, _ = bag_of_words([[["the", "desconocida"]], [], []], self.voc)

        vector = train[0]
        self.assertEqual(vector[self.idx["<unk>"]], 1)
        self.assertEqual(vector[self.idx["the"]], 1)

    def test_palabra_desconocida_larga_cuenta_uno_no_uno_por_caracter(self):
        train, _, _ = bag_of_words([[["desconocida"]], [], []], self.voc)

        self.assertEqual(train[0][self.idx["<unk>"]], 1)

    def test_palabra_conocida_cuenta_como_palabra_no_por_caracteres(self):
        train, _, _ = bag_of_words([[["the"]], [], []], self.voc)

        vector = train[0]
        self.assertEqual(vector[self.idx["the"]], 1)
        self.assertEqual(vector[self.idx["<unk>"]], 0)

    def test_dimension_del_vector_es_el_tamano_del_vocabulario(self):
        train, _, _ = bag_of_words([[["the"]], [], []], self.voc)

        self.assertEqual(len(train[0]), len(self.voc))
        self.assertTrue(all(isinstance(n, int) for n in train[0]))

    def test_frase_vacia_da_vector_de_ceros(self):
        train, _, _ = bag_of_words([[[]], [], []], self.voc)

        self.assertEqual(_no_cero(train[0]), {})

    def test_split_vacio_da_lista_vacia(self):
        train, valid, test = bag_of_words([[["the"]], [], []], self.voc)

        self.assertEqual(valid, [])
        self.assertEqual(test, [])

    def test_respeta_el_orden_de_las_frases(self):
        train, _, _ = bag_of_words([[["the"], ["sat", "sat"]], [], []], self.voc)

        self.assertEqual(_no_cero(train[0]), {self.idx["the"]: 1})
        self.assertEqual(_no_cero(train[1]), {self.idx["sat"]: 2})

    def test_cada_split_se_procesa_con_su_propio_contenido(self):
        train, valid, test = bag_of_words(
            [[["the"]], [["cat"]], [["desconocida", "sat"]]], self.voc
        )

        self.assertEqual(_no_cero(train[0]), {self.idx["the"]: 1})
        self.assertEqual(_no_cero(valid[0]), {self.idx["cat"]: 1})
        self.assertEqual(
            _no_cero(test[0]), {self.idx["<unk>"]: 1, self.idx["sat"]: 1}
        )

    def test_no_modifica_la_entrada(self):
        splits = [[["the", "desconocida"]], [["cat"]], []]
        copia = [[list(frase) for frase in split] for split in splits]

        bag_of_words(splits, self.voc)

        self.assertEqual(splits, copia)
        self.assertEqual(self.voc["the"], 5)

    def test_integracion_con_vocabulario_real(self):
        train_tokens = [["the", "cat", "sat"], ["the", "the", "cat"]]
        voc = compute_vocabulary(train_tokens)
        idx = _indices(voc)

        train, _, _ = bag_of_words(
            [[["the", "the", "sat", "desconocida"]], [], []], voc
        )

        vector = train[0]
        self.assertEqual(vector[idx["the"]], 2)
        self.assertEqual(vector[idx["sat"]], 1)
        self.assertEqual(vector[idx["cat"]], 0)
        self.assertEqual(vector[idx["<unk>"]], 1)
        self.assertEqual(len(vector), len(voc))


if __name__ == "__main__":
    unittest.main(verbosity=2)
