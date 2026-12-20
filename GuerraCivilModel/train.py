from embedding import TensorsWarGame
from LoadData import loadData

def main():
    dataset = loadData()

    tensorsWarGame = TensorsWarGame(dataset[0].vocab_ficha, dataset[0].vocab_terreno, dataset[0].hex_count)

    coord_qr = tensorsWarGame.tensorCoordNormalize(dataset[0].coord_qr_norm)

    paso = dataset[0].pasos[0]
    v_terreno, v_ficha = tensorsWarGame.tensorTerrenoFicha(
        dataset[0].id_terreno,
        paso.ids_ficha,
        paso.existe_ficha
    )

    print("Definicion de coordenadas normalizadas:",coord_qr.shape)
    print("Definicion de tipo de terreno de cada casilla:",v_terreno.shape)
    print("Fichas en cada casilla 91 casillas, en cada casilla hasta 5 unidades:",v_ficha.shape)


if __name__ == "__main__":
    main()