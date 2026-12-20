from JsonReaderWarGame import JsonReaderWarGame
import torch.nn as nn
from EmbeggingFichaTerreno import EmbeddingsFichaTerreno
from modeloBatallas import BattleModeloBatalla
import torch

class TensorsWarGame():

    def __init__(self, tipo_ficha, tipo_terreno, dim_emb):
        self.tipo_ficha = tipo_ficha
        self.tipo_terreno = tipo_terreno
        self.embeddingsFichaTerreno = EmbeddingsFichaTerreno(tipo_ficha, tipo_terreno, dim_emb)

    def tensorCoordNormalize(self,coord_qr):
        coords_raw = torch.tensor(coord_qr, dtype=torch.float32)

        return coords_raw

    def tensorTerrenoFicha(self, id_terreno, ids_ficha, existe_ficha):
        v_terreno, v_ficha = self.embeddingsFichaTerreno(
            torch.tensor(id_terreno, dtype=torch.long),
            torch.tensor(ids_ficha, dtype=torch.long),
            torch.tensor(existe_ficha)
        )

        return v_terreno, v_ficha



