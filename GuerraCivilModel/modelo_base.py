import torch.nn as nn
import torch

class TablasEmbeddings(nn.Module):
    def __init__(self, dim_emb):
        super().__init__()
        self.tipo_ficha = {
            0: "Infantería",
            1: "Columnas",
            2: "Divisiones",
            3: "Blindados",
            4: "Guarnición",
            5: "Ingenieros",
            6: "Artillería",
            7: "Bombardero",
            8: "Transporte aéreo",
            9: "Acorazado",
            10: "Crucero",
            11: "Destructor",
            12: "Transporte naval",
            13: "vacio"
        }
        # sobre el numero 13, es cuan esta buit pero el embeding li ah posat valors
        # nosaltres volem que sigui 0, que no tingui influencia
        self.tipo_terreno = {
            0: "Llanura",
            1: "Montaña",
            2: "Mar",
            3: "Neutral bloqueado",
            4: "Portugal",
        }
        self.emb_terreno = nn.Embedding(num_embeddings=len(self.tipo_terreno), embedding_dim=dim_emb)
        self.emb_tipo_ficha = nn.Embedding(num_embeddings=len(self.tipo_ficha), embedding_dim=dim_emb)

    def forward(self,
                id_terreno: torch.Tensor,
                ids_ficha: torch.Tensor,
                existe_ficha: torch.Tensor):
        vec_terreno = self.emb_terreno(id_terreno)  # (..., dim_emb)
        vec_ficha = self.emb_tipo_ficha(ids_ficha)  # (..., 3, dim_emb)
        vec_ficha = vec_ficha * existe_ficha.unsqueeze(-1)

        return vec_terreno, vec_ficha

