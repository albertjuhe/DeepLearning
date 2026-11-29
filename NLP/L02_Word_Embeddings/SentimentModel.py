# Define the Model
import torch.nn as nn
import pytorch_lightning as pl
import torchmetrics
import torch

class SentimentModel(pl.LightningModule):
    def __init__(self, vocab_size, embed_dim, output_dim, pretrained_embeddings=None, freeze_embeddings=True):
        super().__init__()
        # Check if pretrained embeddings are provided
        if pretrained_embeddings is not None:
            # Initialize embedding layer with pretrained embeddings
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,  # Pretrained weights
                freeze=freeze_embeddings  # Freeze or unfreeze the embeddings
            )
        else:
            # Initialize random embeddings if no pretrained embeddings are provided
            self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.pool = nn.AdaptiveMaxPool1d(1)  # Global max pooling
        self.fc = nn.Linear(embed_dim, output_dim)  # Linear layer for binary classification
        self.loss = nn.BCEWithLogitsLoss()  # Loss function for binary classification

        # Metric for evaluation
        self.accuracy = torchmetrics.Accuracy(task="binary")

    def forward(self, x):
        """
        Forward pass: Embedding -> Pooling -> Fully Connected Layer.
        """
        # TODO: Pass token indices through the embedding layer to get
        # the embeddings and reshape them accordingly to the expected shape for `nn.AdaptiveMaxPool1d`
        # permute solo reordena las dimensiones de un tensor, sin cambiar los valores.
        #
        #   Después del embedding, el tensor tiene esta forma:
        #
        #   (batch, seq_len, embed_dim)  →  (64, 300, 100)
        #
        #   Es decir: 64 reseñas, 300 palabras por reseña y 100 números por palabra.
        #   Los números de ejemplo son inventados.
        #
        #   nn.AdaptiveMaxPool1d hace el pooling sobre la última dimensión.
        #   Con esa forma, haría el max sobre las 100 componentes de cada palabra.
        #   Eso no sirve: lo que queremos es el max sobre las 300 palabras.
        #
        #   permute(0, 2, 1) significa "pon las dimensiones en este orden: la 0, la 2 y la 1":
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)  # Reshape to (batch_size 64, embed_dim 100, seq_length 300) for pooling
        pooled = self.pool(embedded).squeeze(-1) # Max sobre el vector de cada reseña, que es lo que queremos. La forma final es (batch_size, embed_dim)
        return self.fc(pooled)

    def training_step(self, batch, batch_idx):
        """
        Single training step: Compute loss and log it.
        """
        texts, labels = batch
        logits = self(texts).squeeze(1)
        loss = self.loss(logits, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        Single validation step: Compute loss and accuracy, log metrics.
        """
        texts, labels = batch
        logits = self(texts).squeeze(1)
        loss = self.loss(logits, labels)
        preds = torch.sigmoid(logits) > 0.5
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_accuracy", self.accuracy(preds, labels), prog_bar=True)

    def test_step(self, batch, batch_idx):
        """
        Single test step: Compute loss and accuracy, log metrics.
        """
        texts, labels = batch
        logits = self(texts).squeeze(1)
        loss = self.loss(logits, labels)
        preds = torch.sigmoid(logits) > 0.5
        self.log("test_loss", loss, prog_bar=True)
        self.log("test_accuracy", self.accuracy(preds, labels), prog_bar=True)

    def configure_optimizers(self):
        """
        Define optimizer for training.
        """
        return torch.optim.Adam(self.parameters(), lr=1e-3)