import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import wandb
import matplotlib.pyplot as plt

from logger import Logger
from datetime import datetime
from utils import TaskType
from typing import Optional


class WandbLogger(Logger):

    def __init__(
        self, 
        task: TaskType, 
        model: nn.Module,
    ):
        wandb.login()
        wandb.init(project="hands-on-monitoring")
        wandb.run.name = f'{task}-{datetime.now().strftime("%Y%m%d-%H%M%S")}'

        # TODO: Log weights and gradients to wandb. Doc: https://docs.wandb.ai/ref/python/watch
        wandb.watch(model, log="all", log_freq=100)


    def log_reconstruction_training(
        self, 
        model: nn.Module, 
        epoch: int, 
        train_loss_avg: np.ndarray,
        val_loss_avg: np.ndarray,
        reconstruction_grid: Optional[torch.Tensor] = None,
    ):

        # TODO: Log train reconstruction loss to wandb
        # TODO: Log validation reconstruction loss to wandb
        # TODO: Log a batch of reconstructed images from the validation set

        metrics = {"reconstruction_loss": train_loss_avg, "reconstruction_val_loss": val_loss_avg}
        if reconstruction_grid is not None:
            pixels = ((reconstruction_grid + 1) * 127.5).clamp(0, 255).to(torch.uint8)
            metrics["Reconstruction/val_images"] = wandb.Image(pixels)

        wandb.log(metrics, step=epoch, commit=True)



        pass


    def log_classification_training(
        self, 
        epoch: int,
        train_loss_avg: float, 
        val_loss_avg: float, 
        train_acc_avg: float, 
        val_acc_avg: float, 
        fig: plt.Figure,
    ):
        # TODO: Log confusion matrix figure to wandb


        # TODO: Log validation loss to wandb
        #  Tip: use the tag 'Classification/val_loss'
        metrics = {"Classification/val_loss": val_loss_avg}


        # TODO: Log validation accuracy to wandb
        #  Tip: use the tag 'Classification/val_acc'
        metrics["Classification/val_acc"] = val_acc_avg


        # TODO: Log training loss to wandb
        #  Tip: use the tag 'Classification/train_loss'
        metrics["Classification/train_loss"] = train_loss_avg


        # TODO: Log train accuracy to wandb
        #  Tip: use the tag 'Classification/train_acc'
        metrics["Classification/train_acc"] = train_acc_avg

        wandb.log(metrics, step=epoch, commit=True)


        pass

    def log_embeddings(
        self, 
        model: nn.Module, 
        train_loader: torch.utils.data.DataLoader,
    ):
        out = model.encoder.linear.out_features
        columns = np.arange(out).astype(str).tolist()
        columns.insert(0, "target")
        columns.insert(0, "image")

        list_dfs = []

        for i in range(3): # take only 3 batches of data for plotting
            images, labels = next(iter(train_loader))

            for img, label in zip(images, labels):
                # forward img through the encoder
                image = wandb.Image(img)
                label = label.item()
                latent = model.encoder(img.unsqueeze(dim=0)).squeeze().detach().cpu().numpy().tolist()
                data = [image, label, *latent]

                df = pd.DataFrame([data], columns=columns)
                list_dfs.append(df)
        embeddings = pd.concat(list_dfs, ignore_index=True)

        # TODO: Log latent representations (embeddings)
        wandb.log({"embeddings": wandb.Table(dataframe=embeddings)})


    def log_model_graph(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
    ):
        # Wandb does not support logging the model graph
        pass