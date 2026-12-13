import torch.nn as nn
import torch
from torch.testing._internal.distributed.rpc.examples.parameter_server_test import out_features


class BattleModeloBatall(torch.nn.Module):
    def __init__(self, input_layers, out_features, output_classes):
        super(BattleModeloBatall, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_layers, out_features=out_features),
            nn.ReLU(),
            nn.Linear(out_features, output_classes),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.mlp(x)

        return x