import torch
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Sequential):
    def __init__(
            self,
            n_features,
            output_classes,
            out_features,
            convolution_out_channels,
            activation='relu',
            kernel_size=3,
            dropout_rate = 0.5
    ):
        super().__init__()
        kernel = (3,3)
        self.dropout_rate = dropout_rate
        self.conv1 = nn.Conv2d(in_channels=n_features, out_channels=convolution_out_channels, kernel_size=kernel)
        self.conv2 = nn.Conv2d(in_channels=convolution_out_channels, out_channels=convolution_out_channels*2, kernel_size=kernel)
        self.conv3 = nn.Conv2d(in_channels=convolution_out_channels*2, out_channels=convolution_out_channels*2*2, kernel_size=kernel)
        # calculo el tamany de la salida de la ultima capa convolucional
        # Formula out = (input - kernel_size + 2*padding) // stride + 1
        # After MaxPooling, the size is halved, so we divide by 2 after each pooling layer.
        # input_height = 64, input_width = 64
        # after conv1: (64 - 3 + 1) = 62,
        # after maxpool: 62 // 2 = 31
        # after conv2: (31 - 3 + 1) = 29,
        # after maxpool: 29 // 2 = 14
        # after conv3: (14 - 3 + 1) = 12,
        # after maxpool: 12 // 2 = 6
        input_after_convolution = (convolution_out_channels*2*2) * 6 * 6  # 64 channels, 6x6 feature map size after the last conv layer and pooling
        # size_after_convolution = self._conv_output_size(convolution_out_channels, kernel_size)  # Calculate the output size after 3 convolution + pooling layers
        # input_after_convolution =  convolution_out_channels * 2 * 2 * size_after_convolution * size_after_convolution  # Calculate the total number of features after flattening
        # el valor de out_features es el número de neuronas en la capa oculta de la MLP: provem a 128
        # y output_classes es el número de clases de salida
        self.mlp = nn.Sequential(
            nn.Linear(input_after_convolution, out_features=out_features),
            nn.ReLU(),
            nn.Linear(out_features, output_classes),
            # nn.LogSoftmax(dim=1)
        )
        self.activation = activation
        self. activations_type = {
            "relu": F.relu,
            "tanh": F.tanh,
            "sigmoid": F.sigmoid
        }

    def _conv_output_size(self, size, kernel_size, num_pools=3):
        for _ in range(num_pools):
            size = (size - (kernel_size - 1)) // 2  # conv (sin padding) + maxpool 2x2
        return size

    def forward(self, x, dropout_rate=0.5):
        x = self.conv1(x)
        x = self.activations_type[self.activation](x)
        x = F.max_pool2d(x,kernel_size=(2, 2))

        x = self.conv2(x)
        x = self.activations_type[self.activation](x)
        x = F.max_pool2d(x, kernel_size=(2, 2))

        x = self.conv3(x)
        x = self.activations_type[self.activation](x)
        x = F.max_pool2d(x, kernel_size=(2, 2))

        x = torch.flatten(x, start_dim=1)
        x = F.dropout(x, p=self.dropout_rate,training=self.training)

        y = self.mlp(x)

        return y
