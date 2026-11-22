import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
import ChineseMNIST
import Net
from TrainEpoch import test, verify_epoch
from common.torchDevice import DeviceHelper
from TrainEpoch import train_epoch
import warnings



def check_dataset_shapes(dataloader):
    iter_ = iter(dataloader)
    bimg, blabel = next(iter_)
    print('Batch Img shape: ', bimg.shape)
    print('Batch Label shape: ', blabel.shape)
    print(f'The Batched tensors return a collection of {bimg.shape[0]} grayscale images ({bimg.shape[1]} channel, {bimg.shape[2]} height pixels, {bimg.shape[3]} width pixels)')
    print(f'In the case of the labels, we obtain {blabel.shape[0]} batched integers, one per image')
    for img in bimg:
        plt.imshow(img.squeeze(), cmap='gray')
        plt.show()

def main():
    warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")
    hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-3,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 64,   # Assuming 64x64 images 16 -> 64, 32 -> 128
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
        'activation_function': 'relu',  # Assuming Batch Normalization
    }
    device = DeviceHelper._set_device_()

    print("Starting the training script...")
    trainingDataSet, validationDataSet, testDataSet = ChineseMNIST.MyDataset(batch_size=hparams['batch_size'])

    model = Net.MyModel(
        n_features=hparams['input_channels'], # Assuming grayscale images, per tant 1 canal d'entrada
        output_classes=hparams['output_classes'], # Assuming 15 classes for classification
        out_features=hparams['hidden_size'], # Assuming 128 hidden units in the MLP
        convolution_out_channels=hparams['convolution_out_channels'], # Assuming 16 output channels for the first convolutional layer
        activation=hparams['activation_function'],
        kernel_size=3,  # Assuming a kernel size of 3 for convolutional layers
        dropout_rate=0.5  # Assuming a dropout rate of 0.5
    ).to(device)

    # check_dataset_shapes(trainingDataSet)

    # Definim l'optimitzador i la funció de pèrdua
    optimizer = optim.Adam(model.parameters(), lr=hparams['learning_rate'])
    # Assuming we are using LogSoftmax in the model's output, we use NLLLoss as the loss function.
    criterion = nn.CrossEntropyLoss()
    train_epoch(hparams, device, trainingDataSet, model, optimizer, criterion)
    verify_epoch(device, validationDataSet, model, criterion)
    test(device, testDataSet, model)



if __name__ == "__main__":
        main()