"""
Load the Chinese MNIST dataset (handwritten Chinese numeral characters, 0-9 + special values).

Source: Kaggle (via kagglehub).
Requires: pip install kagglehub pandas pillow matplotlib
"""

import os
import pandas as pd
import torchvision.transforms as transforms
import torch.utils.data as data
import kagglehub
import ChineseMNISTDataset as ChineseMNISTDataset
import torch


def MyDataset(batch_size=32):
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize(
             (0.5,),
             (0.5,)
         )])


    # Download dataset (cached after first run) imagenes 64x64
    path = kagglehub.dataset_download("gpreda/chinese-mnist")
    print("Dataset downloaded to:", path)
    print("Contents:", os.listdir(path))

    # Load labels CSV
    csv_path = os.path.join(path, "chinese_mnist.csv")
    if not os.path.exists(csv_path):
        # Search recursively in case it's nested
        for root, _, files in os.walk(path):
            if "chinese_mnist.csv" in files:
                csv_path = os.path.join(root, "chinese_mnist.csv")
                break

    df = pd.read_csv(csv_path)
    print(df.head())

    # Find the images directory
    images_dir = None
    for root, dirs, files in os.walk(path):
        if any(f.endswith(".jpg") for f in files):
            images_dir = root
            break

    if images_dir is None:
        raise RuntimeError("No troba directori d'imatges amb fitxers .jpg dins del dataset.")

    print("Directory imatges:", images_dir)

    chineseMNISTDataset = ChineseMNISTDataset.ChineseMNISTDataset( df, images_dir, transform=transform)

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        chineseMNISTDataset, [10000, 2500, 2500])

    # Divido los datos en conjuntos de entrenamiento y prueba 80% aleatorio y 20% aleatorio
    # trainset, testset = data.random_split(chineseMNISTDataset, [train_size, test_size])
    # falta seed en el split????
    trainloader = data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    validationloader = data.DataLoader(val_dataset, batch_size=batch_size,shuffle=False, num_workers=2)
    testloader = data.DataLoader(test_dataset, batch_size=batch_size,shuffle=False, num_workers=2)

    return trainloader, validationloader, testloader


