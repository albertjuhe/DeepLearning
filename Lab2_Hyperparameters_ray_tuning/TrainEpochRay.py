import torch
# New: imports for Ray Tune
from ray import tune
from ray.train import Checkpoint
import torch.nn as nn
import torch.optim as optim
import ChineseMNIST
import Net
from pathlib import Path
import tempfile

def train_epoch_ray(
        config=None
):
    device = config['device']
    net = Net.MyModel(
        n_features=1,  # Assuming grayscale images, per tant 1 canal d'entrada
        output_classes=15,  # Assuming 15 classes for classification
        out_features=config['out_features'],  # Assuming 128 hidden units in the MLP
        convolution_out_channels=config['convolution_out_channels'],
        activation=config['activations'],
        kernel_size=config['kernel_size'],
        dropout_rate=config['dropout_rate']
        # Assuming 16 output channels for the first convolutional layer
    ).to(device)

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)

    optimizer = optim.Adam(net.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()

    # Load checkpoint if resuming training
    checkpoint = tune.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
            checkpoint_state = torch.load(checkpoint_path)
            start_epoch = checkpoint_state["epoch"]
            net.load_state_dict(checkpoint_state["net_state_dict"])
            optimizer.load_state_dict(checkpoint_state["optimizer_state_dict"])
    else:
        start_epoch = 0

    trainingDataSet, validationDataSet, testDataSet = ChineseMNIST.MyDataset(
        batch_size=config['batch_size']
    )

    loss_history = []

    for epoch in range(start_epoch, 10):
        net.train()
        running_loss = 0.0
        epoch_steps = 0
        for i, (data, label) in enumerate(trainingDataSet):
            # data te totes les images del batch, i label te totes les etiquetes del batch
            data, label = data.to(device), label.to(device)

            optimizer.zero_grad()

            # Forward pass
            output = net(data)

            # Funcio de perdua
            loss = criterion(output, label)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            loss_history.append(loss.item())
            # print statistics
            running_loss += loss.item()
            epoch_steps += 1
            if i % 2000 == 1999:  # print every 2000 mini-batches
                print(
                    "[%d, %5d] loss: %.3f"
                    % (epoch + 1, i + 1, running_loss / epoch_steps)
                )
                running_loss = 0.0

        # Validation loss
        val_loss = 0.0
        val_steps = 0
        total = 0
        correct = 0
        for i, (data, label) in enumerate(validationDataSet):
            with torch.no_grad():
                # data te totes les images del batch, i label te totes les etiquetes del batch
                data, label = data.to(device), label.to(device)

                outputs = net(data)
                _, predicted = torch.max(outputs.data, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()

                loss = criterion(outputs, label)
                val_loss += loss.cpu().numpy()
                val_steps += 1

        # Save checkpoint and report metrics
        checkpoint_data = {
            "epoch": epoch,
            "net_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
            torch.save(checkpoint_data, checkpoint_path)

            checkpoint = Checkpoint.from_directory(checkpoint_dir)
            tune.report(
                {"loss": val_loss / val_steps, "accuracy": correct / total},
                checkpoint=checkpoint,
            )

    print("Finished Training")
