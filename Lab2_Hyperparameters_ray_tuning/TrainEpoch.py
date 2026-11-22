import torch
from common.Accuracy import compute_accuracy
from PlotModel import plot_loss


def train_epoch(
        hparams,
        device,
        trainingDataSet,
        model,
        optimizer=None,
        criterion=None
):

    loss_history = []
    avg_loss_history = []
    n_epoch = 0
    accuracy_history = []

    for epoch in range(hparams['num_epochs']):
        model.train()
        epoch_loss = 0.0
        n_batch = 0
        accuracy_batch = 0.0
        for batch, (data, label) in enumerate(trainingDataSet):
            # data te totes les images del batch, i label te totes les etiquetes del batch
            data, label = data.to(device), label.to(device)

            optimizer.zero_grad()

            # Forward pass
            output = model(data)

            # Funcio de perdua
            loss = criterion(output, label)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            loss_history.append(loss.item())
            epoch_loss += loss.item()
            n_batch += 1
            # print('Perdida en el batch {}: {:.4f}'.format(n_batch, loss.item()))
            # Mirem accuracy del batch
            # torna el total que em encertat, pero jo volia el average, per tant divideixo per el tamany del batch
            accuracy_batch += compute_accuracy(output, label) / label.size(0)
        n_epoch += 1
        avg_loss = epoch_loss / n_batch
        avg_accuracy_batch = accuracy_batch / n_batch
        accuracy_history.append(avg_accuracy_batch)
        avg_loss_history.append(avg_loss)
        print('Train: Evolucion de la perdida general epoch {}: avg_loss avg_accuracy: {:.4f} {:.4f}'.format(n_epoch, avg_loss, avg_accuracy_batch))

    plot_loss(avg_loss_history, accuracy_history)


def verify_epoch(
        device,
        validationDataSet,
        model,
        criterion=None
):

    loss_history = []
    loss_acc = 0.0
    n_batch = 0
    accuracy_history = []
    accuracy_batch = 0.0

    model.eval()
    with torch.no_grad():
        for batch, (data, label) in enumerate(validationDataSet):
          # data te totes les images del batch, i label te totes les etiquetes del batch
          data, label = data.to(device), label.to(device)

          # Forward pass
          output = model(data)

          # Funcio de perdua
          loss = criterion(output, label)
          loss_history.append(loss.item())
          loss_acc += loss.item()

          n_batch += 1
          accuracy = compute_accuracy(output, label) / label.size(0)
          accuracy_history.append(accuracy)
          accuracy_batch += accuracy
          print('Verify: Evolucion Batch {}: loss {:.4f} accuracy {:.4f}'.format(n_batch, loss.item(), accuracy))

        avg_accuracy_batch = accuracy_batch / n_batch
        avg_loss_batch = loss_acc / n_batch
        print('Model verifying: avg_accuracy:  avg_loss {:.4f} avg_accuracy {:.4f}'.format(avg_loss_batch, avg_accuracy_batch))

def test(
        device,
        testDataSet,
        model,
):
    n_batch = 0
    accuracy_history = []
    accuracy_batch = 0.0

    model.eval()
    with torch.no_grad():
        for batch, (data, label) in enumerate(testDataSet):
          # data te totes les images del batch, i label te totes les etiquetes del batch
          data, label = data.to(device), label.to(device)

          # Forward pass
          output = model(data)

          n_batch += 1
          accuracy = compute_accuracy(output, label) / label.size(0)
          accuracy_history.append(accuracy)
          accuracy_batch += accuracy
          print('Test: Evolucion Batch {}: {:.4f}'.format(n_batch, accuracy))

        avg_accuracy_batch = accuracy_batch / n_batch
        print('Model Test: avg_accuracy:  {:.4f}'.format(avg_accuracy_batch))
