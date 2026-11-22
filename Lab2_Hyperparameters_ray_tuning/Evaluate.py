import torch
from LoadData import load_data

def test_accuracy(net, device="cpu", data_dir=None):
    _trainset, validationloader, testloader = load_data(data_dir)

    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            image_batch, labels = data
            image_batch, labels = image_batch.to(device), labels.to(device)
            outputs = net(image_batch)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return correct / total