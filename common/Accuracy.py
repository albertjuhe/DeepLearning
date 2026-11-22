import torch

def compute_accuracy(predicted_batch: torch.Tensor, label_batch: torch.Tensor) -> int:
    """
    Computes the number of correct predictions in a batch.

    Args:
        predicted_batch (torch.Tensor): The predicted outputs from the model (log probabilities).
        label_batch (torch.Tensor): The true labels for the batch.

    Returns:
        int: The number of correct predictions in the batch.
    """
    # Get the predicted class by taking the argmax of the log probabilities
    # torch.argmax(predicted_batch, dim=1) recorre cada fila (dim=1 significa "a lo largo de las columnas, por cada fila") y devuelve el índice de la columna donde está el valor máximo.
    # predicted_batch = torch.tensor([
    #     [-0.1, -2.3, -3.1],  # máximo en índice 0
    #     [-4.2, -0.3, -1.1],  # máximo en índice 1
    #     [-3.0, -2.5, -0.2],  # máximo en índice 2
    # ])
    #
    # torch.argmax(predicted_batch, dim=1)
    # tensor([0, 1, 2])
    predicted_classes = torch.argmax(predicted_batch, dim=1)

    # Compare with true labels and count correct predictions
    correct_predictions = (predicted_classes == label_batch).sum().item()

    return correct_predictions