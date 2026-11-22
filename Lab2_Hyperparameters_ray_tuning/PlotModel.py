import matplotlib.pyplot as plt

def plot_loss(avg_loss_history, accuracy_history):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(avg_loss_history, label='Loss history x epoch', color='blue')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch Number')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(accuracy_history, label='Accuracy average history x epoch', color='orange')
    plt.title('Average accuracy per Epoch')
    plt.xlabel('Epoch Number')
    plt.ylabel('Average accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()