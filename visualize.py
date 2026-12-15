from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

def visualize_losses(model_name: str) -> None:
    """
    Visualize the losses from a file containing train and test loss  recorded during training..

    Args:
        model_name: The name of the model to visualize the losses from.

    Returns:
        None
    """
    # Read Loss-file
    path = f"model_weights/model_losses/{model_name}_losses.txt"
    train_losses = []
    test_losses = []
    with open(file=path, mode="r") as f:
        train = True
        lines = f.readlines()
        for line in lines:
            if line == "-\n":
                train = False
            else:
                if train:
                    train_losses.append(float(line))
                else:
                    test_losses.append(float(line))

    # Visualize Losses
    train_losses = np.array(train_losses)
    test_losses = np.array(test_losses)
    x_axis = np.arange(1, len(train_losses) + 1)
    plt.title(f"Losses - {model_name}")
    plt.plot(x_axis, train_losses, label="Train")
    plt.plot(x_axis, test_losses, label="Test")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.savefig(f"model_weights/model_losses/{model_name}_losses.png", dpi=150)

def visualize_cofusion_matrix(model_name: str, true_labels: list[float], pred_labels: list[float], label_dict: dict) -> None:
    """
    Visualizing the confusion matrix.

    Args:
        model_name: Name of the model the cofusion matrix belongs to.
        true_labels: List of the true labels.
        pred_labels: List of the predicted labels by the model.
        label_dict: Dictionary containing the class name as key and the numeric label as value.

    Returns:
        None
    """

    cm = confusion_matrix(true_labels, pred_labels, labels=list(label_dict.values()))
    cm_display = ConfusionMatrixDisplay(cm, display_labels=list(label_dict.keys()))
    cm_display.plot()
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(f"model_weights/model_losses/{model_name}_conf_mtx.png", dpi=150)

if __name__ == "__main__":
    model_name = "rn34_0.1_0.9"
    visualize_losses(model_name=model_name)