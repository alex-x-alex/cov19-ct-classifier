from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

def visualize_losses(model_names: str | list[str], model_base_path: str = "model_weights/model_losses/") -> None:
    """
    Visualize the losses from a file containing train and test loss  recorded during training..

    Args:
        model_names: The name(s) of the model to visualize the losses from.

    Returns:
        None
    """

    # Read Loss-files
    train_losses = []
    test_losses = []
    for model_name in model_names:
        train_losses_temp = []
        test_losses_temp = []
        path = f"{model_base_path}{model_name}_losses.txt"
        with open(file=path, mode="r") as f:
            train = True
            lines = f.readlines()
            for line in lines:
                if line == "-\n":
                    train = False
                else:
                    if train:
                        train_losses_temp.append(float(line))
                    else:
                        test_losses_temp.append(float(line))
        train_losses.append(train_losses_temp)
        test_losses.append(test_losses_temp)

    # Visualize Losses
    if isinstance(model_names, str):
        train_losses = np.array(train_losses[0])
        test_losses = np.array(test_losses[0])
        x_axis = np.arange(1, len(train_losses) + 1)
        plt.title(f"Losses - {model_names}")
        plt.plot(x_axis, train_losses, label="Train")
        plt.plot(x_axis, test_losses, label="Test")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        plt.savefig(f"model_weights/model_losses/{model_names}_losses.png", dpi=150) # Gets called from outside the package

    else:
        losses_by_model = {}
        for i, ele in enumerate(train_losses):
            losses_by_model[model_names[i]] = ele
        #test_losses = np.asarray(test_losses)
        plt.title("Losses")
        for i, model_name in enumerate(model_names):
            x_axis = np.arange(1, len(losses_by_model[model_name]) + 1)
            plt.plot(x_axis, losses_by_model[model_name], label=model_name)
        plt.xlabel("Epochs")
        plt.ylabel("Test Losses")
        plt.legend(loc="upper right")
        plt.savefig(f"{model_base_path}MultiLosses_train.png", dpi=150)
        plt.close()

        for i, ele in enumerate(test_losses):
            losses_by_model[model_names[i]] = ele
        #test_losses = np.asarray(test_losses)
        plt.title("Losses")
        for i, model_name in enumerate(model_names):
            x_axis = np.arange(1, len(losses_by_model[model_name]) + 1)
            plt.plot(x_axis, losses_by_model[model_name], label=model_name)
        plt.xlabel("Epochs")
        plt.ylabel("Test Losses")
        plt.legend(loc="upper right")
        plt.savefig(f"{model_base_path}MultiLosses_test.png", dpi=150)
        plt.close()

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
    plt.savefig(f"../model_weights/model_losses/{model_name}_conf_mtx.png", dpi=150)    # Gets called from inside the package
