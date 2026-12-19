from validate import validate
from visualize import visualize_losses
import numpy as np
import os


def evaluation(model_names: list[str], model_base_path: str) -> None:
    """
    Calculates the metrics Accuracy, Precision, Recall, F1-Score for every given model.

    Args:
        model_names: list of model_names
        model_base_path: path to model metrics

    Returns:
        None
    """

    visualize_losses(model_names=model_names, model_base_path=model_base_path)

    results = []    # [Model-Name, Accuracy, Precision, Recall, F1-Score]
    for model_name in model_names:
        true_labels, pred_labels, class_to_idx = validate(model_name=model_name)

        #
        true_labels = np.array([true_labels])
        pred_labels = np.array([pred_labels])

        pos_label = class_to_idx["pCT"]
        neg_label = class_to_idx["nCT"]
        noinf_label = class_to_idx["NiCT"]

        tp = np.sum((true_labels == pos_label) & (pred_labels == pos_label))
        tn = np.sum((true_labels == neg_label) & (pred_labels == neg_label))
        fp = np.sum(((true_labels == neg_label) | (true_labels == noinf_label)) & (pred_labels == pos_label))
        fn = np.sum(((true_labels == pos_label) | (true_labels == noinf_label)) & (pred_labels == neg_label))

        acc = (tp + tn) / (tp + tn + fp + fn)
        pre = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * ((pre * rec) / (pre + rec))

        print(f"Model: {model_name} | Accuracy: {acc}, Precision: {pre}, Recall: {rec}, F1-Score: {f1}")
        results.append([model_name, acc, pre, rec, f1])

    build_md(results=results, save_path=model_base_path)


def build_md(results: list, save_path: str) -> None:
    """
    Builds an .md file listing the given results

    Args:
        results: List with Model-Name, Accuracy, Precision, Recall, F1-Score for every given model
        save_path: Path were the .md file is to be stored.

    Returns:
        None
    """

    # Transform results to group column values together
    #results_t = results.T.tolist()
    #print(results_t)

    save_path = os.path.join(save_path, "Evaluation.md")

    with open(file=save_path, mode="w") as f:
        f.write("# Model Results\n")
        # MultiLosses
        f.write("## Training Losses\n")
        f.write("![MultiLoss-Train](MultiLosses_train.png)\n")
        f.write("## Test Losses\n")
        f.write("![MultiLoss-test](MultiLosses_test.png)\n")
        # Metrics
        f.write("## Model Metrics\n\n")
        f.write(f"| **Model** | **Accuracy** | **Precision** | **Recall** | **F1-Score** |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for model_metrics in results:
            f.write(f"| {model_metrics[0]} | {model_metrics[1]:.3f} | {model_metrics[2]:.3f} | {model_metrics[3]:.3f} | {model_metrics[4]:.3f} |\n")
        f.write("\n\n")
        # Conf Matrix
        f.write("## Confusion Matrices\n")
        for model_metrics in results:
            f.write(f"![{model_metrics[0]}-Confusion Matrix]({model_metrics[0] + '_conf_mtx.png'})\n")



if __name__ == "__main__":
    model_names = ["rn34_0.1_0.9_10", "rn34_0.1_0.9_20", "rn34_0.01_0.9_20", "rn34_0.1_0.9_40", "rn34_0.1_0.9_50"]
    evaluation(model_names=model_names, model_base_path ="../model_weights/model_losses/")



