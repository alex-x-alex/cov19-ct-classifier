"""Tests the model on the validation data."""

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from dotenv import find_dotenv, load_dotenv
from resnet import ResNet34
from visualize import visualize_cofusion_matrix
import torch.nn as nn
import torch
import os


def validate(model_name: str) -> tuple[list[int], list[int], dict]:
    """
    ...
    """
    # Path for validation data
    env_path = find_dotenv()
    load_dotenv(env_path)
    val_dataset_path = os.path.join(os.getenv("DATA_PATH_SPLIT"), "val")

    # Data Loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    val_dataset = ImageFolder(val_dataset_path, transform=transform)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # Load model
    model = ResNet34()
    model_path = f"../model_weights/{model_name}.pth"
    model_save_dict = torch.load(model_path)
    state_dict = model_save_dict["state_dict"]
    class_to_idx = model_save_dict["class_to_idx"]
    model.load_state_dict(state_dict)
    if class_to_idx != val_dataset.class_to_idx:
        print("Class Label missmatch!")

    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model.to(device)
    else:
        device = torch.device("cpu")
        print("mps is not available")

    # Set loss function
    criterion = nn.CrossEntropyLoss()

    # Prediction
    running_loss = 0.0
    true_labels = []
    pred_labels = []
    model.eval()

    for i, (img, label) in enumerate(val_dataloader):
        img = img.to(device)
        label = label.to(device)
        logits = model(img)
        # Loss
        loss = criterion(logits, label)
        running_loss += loss.item()
        # Get Values for Confusion Matrix
        _, max_idx = torch.max(logits, dim=1)
        true_labels.append(label.item())
        pred_labels.append(max_idx.item())

    # Calculate loss
    val_loss = running_loss / len(val_dataloader)
    #print(f"Validation Loss: {val_loss:.4f}")

    # Confusion Matrix
    label_dict = val_dataset.class_to_idx
    visualize_cofusion_matrix(model_name, true_labels, pred_labels, label_dict=label_dict)

    return true_labels, pred_labels, label_dict


if __name__ == "__main__":
    # Generate confusion matrix
    _, _, _ = validate(model_name="rn34_0.1_0.9_1")
