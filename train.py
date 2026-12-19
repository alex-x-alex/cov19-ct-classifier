"""Starts the data-splitting and training process"""

from model.data_loader import data_loader
from model.resnet import ResNet34
from model.model_train_loop import train
from model.visualize import visualize_losses
from dotenv import find_dotenv, load_dotenv
from model.split_data import create_split_data
import torch.nn as nn
import torch.optim as optim
import torch
import os

if __name__ == '__main__':
    model = ResNet34()
    momentum = .9
    learning_rate = .1
    epochs = 1
    model_name = f"rn34_{learning_rate}_{momentum}_{epochs}"
    model_save_path = f"./model_weights/{model_name}.pth"
    model_losses_path = f"./model_weights/model_losses/{model_name}_losses.txt"
    # Env variables
    env_path = find_dotenv()
    load_dotenv(env_path)
    DATA_PATH_ORG = os.getenv("DATA_PATH_ORG")
    DATA_PATH = os.getenv("DATA_PATH_SPLIT")

    create_split_data(data_path_from=DATA_PATH_ORG, data_path_to=DATA_PATH, data_split={"train": .7, "test": .2, "val": .1})

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model.to(device)
    else:
        device = torch.device("cpu")
        print("MPS is not available.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(momentum=momentum, params=model.parameters(), lr=learning_rate)
    batch_size = 32

    train_dataloader, test_dataloader = data_loader(
        path=DATA_PATH,
        batch_size=batch_size)

    model_trained, train_losses, test_losses = train(model=model,
                                                     train_loader=train_dataloader,
                                                     test_loader=test_dataloader,
                                                     criterion=criterion,
                                                     optimizer=optimizer,
                                                     epochs=epochs,
                                                     device=device)

    # Save
    model_save_dict = {
        "state_dict": model_trained.state_dict(),
        "class_to_idx": train_dataloader.dataset.class_to_idx
    }
    os.makedirs(name=os.path.dirname(model_losses_path), exist_ok=True)
    torch.save(obj=model_save_dict, f=model_save_path)
    with open(file=model_losses_path, mode="w") as f:
        for loss in train_losses:
            f.write(f"{loss}\n")
        f.write("-\n")
        for loss in test_losses:
            f.write(f"{loss}\n")

    # Visualize Loses
    visualize_losses(model_names=model_name)