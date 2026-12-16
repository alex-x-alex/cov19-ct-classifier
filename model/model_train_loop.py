import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer


def train(model: nn.Module,
          train_loader: DataLoader,
          test_loader: DataLoader,
          optimizer: Optimizer,
          criterion: nn.Module,
          epochs: int,
          device: torch.device
          ) -> tuple[torch.nn.Module, list[float], list[float]]:
    """
    Trains the model.

    Args:
        model: the model to train.
        train_loader: the data loader for the training data.
        test_loader: the data loader for the testing data.
        optimizer: the optimization algorithm.
        criterion: the loss function.
        epochs: number of epochs.
        device: the device the model is placed on for training.

    Returns:
        The trained model as well as lists with the training and testing losses per epoch.
    """

    train_loss = []
    test_loss = []

    for epoch in range(epochs):
        # Training
        running_loss = 0.0
        model.train()
        for i, (img, label) in enumerate(train_loader, 0):
            img = img.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (i + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}, Batch {i + 1}, Batch-Loss: {loss.item()}")

        train_epoch_loss = running_loss / len(train_loader)
        train_loss.append(train_epoch_loss)


        # Testing
        running_loss = 0.0
        model.eval()
        with torch.no_grad():
            for i, (img, label) in enumerate(test_loader, 0):
                img = img.to(device)
                label = label.to(device)
                outputs = model(img)
                loss = criterion(outputs, label)
                running_loss += loss.item()
        test_epoch_loss = running_loss / len(test_loader)
        test_loss.append(test_epoch_loss)

        print(f"-- Epoch {epoch + 1}, Train-Loss: {train_epoch_loss}, Test-Loss: {test_epoch_loss} --")
    return model, train_loss, test_loss
