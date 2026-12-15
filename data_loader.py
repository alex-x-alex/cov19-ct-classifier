from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms
from dotenv import find_dotenv, load_dotenv
import os

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def data_loader(path: str, batch_size: int = 32) -> tuple[DataLoader, DataLoader]:
    """
    Makes data loaders for training and testing.

    Args:
        path: path to the root directory of the dataset.
        batch_size: batch size for the data loaders

    Returns:
        A tuple of data loaders. One for training and one for testing.
    """
    splits_paths = {"train": "", "test": ""}
    for split in list(splits_paths.keys()):
        splits_paths[split] = os.path.join(path, split)
        # ToDo: exclude ".DS_STORE"

    train_dataset = ImageFolder(root=splits_paths["train"], transform=train_transform)
    test_dataset = ImageFolder(root=splits_paths["test"], transform=test_transform)

    train_dl = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Dataloader sizes:\nTrain: {len(train_dl)} batches a {batch_size} examples\nTest: {len(test_dl)} batches a {batch_size} examples\n")

    return train_dl, test_dl


if __name__ == '__main__':
    env_path = find_dotenv()
    load_dotenv(env_path)
    data_path = os.getenv("DATA_PATH_SPLIT")
    train_dataloader, test_dataloader = data_loader(
        path=data_path,
        batch_size=256
    )
