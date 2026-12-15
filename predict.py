import torch
import torchvision.transforms as transforms
from PIL import Image
from resnet34 import ResNet34



def predict(img_path: str, model_name: str = "rn34_0.1_0.9_50") -> tuple[str, float, Image.Image]:
    """
    Predicts whether a CT-scan is of class 'non-informative', 'negative' or 'positive'

    Args:
        img_path: path to the image.
        model_name: name of the model to use. Defaults to "rn34_0.1_0.9_50"

    Returns:
        A tuple containing the predicted class label, the certainty and the image itself.
    """

    model_path = f"../model_weights/{model_name}.pth"
    model = ResNet34()

    try:
        model_save_dict = torch.load(model_path)
        model_state_dict = model_save_dict["state_dict"]
        classes_dict_rev = model_save_dict["class_to_idx"]
        # Reverse dict
        classes_dict = {v: k for k, v in classes_dict_rev.items()}
    except KeyError:
        # Backwards compatibility to models where class_to_idx was not saved with the state dict
        model_state_dict = torch.load(model_path)
        classes_dict = {0: "NiCT", 1: "nCT", 2: "pCT"}

    model.load_state_dict(model_state_dict)
    model.eval()
    img_pil = Image.open(img_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    img = transform(img_pil).unsqueeze(0)

    logits = model(img)
    certs = torch.softmax(logits, dim=1)
    max_cert, max_cert_idx = torch.max(certs, dim=1)
    print(max_cert_idx)

    print(max_cert.item(), classes_dict[max_cert_idx.item()])
    return classes_dict[max_cert_idx.item()], max_cert.item(), img_pil
