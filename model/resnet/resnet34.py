import torch
import torch.nn as nn
from .resnetbasicblock import ResNetBasicBlock as rnbb

class ResNet34(nn.Module):
    """
    Full implementation of the ResNet-34 architecture from the paper 'Deep Residual Learning for Image Recognition'
    by He et al. 2015. adapted for the three classes NiCT, nCT and pCT.
    """
    def __init__(self) -> None:
        """
        Initializes the ResNet with the ResNet-34 architecture.
        """
        super().__init__()
        # conv1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(num_features=64)
        self.relu = nn.ReLU()
        # conv2_x
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2_1 = rnbb(in_channels=64, out_channels=64)
        self.conv2_2 = rnbb(in_channels=64, out_channels=64)
        self.conv2_3 = rnbb(in_channels=64, out_channels=64)
        # conv3_x
        self.conv3_0 = rnbb(in_channels=64, out_channels=128)
        self.conv3_1 = rnbb(in_channels=128, out_channels=128)
        self.conv3_2 = rnbb(in_channels=128, out_channels=128)
        self.conv3_3 = rnbb(in_channels=128, out_channels=128)
        # conv4_x
        self.conv4_0 = rnbb(in_channels=128, out_channels=256)
        self.conv4_1 = rnbb(in_channels=256, out_channels=256)
        self.conv4_2 = rnbb(in_channels=256, out_channels=256)
        self.conv4_3 = rnbb(in_channels=256, out_channels=256)
        self.conv4_4 = rnbb(in_channels=256, out_channels=256)
        self.conv4_5 = rnbb(in_channels=256, out_channels=256)
        # conv5_x
        self.conv5_0 = rnbb(in_channels=256, out_channels=512)
        self.conv5_1 = rnbb(in_channels=512, out_channels=512)
        self.conv5_2 = rnbb(in_channels=512, out_channels=512)
        # AvgPool
        self.avgpool = nn.AvgPool2d(kernel_size=7, stride=1)
        # Linear Layer
        self.linear = nn.Linear(in_features=512, out_features=3)
        # Softmax
        #self.dropout = nn.Softmax(dim=1)       Removed bc CrossEntropyLoss in TrainingLoop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the resNet-34 model.

        Args:
            x: input tensor of shape (batch-size, 3, 224, 224)

        Returns:
            Tensor of shape (batch-size, 3)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # conv2_x
        x = self.maxpool(x)
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.conv2_3(x)
        #  conv3_x
        x = self.conv3_0(x)
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.conv3_3(x)
        # conv4_x
        x = self.conv4_0(x)
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.conv4_3(x)
        x = self.conv4_4(x)
        x = self.conv4_5(x)
        # conv5_x
        x = self.conv5_0(x)
        x = self.conv5_1(x)
        x = self.conv5_2(x)
        # AvgPool
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        # Linear
        return self.linear(x)
