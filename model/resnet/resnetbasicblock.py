import torch
import torch.nn as nn


class ResNetBasicBlock(nn.Module):
    """
    Implementation of a building block of ResNet architecture from the paper 'Deep Residual Learning for Image
    Recognition' by He et al. 2015.
    """
    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initializes the ResNet block.

        Args:
            in_channels: number of input channels
            out_channels: number of output channels
        """
        super().__init__()
        stride = 2 if in_channels != out_channels else 1
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_features = out_channels)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_features=out_channels)
        self.relu = nn.ReLU()

        if in_channels != out_channels:
            self.sequential = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(num_features=out_channels)
            )
        else:
            self.sequential = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for a ResNt block.

        Args:
            x: input tensor of shape (batch-size, in_channels, height, width)

        Returns:
            Tensor of shape (batch-size, out_channels, height', width')
        """
        x_ = self.conv1(x)
        x_ = self.bn1(x_)
        x_ = self.relu(x_)
        x_ = self.conv2(x_)
        x_ = self.bn2(x_)
        return self.relu(x_ + self.sequential(x))

