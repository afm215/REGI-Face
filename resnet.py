#### Implemntationg from torchvision with minor modifications https://pytorch.org/vision/stable/_modules/torchvision/models/resnet.html#resnet50
import torch
from torchvision import models
from torchvision.models.resnet import conv1x1, conv3x3, _resnet
from typing import Callable, Optional

import torch.nn as nn

class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition" https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """
    A wrapper for torchvision's ResNet models that outputs a 512-dimensional latent vector.
    """
    def __init__(self, model_name="r_50", normalized=True):
        """
        Initializes the ResNet model.

        Args:
            model_name (str): The name of the ResNet model to use. Options are "r_34", "r_50", "r_101".
            normalized (bool): If True, forward will retunr the vector on the unit hypersphere
        """
        super(ResNet, self).__init__()
        if model_name not in ["r_34", "r_50", "r_101"]:
            raise ValueError("Unsupported ResNet model name: {}".format(model_name))
        self.normalized = normalized
        if model_name == "r_34":
            self.backbone = models.resnet34()
        elif model_name == "r_50":
            self.backbone = _resnet(Bottleneck, [3, 4, 6, 3], None, True)
        elif model_name == "r_101":
            self.backbone = _resnet(Bottleneck, [3, 4, 23, 3], None, True)
        else:
            raise ValueError("Unsupported ResNet model name: {}".format(model_name))

        # Get the number of input features for the classifier
        # in_features = self.backbone.fc.in_features

        # Replace the final fully connected layer with a new one that outputs a 512-dim vector
        # This new layer will act as our feature embedding layer.

        if model_name == "r_34":
            self.backbone.fc = nn.Identity()
        else:
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 512)

    def forward(self, x):
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): The input tensor of shape (N, C, H, W).

        Returns:
            torch.Tensor: The output latent vector of shape (N, 512).
        """
        embs = self.backbone(x)
        if self.normalized:
            norm = torch.norm(embs, p=2, dim=1, keepdim=True) + 1e-6
            embs = embs.div(norm)
            return embs, norm
        return embs

if __name__ == '__main__':

    import ptflops
    import re
    # Example usage:
    
    # Create a ResNet-50 model
    model_50 = ResNet(model_name="r_50", normalized=True)
    model_50.eval()  # Set the model to evaluation mode

    # Create a dummy input tensor (e.g., a batch of 2 images, 3 channels, 224x224 pixels)
    dummy_input = torch.randn(2, 3, 112, 112)


    # Get the output latent vector
    with torch.no_grad():
        latent_vector, norm = model_50(dummy_input)

    print("ResNet-50 model created.")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output latent vector shape: {latent_vector.shape}")
    print("-" * 30)
    macs, params = ptflops.get_model_complexity_info(model_50, (3, 112, 112), as_strings=True, print_per_layer_stat=False)
    flops = eval(re.findall(r'([\d.]+)', macs)[0])*2
    flops_unit = re.findall(r'([A-Za-z]+)', macs)[0][0]
    flops = str(flops) + flops_unit + "FLOPS"
    print('FLOPS:  ' + flops)
    print('Params: ' + params)
    

    # Create a ResNet-34 model
    model_34 = ResNet(model_name="r_34", normalized=False)
    model_34.eval()
    latent_vector_34, norm = model_34(dummy_input)
    print("ResNet-34 model created.")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output latent vector shape: {latent_vector_34.shape}")
    print("-" * 30)
    macs, params = ptflops.get_model_complexity_info(model_34, (3, 112, 112), as_strings=True, print_per_layer_stat=False)
    flops = eval(re.findall(r'([\d.]+)', macs)[0])*2
    flops_unit = re.findall(r'([A-Za-z]+)', macs)[0][0]
    flops = str(flops) + flops_unit + "FLOPS"
    print('FLOPS:  ' + flops)
    print('Params: ' + params)
    print("-" * 30)

    # Create a ResNet-101 model
    model_101 = ResNet(model_name="r_101", normalized=True)
    model_101.eval()
    latent_vector_101, norm = model_101(dummy_input)
    print("ResNet-101 model created.")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output latent vector shape: {latent_vector_101.shape}")
    print("-" * 30)
    macs, params = ptflops.get_model_complexity_info(model_101, (3, 112, 112), as_strings=True, print_per_layer_stat=False)
    flops = eval(re.findall(r'([\d.]+)', macs)[0])*2
    flops_unit = re.findall(r'([A-Za-z]+)', macs)[0][0]
    flops = str(flops) + flops_unit + "FLOPS"
    print('FLOPS:  ' + flops)
    print('Params: ' + params)  