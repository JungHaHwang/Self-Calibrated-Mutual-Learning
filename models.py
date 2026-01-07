import torch.nn as nn

from torchvision.models import mobilenet_v3_large, resnet18

try:
    from torchvision.models import MobileNet_V3_Large_Weights, ResNet18_Weights
except ImportError:
    MobileNet_V3_Large_Weights = None
    ResNet18_Weights = None

try:
    import timm
except ImportError:
    timm = None


def build_mobilenetv3_large(num_classes: int, pretrained: bool = False):
    if MobileNet_V3_Large_Weights is not None:
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v3_large(weights=weights)
    else:
        model = mobilenet_v3_large(pretrained=pretrained)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def build_resnet18(num_classes: int, pretrained: bool = False):
    if ResNet18_Weights is not None:
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
    else:
        model = resnet18(pretrained=pretrained)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_mobileone_s0(num_classes: int, pretrained: bool = False):
    if timm is None:
        raise ImportError("timm is required for MobileOne-S0. Please install timm.")
    model = timm.create_model("mobileone_s0", pretrained=pretrained, num_classes=num_classes)
    return model


def build_model(model_name: str, num_classes: int, pretrained: bool = False):
    model_name = model_name.lower()
    if model_name == "mobilenetv3":
        return build_mobilenetv3_large(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "mobileone_s0":
        return build_mobileone_s0(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")
