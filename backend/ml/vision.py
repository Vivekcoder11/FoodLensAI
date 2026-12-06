"""Shared classifier architecture and preprocessing for training and serving."""
import torch
from torch import nn
from torchvision import models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def transform(training=False):
    steps = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if training else [transforms.Resize(256), transforms.CenterCrop(224)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

def model_for(classes, pretrained=False):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    return model

def load_classifier(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    classes = checkpoint['classes']
    model = model_for(classes)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), classes
