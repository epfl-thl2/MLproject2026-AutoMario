import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class AddGaussianNoise:
    """Simulates grainy webcam sensor noise."""

    def __init__(self, std=0.03, p=0.5):
        self.std, self.p = std, p

    def __call__(self, x):
        if torch.rand(1) < self.p:
            x = (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)
        return x


class RandomGlare:
    """Simulates a soft lamp/window reflection on part of the monitor."""

    def __init__(self, strength=0.25, p=0.5):
        self.strength, self.p = strength, p

    def __call__(self, x):
        if torch.rand(1) < self.p:
            _, h, w = x.shape
            yy, xx = torch.meshgrid(
                torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij"
            )
            cx, cy = torch.rand(1).item(), torch.rand(1).item()
            blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.15)
            x = (x + blob.unsqueeze(0) * (torch.rand(1).item() * self.strength)).clamp(0.0, 1.0)
        return x


train_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.5),
    transforms.RandomAffine(degrees=2, translate=(0.03, 0.03), scale=(0.95, 1.05)),
    transforms.RandomPerspective(distortion_scale=0.08, p=0.5),
    transforms.ToTensor(),
    AddGaussianNoise(std=0.03, p=0.5),
    RandomGlare(strength=0.25, p=0.5),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
