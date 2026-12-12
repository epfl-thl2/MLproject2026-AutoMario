import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class ObstacleMobileNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = base.features  # pretrained ImageNet backbone (out: 576 ch)

        # Reduce channels first (576 -> 64), keep 2x4 spatial layout -> tiny head!
        self.head = nn.Sequential(
            nn.Conv2d(576, 64, kernel_size=1),
            nn.Hardswish(),
            nn.AdaptiveAvgPool2d((2, 4)),  # preserves left/right & top/bottom
            nn.Flatten(),                  # 64 * 2 * 4 = 512
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))