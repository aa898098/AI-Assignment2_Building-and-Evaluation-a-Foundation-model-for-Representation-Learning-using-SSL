from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output" / "2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class ResNet18Backbone(nn.Module):
    """
    Modified ResNet-18 backbone for CIFAR-10.

    Spec requirements:
    - No pretrained weights
    - Change first conv from 7x7 stride=2 to 3x3 stride=1 padding=1
    - Replace maxpool with identity
    - Remove final fully connected layer
    - Output representation dimension = 512
    """

    def __init__(self):
        super().__init__()

        model = models.resnet18(weights=None)

        model.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        model.maxpool = nn.Identity()
        model.fc = nn.Identity()

        self.encoder = model
        self.output_dim = 512

    def forward(self, x):
        h = self.encoder(x)
        return h


class ProjectionHead(nn.Module):
    """
    SimCLR projector head.

    Spec:
    512 inputs -> 512 hidden nodes -> 128 outputs
    """

    def __init__(self, input_dim=512, hidden_dim=512, output_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, h):
        z = self.net(h)
        return z


class SimCLRModel(nn.Module):
    """
    SimCLR model = backbone encoder + projector head.

    During SSL training:
    - Use projector output z for NT-Xent loss.
    - Normalize z before computing cosine similarity.

    During evaluation:
    - Use backbone output h as the learned representation.
    - Discard projector head.
    """

    def __init__(self):
        super().__init__()

        self.encoder = ResNet18Backbone()
        self.projector = ProjectionHead(
            input_dim=512,
            hidden_dim=512,
            output_dim=128,
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        z = F.normalize(z, dim=1)

        return h, z


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimCLRModel().to(device)
    model.eval()

    dummy_batch = torch.randn(8, 3, 32, 32).to(device)

    with torch.no_grad():
        h, z = model(dummy_batch)

    result = {
        "device": str(device),
        "input_shape": list(dummy_batch.shape),
        "backbone_output_shape": list(h.shape),
        "projector_output_shape": list(z.shape),
        "backbone_output_dim": h.shape[1],
        "projector_output_dim": z.shape[1],
        "resnet18_modified": {
            "conv1_kernel_size": list(model.encoder.encoder.conv1.kernel_size),
            "conv1_stride": list(model.encoder.encoder.conv1.stride),
            "conv1_padding": list(model.encoder.encoder.conv1.padding),
            "maxpool_type": type(model.encoder.encoder.maxpool).__name__,
            "fc_type": type(model.encoder.encoder.fc).__name__,
            "pretrained_weights": False,
        },
        "parameter_count": {
            "total": count_parameters(model),
            "trainable": count_trainable_parameters(model),
        },
    }

    output_path = OUTPUT_DIR / "model_test.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print("Model test finished.")
    print("Output saved to:", output_path)
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()