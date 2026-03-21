"""Neural network model for chord classification from chroma features."""
import torch
import torch.nn as nn
from tabulate import tabulate


class ChordNet(nn.Module):
    """MLP for stacked chroma input. Input: [batch, feat_dim]."""
    def __init__(self, n_classes, feat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def print_model_summary(model, feat_dim):
    print(f"\nModel Architecture")
    print(f"{'='*70}")

    headers = ["Layer", "Type", "Output Shape", "Parameters"]
    rows = []
    total_params = 0

    x = torch.randn(1, feat_dim)
    hooks = []
    shapes = {}

    def make_hook(name):
        def hook(module, inp, out):
            if isinstance(out, torch.Tensor):
                shapes[name] = list(out.shape)
        return hook

    for name, module in model.named_modules():
        if name and not isinstance(module, (nn.Sequential, ChordNet)):
            hooks.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(x)
    if was_training:
        model.train()

    for h in hooks:
        h.remove()

    for name, module in model.named_modules():
        if name and not isinstance(module, (nn.Sequential, ChordNet)):
            n_params = sum(p.numel() for p in module.parameters())
            total_params += n_params
            shape_str = str(shapes.get(name, ""))
            type_str = module.__class__.__name__
            rows.append([name, type_str, shape_str, f"{n_params:,}" if n_params > 0 else ""])

    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print(f"\nTotal trainable parameters: {total_params:,}")
    print(f"{'='*70}\n")
