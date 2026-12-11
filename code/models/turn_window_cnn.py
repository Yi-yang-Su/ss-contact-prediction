"""Small sequence-only classifier for exact-start TURN window baselines."""
import torch
from torch import nn
from torch.nn import functional as F


class TurnWindowCNN(nn.Module):
    """One independently fitted classifier per binary or subtype task."""

    def __init__(self, num_classes: int, alphabet_size: int = 26):
        super().__init__()
        if num_classes < 2 or alphabet_size < 1:
            raise ValueError("expected a nonempty alphabet and at least two classes")
        self.alphabet_size = alphabet_size
        self.pair_conv = nn.Conv1d(alphabet_size, 16, kernel_size=2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 16, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, residue_codes: torch.Tensor) -> torch.Tensor:
        """Accept the four integer residue codes emitted by the sealed baseline builder."""
        if residue_codes.ndim != 2 or residue_codes.shape[1] != 4:
            raise ValueError("expected residue codes of shape (batch, 4)")
        if residue_codes.dtype not in (torch.uint8, torch.int64):
            raise TypeError("expected uint8 or int64 residue codes")
        one_hot = F.one_hot(residue_codes.long(), num_classes=self.alphabet_size)
        channels = one_hot.transpose(1, 2).to(self.pair_conv.weight.dtype)
        return self.classifier(F.relu(self.pair_conv(channels)))

