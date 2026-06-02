"""
BeamSurrogate — Neural network surrogate for FEM cantilever beam analysis.

Predicts: max deflection, max bending stress, first natural frequency
from beam geometry and material parameters.

Replaces ~10-60 seconds of FEM solve time with <1 ms inference.
"""

import torch
import torch.nn as nn
from typing import List


class BeamSurrogate(nn.Module):
    """
    Multi-output MLP surrogate for cantilever beam mechanics.

    Design choices:
    - Separate output heads for each physical quantity (deflection, stress, frequency)
      allows each target to be learned independently, improving accuracy
    - Log-space targets: deflection and stress span many orders of magnitude,
      so we train on log(target) and exponentiate at inference
    - Batch normalization on inputs handles the wide range of physical units

    Input (6 features, log-transformed where appropriate):
        log(L), log(b), log(h), log(E), log(rho), log(F)

    Outputs (3, predicted in log-space):
        log(delta_max), log(sigma_max), log(freq_1)
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: List[int] = [256, 512, 256, 128],
        dropout: float = 0.05,
    ):
        super().__init__()

        self.input_bn = nn.BatchNorm1d(input_dim)

        # Shared trunk
        trunk_layers = []
        in_d = input_dim
        for out_d in hidden_dims:
            trunk_layers += [
                nn.Linear(in_d, out_d),
                nn.BatchNorm1d(out_d),
                nn.SiLU(),         # SiLU (Swish) smooth activation
                nn.Dropout(dropout),
            ]
            in_d = out_d
        self.trunk = nn.Sequential(*trunk_layers)

        # Separate output heads
        self.head_deflection = nn.Linear(in_d, 1)
        self.head_stress     = nn.Linear(in_d, 1)
        self.head_frequency  = nn.Linear(in_d, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 6) — log-transformed input features
        Returns:
            out: (N, 3) — [log_deflection, log_stress, log_frequency]
        """
        x = self.input_bn(x)
        features = self.trunk(x)
        return torch.cat([
            self.head_deflection(features),
            self.head_stress(features),
            self.head_frequency(features),
        ], dim=1)

    def predict_physical(self, x_raw: torch.Tensor) -> torch.Tensor:
        """
        End-to-end prediction in physical units.

        Args:
            x_raw: (N, 6) — raw features [L, b, h, E, rho, F]
        Returns:
            (N, 3) — [deflection_m, stress_Pa, frequency_Hz]
        """
        x_log = torch.log(x_raw.clamp(min=1e-12))
        log_preds = self(x_log)
        return torch.exp(log_preds)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
