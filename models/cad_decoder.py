"""CAD / assembly parameter decoder from JEPA + text latents.

Predicts a fixed assembly parameter vector that ``scripts/smoke_params_to_assembly``
/ ``constraints_to_geometry`` can turn into CadQuery STEP/STL. This is a
parametric assembly head — not freeform mesh generation.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

# The parameter layout and the constraint mapping live in a module that does
# not import torch, and are re-exported here so every existing import keeps
# working. Splitting them out is what lets the verification path -- which uses
# assembly_params_to_constraints and nothing else from this file -- run without
# a deep-learning framework installed.
from models.assembly_params import (  # noqa: E402,F401
    ASSEMBLY_PARAM_DIM,
    ASSEMBLY_PARAM_KEYS,
    _ASSEMBLY_SCALES,
    assembly_params_to_constraints,
)


def constraints_to_target_tensor(constraints: dict[str, Any]) -> torch.Tensor:
    """Normalize constraints into [0,1] regression targets."""
    scales = torch.tensor(_ASSEMBLY_SCALES, dtype=torch.float32)
    vals = []
    for key, scale in zip(ASSEMBLY_PARAM_KEYS, _ASSEMBLY_SCALES):
        raw = float(constraints.get(key, scale * 0.5))
        vals.append(max(0.0, min(1.0, raw / scale)))
    return torch.tensor(vals, dtype=torch.float32)


def tensor_to_params_mm(pred01: torch.Tensor) -> dict[str, float]:
    scales = torch.tensor(_ASSEMBLY_SCALES, dtype=pred01.dtype, device=pred01.device)
    mm = (pred01.detach().clamp(0, 1) * scales).cpu().tolist()
    if isinstance(mm, float):
        mm = [mm]
    return {k: float(v) for k, v in zip(ASSEMBLY_PARAM_KEYS, mm)}


class CadAssemblyDecoder(nn.Module):
    """MLP head: concat(geom_latent, text_latent) → assembly params in [0,1]."""

    def __init__(self, embed_dim: int = 128, hidden_dim: int | None = None, param_dim: int = ASSEMBLY_PARAM_DIM):
        super().__init__()
        hidden = hidden_dim or embed_dim * 2
        self.param_dim = param_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, param_dim),
            nn.Sigmoid(),
        )

    def forward(self, geom_latent: torch.Tensor, text_latent: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([geom_latent, text_latent], dim=-1))

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "CadAssemblyDecoder":
        m = cfg.get("model", {})
        d = m.get("cad_decoder", {})
        return cls(
            embed_dim=int(m.get("embed_dim", 128)),
            hidden_dim=d.get("hidden_dim"),
            param_dim=int(d.get("param_dim", ASSEMBLY_PARAM_DIM)),
        )
