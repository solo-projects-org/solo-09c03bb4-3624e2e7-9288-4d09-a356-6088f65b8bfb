"""Server-side mutable model state: preset product vectors and step counter.

A single uvicorn worker serves the API.  All mutating training routes take
:attr:`ModelState.lock`, snapshot the whole state before a step and restore
the snapshot if the step fails or produces non-finite values, so a failed
step is rolled back atomically.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import torch

from .engine import DTYPE, make_preset_products


@dataclass(frozen=True)
class PresetConfig:
    seed: int
    n_products: int
    dim: int
    scale: float

    @classmethod
    def from_env(cls) -> "PresetConfig":
        return cls(
            seed=int(os.getenv("CTR_SEED", "20261208")),
            n_products=int(os.getenv("CTR_N_PRODUCTS", "6")),
            dim=int(os.getenv("CTR_DIM", "4")),
            scale=float(os.getenv("CTR_SCALE", "0.5")),
        )


class ModelState:
    """Holds the current preset product matrix and the completed-step number."""

    def __init__(self, config: PresetConfig | None = None):
        self.config = config or PresetConfig.from_env()
        self.lock = threading.RLock()
        self.step = 0
        self.products: torch.Tensor = make_preset_products(
            self.config.n_products,
            self.config.dim,
            self.config.seed,
            self.config.scale,
        )

    # -- snapshot / restore / commit ---------------------------------------

    def snapshot(self) -> tuple[torch.Tensor, int, PresetConfig]:
        """Return an independent copy of the state for rollback."""
        return self.products.detach().clone(), self.step, self.config

    def restore(self, snapshot: tuple[torch.Tensor, int, PresetConfig]) -> None:
        products, step, config = snapshot
        self.products = products.detach().clone().to(dtype=DTYPE)
        self.step = int(step)
        self.config = config

    def commit(self, products_after: torch.Tensor) -> int:
        """Commit a successful step: replace vectors and advance the step."""
        self.products = products_after.detach().clone().to(dtype=DTYPE)
        self.step += 1
        return self.step

    # -- reset -------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        n_products: int | None = None,
        dim: int | None = None,
        scale: float | None = None,
    ) -> PresetConfig:
        with self.lock:
            cfg = PresetConfig(
                seed=int(self.config.seed if seed is None else seed),
                n_products=int(self.config.n_products if n_products is None else n_products),
                dim=int(self.config.dim if dim is None else dim),
                scale=float(self.config.scale if scale is None else scale),
            )
            self.config = cfg
            self.products = make_preset_products(cfg.n_products, cfg.dim, cfg.seed, cfg.scale)
            self.step = 0
            return cfg

    # -- read helpers ------------------------------------------------------

    def products_list(self) -> list[list[float]]:
        return [[float(v) for v in row] for row in self.products.tolist()]

    def status(self, include_vectors: bool = True) -> dict:
        payload = {
            "step": self.step,
            "seed": self.config.seed,
            "n_products": self.config.n_products,
            "dim": self.config.dim,
            "scale": self.config.scale,
            "dtype": "float64",
            "device": "cpu",
        }
        if include_vectors:
            payload["products"] = self.products_list()
        return payload


# Process-wide singleton used by the FastAPI app.
state = ModelState()
