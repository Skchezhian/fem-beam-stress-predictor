"""
Synthetic FEM Data Generator — Euler-Bernoulli Cantilever Beam
==============================================================
Generates stress, deflection, and natural frequency data for cantilever beams
using analytical mechanics formulas (no FEM software required).

Physics:
  - Max deflection:   δ_max = FL³ / (3EI)
  - Max bending stress: σ_max = M·c / I  where M = F·L, c = h/2
  - First natural freq: f₁ = (1.875)² / (2π) · sqrt(EI / (ρA·L⁴))
  - Second moment of area (rectangular): I = b·h³ / 12
"""

import numpy as np
import pandas as pd
from pathlib import Path


def second_moment_of_area(b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """I = bh³/12 for rectangular cross-section."""
    return b * h**3 / 12


def max_deflection(F: np.ndarray, L: np.ndarray, E: np.ndarray,
                   I: np.ndarray) -> np.ndarray:
    """δ = FL³/(3EI) — tip deflection under point load."""
    return (F * L**3) / (3 * E * I)


def max_stress(F: np.ndarray, L: np.ndarray, h: np.ndarray,
               I: np.ndarray) -> np.ndarray:
    """σ = M·c/I where M=FL (fixed-end moment), c=h/2."""
    M = F * L
    c = h / 2
    return M * c / I


def natural_frequency(E: np.ndarray, I: np.ndarray, rho: np.ndarray,
                      A: np.ndarray, L: np.ndarray) -> np.ndarray:
    """First natural frequency of cantilever: f₁ = 1.875² / (2π) · sqrt(EI/ρAL⁴)."""
    beta_L = 1.87510  # first root of characteristic equation
    return (beta_L**2 / (2 * np.pi)) * np.sqrt(E * I / (rho * A * L**4))


def generate_dataset(n_samples: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic cantilever beam dataset by sampling parameter space.

    Input features (6):
      L    — beam length       [0.1, 2.0] m
      b    — cross-section width  [0.01, 0.1] m
      h    — cross-section height [0.01, 0.2] m
      E    — Young's modulus   [70e9, 210e9] Pa  (Al to steel range)
      rho  — density           [2700, 8000] kg/m³
      F    — applied tip load  [10, 10000] N

    Output targets (3):
      delta_max   — max tip deflection [m]
      sigma_max   — max bending stress [Pa]
      freq_1      — first natural frequency [Hz]
    """
    rng = np.random.default_rng(seed)

    L   = rng.uniform(0.1,  2.0,   n_samples)
    b   = rng.uniform(0.01, 0.10,  n_samples)
    h   = rng.uniform(0.01, 0.20,  n_samples)
    E   = rng.uniform(70e9, 210e9, n_samples)
    rho = rng.uniform(2700, 8000,  n_samples)
    F   = rng.uniform(10,   10000, n_samples)

    A = b * h
    I = second_moment_of_area(b, h)

    delta = max_deflection(F, L, E, I)
    sigma = max_stress(F, L, h, I)
    freq  = natural_frequency(E, I, rho, A, L)

    # Filter physically unreasonable samples (extreme slenderness, plastic regime)
    steel_yield = 250e6  # Pa
    valid = (sigma < steel_yield) & (delta < L) & (delta > 0) & (freq > 0)

    df = pd.DataFrame({
        "length_m":      L[valid],
        "width_m":       b[valid],
        "height_m":      h[valid],
        "youngs_modulus_Pa": E[valid],
        "density_kg_m3": rho[valid],
        "load_N":        F[valid],
        "deflection_m":  delta[valid],
        "stress_Pa":     sigma[valid],
        "nat_freq_Hz":   freq[valid],
    })

    print(f"Generated {len(df):,} valid samples from {n_samples:,} total")
    return df


if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    df = generate_dataset(n_samples=60_000)
    df.to_csv(out / "beam_dataset.csv", index=False)
    print(f"Saved to data/beam_dataset.csv")
    print(df.describe().round(4))
