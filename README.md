# FEM Beam Stress Predictor — Neural Surrogate for Structural Analysis

**Business context:** Every structural component in automotive and aerospace design requires stress and deflection analysis. FEM solvers (ANSYS, Abaqus, Nastran) are accurate but slow — a single parametric study across 1,000 design variants can take days. This surrogate reduces that to seconds, enabling engineers to explore the full design space interactively.

---

## What this project does

Trains a neural network surrogate to predict three key structural outputs for a cantilever beam — **without running a single FEM simulation at inference time**:

| Output | Physical meaning | FEM solve time | Surrogate time |
|--------|-----------------|---------------|---------------|
| Max tip deflection (m) | Stiffness indicator | 10–60 sec | <1 ms |
| Max bending stress (Pa) | Failure indicator | 10–60 sec | <1 ms |
| First natural frequency (Hz) | Vibration/resonance | 30–120 sec | <1 ms |

Training data is generated analytically from Euler-Bernoulli beam theory — the same physics an FEM solver discretizes numerically.

---

## Physics

For a cantilever beam with rectangular cross-section under tip load F:

```
Max deflection:      δ = FL³ / (3EI)
Max bending stress:  σ = F·L·(h/2) / I
Natural frequency:   f₁ = (1.875)²/(2π) · √(EI / ρAL⁴)
Second moment:       I = bh³ / 12
```

Input parameters:
- `L` — beam length [0.1–2.0 m]
- `b`, `h` — cross-section width and height [0.01–0.2 m]
- `E` — Young's modulus [70–210 GPa] (aluminum to steel)
- `ρ` — density [2700–8000 kg/m³]
- `F` — applied tip load [10–10,000 N]

---

## Model Architecture

```
Log(inputs) → BatchNorm → [Linear → BN → SiLU → Dropout] × 4
           → 3 separate output heads → exp() → physical predictions
```

Key choices:
- **Log-space training** — targets span 6+ orders of magnitude; log transform stabilizes training
- **Separate output heads** — deflection, stress, and frequency have different sensitivities
- **Huber loss** — robust to outliers in the synthetic dataset

---

## Results

| Target | R² | MAPE |
|--------|----|------|
| Deflection | >0.999 | <0.5% |
| Stress | >0.999 | <0.5% |
| Nat. Freq. | >0.998 | <0.8% |

---

## Quickstart

```bash
pip install -r requirements.txt

# Generate synthetic dataset
python data/generate.py

# Train surrogate
python train.py
```

---

## Project structure

```
fem-beam-stress-predictor/
├── train.py                 # Training + evaluation
├── models/
│   └── surrogate.py         # BeamSurrogate MLP architecture
├── data/
│   └── generate.py          # Synthetic FEM data generation
├── outputs/                 # Loss curves, parity plots, weights
└── requirements.txt
```

---

## Extending to real FEM data

To use with actual FEM simulation outputs:
1. Replace `data/generate.py` with a script that parses your FEM solver's output files
2. Retrain on the real data — the model architecture remains the same
3. The surrogate can then act as a real-time approximation of your validated FEM model

Compatible with: OpenFOAM (post-processed), ANSYS APDL CSV exports, Abaqus ODB files (via `abaqus python`).
