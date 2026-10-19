# EDM-BG: E(3) Equivariant Diffusion Model for 3D Molecule Generation with Bond Graph

![overview](equivariant_diffusion/overview.png)

This repository is an extension of the official EDM (Equivariant Diffusion for Molecule Generation in 3D, Hoogeboom et al., 2022). It introduces a **Bond Graph (BG) augmented EGNN** as the dynamics module. The core idea is to keep E(3) equivariance while explicitly feeding local geometry at the chemical-bond and bond-angle level into the equivariant graph network, which improves the modelling of 3D molecular conformations.

## 1. Differences from the official EDM

| Module | Official EDM | EDM-BG (this repo) |
| --- | --- | --- |
| Edge features | Distance scalar / sin embedding only | Bond-length radial basis (Bessel RBF) + cutoff polynomial; two cutoff radii for atom-graph (6 A) and bond-graph (3 A) |
| Angular features | None | `AngleEncoder`: Fourier expansion of the angle between two bond vectors |
| Edge direction | None | Explicit normalized `bond_vectors`, used inside the equivariant coordinate update |
| EGNN layers | `GCL_atom` / `EquivariantUpdate_atom` | Adds `GCL_bond` / `EquivariantUpdate_bond`; each `EGNN` layer alternates updates between **atoms** and **bonds** |
| Force-field information | Atomic coordinates only | Two-body and three-body terms (bond length + bond angle) injected via the bond graph |
| Evaluation | Stability / validity only | New metric: **Jensen-Shannon divergence (JSD) of bond-angle distributions**, see `eval_analyze.py` |

The core implementation lives in:

- `egnn/encoders.py`: geometric encoders (`RadialBessel`, `CutoffPolynomial`, `Fourier`, `AngleEncoder`, `BondEncoder`, ...).
- `egnn/egnn_new.py`: `GCL_atom` / `GCL_bond` / `EquivariantUpdate_atom` / `EquivariantUpdate_bond` and the assembled `EGNN` module.
- `egnn/egnn_bond_graph/`: experimental iterations during development (`egnn_old.py`, `egnn_v1.py`, `egnn_v2.py`, `egnn_v3_equiv.py`); `model_for_egnn_v1.py` exposes `EGNN_dynamics_QM9`, the dynamics wrapper used by `main_qm9.py`.
- `train_test.py`: shared train / test / sampling routines, used by both QM9 and GEOM-Drugs.
- `eval_analyze.py`: sampling + stability analysis + the new bond-angle JSD (`get_angles_from_tensor`, `compute_jsd`).

## 2. Repository layout

```
EDM-BG/
|-- main_qm9.py              # QM9 / qm9_second_half training entry point
|-- main_geom_drugs.py       # GEOM-Drugs training entry point
|-- train_test.py            # Shared train / test / sampling helpers
|-- eval_analyze.py          # Evaluation: stability + bond-angle JSD
|-- eval_sample.py           # Visualization of generated samples
|-- eval_conditional_qm9.py  # Conditional QM9 generation (kept from official EDM)
|-- build_geom_dataset.py    # GEOM-Drugs preprocessing
|-- analyse_geom.py          # GEOM-Drugs dataset analysis
|-- train.sh                 # SLURM training script (QM9 + Drugs-BG)
|-- job_eval.sh              # SLURM evaluation script
|-- configs/
|   |-- datasets_config.py
|   `-- qm9_config.yaml
|-- egnn/                    # Custom equivariant graph networks (with bond graph)
|-- equivariant_diffusion/   # E(3) equivariant diffusion kernel + overview/training images
|-- data/                    # Pre-packaged GEOM-Drugs data
`-- outputs/                 # Pre-trained checkpoints shipped with this repo
    |-- edm_qm9_96_5/
    `-- edm_geom_drugs_bondgraph_v1/
```

## 3. Environment and dependencies

Minimal dependencies are listed in `requirements.txt`:

```
imageio
numpy
scipy
torch
torchvision
tqdm
wandb
```

`rdkit` is optional but used by `eval_conditional_qm9.py` and several molecular-metric helpers. The recommended setup is:

```bash
conda create -c conda-forge -n edm-bg rdkit
conda activate edm-bg
pip install -r requirements.txt
```

The provided `train.sh` / `job_eval.sh` scripts assume a SLURM cluster and load their own conda/cuDNN modules. On a plain workstation you can simply run `python main_qm9.py ...` directly.

## 4. Training

### 4.1 QM9

```bash
python main_qm9.py --n_epochs 3000 --exp_name edm_qm9_96_5 --n_stability_samples 300 \
  --diffusion_noise_schedule polynomial_2 --diffusion_noise_precision 1e-5 --diffusion_steps 1000 \
  --diffusion_loss_type l2 --batch_size 32 --nf 96 --n_layers 5 --lr 1e-4 --normalize_factors [1,4,10] \
  --resume outputs/edm_qm9_96_5 --start_epoch 1400 \
  --test_epochs 25 --ema_decay 0.9999
```

The model defaults to `egnn_dynamics`, i.e. the bond-graph augmented EGNN. The factor triplet `[1,4,10]` normalizes coordinates, categorical features, and integer features respectively.

### 4.2 GEOM-Drugs (Drugs-BG)

GEOM-Drugs data is already pre-packaged at `data/geom_drugs_30.npy` (30 low-energy conformers per molecule). To rebuild it from the raw summary:

```bash
python build_geom_dataset.py --data_dir data/geom --data_file drugs_summarized.json --conformations 30
```

Training entry point:

```bash
python main_geom_drugs.py --n_epochs 42 --exp_name edm_geom_drugs_bondgraph --n_stability_samples 100 \
  --diffusion_noise_schedule polynomial_2 --diffusion_steps 1000 \
  --diffusion_noise_precision 1e-5 --diffusion_loss_type l2 --batch_size 8 --nf 64 --n_layers 4 --lr 1e-4 \
  --normalize_factors [1,4,10] --test_epochs 1 --ema_decay 0.9999 --normalization_factor 1 \
  --model egnn_dynamics --visualize_every_batch 10000 --start_epoch 44
```

The GEOM-Drugs EGNN uses fully-connected message passing, so memory grows quickly with molecule size. The shipped checkpoint `outputs/edm_geom_drugs_bondgraph_v1/` (approx. `nf=64, n_layers=4, batch_size=8`) is a mid-training snapshot saved at `start_epoch=44`.

### 4.3 Resume / checkpoint recovery

Both `main_qm9.py` and `main_geom_drugs.py` support resuming from a directory via `--resume`, which loads `args.pickle`, `generative_model_ema.npy`, and `optim.npy`. `--start_epoch` controls the epoch to continue from. A per-epoch snapshot `generative_model_ema_<epoch>.npy` is also written under `outputs/<exp_name>/` for backtracking.

## 5. Evaluation

### 5.1 Stability and bond-angle JSD

```bash
python eval_analyze.py --model_path outputs/edm_qm9_96_5 --n_samples 10000
```

The script reports val/test NLL, `mol_stable` / `atm_stable` ratios, and the **Jensen-Shannon divergence between real and generated bond-angle distributions** (101 bins over `[0, 180]` degrees). The relevant helpers are:

- `get_angles_from_tensor` in `eval_analyze.py`: extracts bond angles from the coordinate tensor (bond-length threshold 0.5 - 1.65 A).
- `compute_jsd` in `eval_analyze.py`: returns `JSD^2` between real and generated histograms.

### 5.2 Sample visualization

```bash
python eval_sample.py --model_path outputs/edm_qm9_96_5 --n_samples 10000
```

### 5.3 Conditional generation (kept from official EDM)

```bash
# Train a conditional model
python main_qm9.py --exp_name exp_cond_alpha --model egnn_dynamics --lr 1e-4 \
  --nf 192 --n_layers 9 --save_model True --diffusion_steps 1000 --sin_embedding False \
  --n_epochs 3000 --n_stability_samples 500 --diffusion_noise_schedule polynomial_2 \
  --diffusion_noise_precision 1e-5 --dequantization deterministic --include_charges False \
  --diffusion_loss_type l2 --batch_size 64 --normalize_factors [1,8,1] \
  --conditioning alpha --dataset qm9_second_half

# Property sweep sampling
python eval_conditional_qm9.py --generators_path outputs/exp_cond_alpha \
  --property alpha --n_sweeps 10 --task qualitative
```

Valid choices for `--conditioning` are `alpha / gap / homo / lumo / mu / Cv`.

## 6. Pre-trained checkpoints shipped in this repo

| Path | Dataset | Configuration | Notes |
| --- | --- | --- | --- |
| `outputs/edm_qm9_96_5/` | QM9 | `nf=96, n_layers=5, batch=32` | `eval_log.txt` records val NLL ~ -120.08, test NLL ~ -115.89, `mol_stable=0.816`, `atm_stable=0.981` |
| `outputs/edm_geom_drugs_bondgraph_v1/` | GEOM-Drugs | `nf=64, n_layers=4, batch=8, normalization_factor=1` | Mid-training checkpoint, intended to be resumed from `start_epoch=44` |

## 7. Memory and performance tips

- QM9 default (`batch_size=32`, `nf=96`, `n_layers=5`) fits comfortably on a 24 GB GPU; drop `batch_size` to 16 or 8 if it does not.
- GEOM-Drugs default (`batch_size=8`, `nf=64`, `n_layers=4`) is memory-sensitive because of the fully-connected message passing; if needed, lower `batch_size` to 2/4 or pass `--sequential` to sort samples by size.
- `eval_analyze.py` samples one conformer per molecule by default. `--n_samples 10000` is best run on a single A100 / 4090.

## 8. References

- Emiel Hoogeboom, Victor Garcia Satorras, Clement Vignac, et al. *Equivariant Diffusion for Molecule Generation in 3D.* NeurIPS 2022.
- Victor Garcia Satorras, Emiel Hoogeboom, Max Welling. *E(n) Equivariant Graph Neural Networks.* ICML 2021.
- Inspiration for bond-graph and angle encoding from CHGNet / GemNet.

## 9. License

This repository inherits the official EDM [MIT License](LICENSE).
