# Low-Compute Atari-100k Optimizer Benchmark

This repo is a compact Atari Double DQN benchmark for two games:

- Freeway
- Kangaroo

The benchmark methods are:

- sgd
- proposed
- grad_clip_sgd
- adam
- rmsprop
- rmsprop_layernorm
- adam_proposed
- rmsprop_proposed
- rmsprop_layernorm_proposed
- adam_grad_clip
- rmsprop_grad_clip
- rmsprop_layernorm_grad_clip

## Current Training Stack

The codebase keeps a single shared Double DQN implementation with:

- one online network
- one target network
- the standard Atari CNN
- optional LayerNorm for the RMSProp+LayerNorm family
- Huber loss for all methods
- clipped rewards by default during training
- a real epsilon schedule by default

Atari environment setup is handled in [atari_env.py](atari_env.py), training and grid search in [atari_train.py](atari_train.py), evaluation in [atari_eval.py](atari_eval.py), plotting in [atari_plot.py](atari_plot.py), and the CLI in [main.py](main.py).

## Method Definitions

Core methods:

- `sgd`: plain SGD
- `proposed`: SGD with a shock-adaptive global stepsize controller
- `grad_clip_sgd`: SGD with gradient clipping
- `adam`: plain Adam
- `rmsprop`: plain RMSProp
- `rmsprop_layernorm`: RMSProp with the LayerNorm network

Layered proposed variants:

- `adam_proposed`
- `rmsprop_proposed`
- `rmsprop_layernorm_proposed`

For these methods, the optimizer state stays intact and only the scalar learning rate is changed per step.

Layered grad-clip variants:

- `adam_grad_clip`
- `rmsprop_grad_clip`
- `rmsprop_layernorm_grad_clip`

For these methods, the base optimizer stays intact and `clip_grad_norm_` is applied before `optimizer.step()`.

## Budget Accounting

The main training budget is counted in agent decisions / environment steps.

- default main budget: `100000` agent steps
- default emulator frames reported separately: `400000`
- default grid-search budget: `25000` agent steps
- default grid-search emulator frames: `100000`

Because `AtariPreprocessing(frame_skip=4)` is already used, the main loop counts agent steps directly and reports emulator frames separately.

## Grid Search

The reduced benchmark search is:

- `sgd`: lr in `[6.25e-5, 1e-4, 2.5e-4]`
- `proposed`: base lr in `[6.25e-5, 1e-4, 2.5e-4]`, alpha in `[0.05, 0.1]`, rho in `[1.0, 2.0]`, safe ratio fixed by default
- `grad_clip_sgd`: lr in `[6.25e-5, 1e-4, 2.5e-4]`, clip norm in `[1.0, 5.0]`
- `adam`: fixed lr `6.25e-5`
- `rmsprop`: fixed lr `2.5e-4`
- `rmsprop_layernorm`: lr in `[1e-4, 2.5e-4]`
- proposed-layered variants: tiny inherited alpha check
- grad-clip-layered variants: tiny inherited clip-norm check

Best parameters are written per game and per method under `grid_search/`.

## Install

```bash
conda activate td_gs_atari
pip install -r requirements.txt
AutoROM --accept-license
```

Install PyTorch separately for the target accelerator.

- NVIDIA CUDA build: install the CUDA wheel that matches your driver/runtime.
- AMD ROCm build: install the ROCm wheel that matches the cluster ROCm version.
- CPU-only: install the CPU wheel.

PyTorch uses the `cuda` device string for both NVIDIA CUDA and AMD ROCm builds, so this repo now exposes a generic `--device` flag while keeping PyTorch's backend naming.

## Commands

Run only grid search:

```bash
python main.py grid-search --output-dir outputs --device auto
```

Run grid search, then train the full benchmark:

```bash
python main.py train --output-dir outputs --grid-search --device auto
```

Train without running the search first:

```bash
python main.py train --output-dir outputs --device auto
```

Generate all summaries and bar plots from an existing run summary:

```bash
python main.py bars --run-summary-csv outputs/run_summary.csv --output-dir outputs
```

Generate all grouped heatmaps:

```bash
python main.py heatmaps --run-summary-csv outputs/run_summary.csv --output-dir outputs --seed 1 --device auto
```

Run the whole pipeline end to end:

```bash
python main.py all --output-dir outputs --grid-search --device auto
```

Use the convenience scripts:

```bash
bash run_full_pipeline.sh
bash run_smoke_pipeline.sh
```

For the RBCCPS AMD MI300X server, submit through SLURM instead of launching Python directly on the login shell:

```bash
sbatch run_rbccps_slurm.sh
```

Override defaults at submission time as needed:

```bash
sbatch --export=ALL,GPUS=2,CPUS_PER_TASK=16,MEMORY=64G,TIME_LIMIT=08:00:00,OUTPUT_ROOT=/mnt/data/$USER/td_runs run_rbccps_slurm.sh
```

## Main Outputs

The benchmark writes:

- `run_summary.csv`
- `train_config.json`
- `atari_hns_summary.csv`
- `core_hns_summary.csv`
- `core_relative_summary.csv`
- `proposed_layered_hns_summary.csv`
- `proposed_layered_relative_summary.csv`
- `grad_clip_layered_hns_summary.csv`
- `grad_clip_layered_relative_summary.csv`
- grouped bar plots for each comparison family
- grouped heatmaps for each comparison family
- per-game, per-method best-parameter JSON files under `grid_search/`
