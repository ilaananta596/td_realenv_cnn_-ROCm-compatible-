from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from atari_env import SUPPORTED_GAMES
from atari_plot import generate_all_plots, plot_all_heatmaps
from atari_train import (
    DEFAULT_EVALUATION_FRAMES,
    DEFAULT_GRAD_ERROR_BOUND,
    DEFAULT_EPSILON_DECAY_STEPS,
    DEFAULT_LEARNING_STARTS,
    DEFAULT_REPLAY_CAPACITY,
    DEFAULT_RMSPROP_EPS,
    DEFAULT_TARGET_UPDATE_INTERVAL,
    MAIN_TRAIN_AGENT_STEPS,
    METHODS,
    TrainConfig,
    run_benchmark_grid_search,
    run_training,
)


def resolve_device(device_name: str) -> torch.device:
    requested = device_name.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but no CUDA/HIP-compatible PyTorch GPU backend is available. "
                "On AMD ROCm builds, PyTorch still uses the 'cuda' device string."
            )
        return torch.device("cuda")

    if requested == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise RuntimeError("Requested --device mps, but Apple Metal Performance Shaders is unavailable.")
        return torch.device("mps")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device '{device_name}'. Expected one of: auto, cuda, mps, cpu.")


def add_common_training_args(parser: argparse.ArgumentParser, include_heatmap_batch: bool) -> None:
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help=(
            "Execution device. Use 'auto' to prefer GPU when available. "
            "PyTorch ROCm builds for AMD GPUs still use 'cuda' as the device name."
        ),
    )
    parser.add_argument("--games", nargs="+", choices=SUPPORTED_GAMES, default=list(SUPPORTED_GAMES))
    parser.add_argument(
        "--game-devices",
        nargs="+",
        help=(
            "Optional per-game device assignment, e.g. --game-devices cuda:0 cuda:1 cuda:2. "
            "When provided, games are trained in parallel, one worker per listed device."
        ),
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--total-agent-steps", type=int, default=MAIN_TRAIN_AGENT_STEPS)
    parser.add_argument("--total-frames", dest="total_agent_steps", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--evaluation-frames", type=int, default=DEFAULT_EVALUATION_FRAMES)
    parser.add_argument("--evaluation-episodes", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--learning-starts", type=int, default=DEFAULT_LEARNING_STARTS)
    parser.add_argument("--target-update-interval", type=int, default=DEFAULT_TARGET_UPDATE_INTERVAL)
    parser.add_argument("--train-frequency", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--replay-capacity", type=int, default=DEFAULT_REPLAY_CAPACITY)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--rmsprop-eps", type=float, default=DEFAULT_RMSPROP_EPS)
    parser.add_argument("--grad-error-bound", type=float, default=DEFAULT_GRAD_ERROR_BOUND)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.01)
    parser.add_argument("--epsilon-decay-steps", type=int, default=DEFAULT_EPSILON_DECAY_STEPS)
    parser.add_argument("--proposed-safe-ratio", type=float, default=1.0)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100_000,
        help="Write checkpoint_latest.pt every N agent steps (default: 86400, ~24h for SLURM jobs).",
    )
    parser.add_argument(
        "--resume",
        dest="allow_resume",
        action="store_true",
        help="Resume from checkpoint_latest.pt if present.",
    )
    parser.add_argument(
        "--no-resume",
        dest="allow_resume",
        action="store_false",
        help="Ignore checkpoint_latest.pt and start from scratch.",
    )
    parser.add_argument("--clip-rewards", dest="clip_rewards", action="store_true")
    parser.add_argument("--no-clip-rewards", dest="clip_rewards", action="store_false")
    parser.set_defaults(clip_rewards=True, allow_resume=True)
    if include_heatmap_batch:
        parser.add_argument("--heatmap-batch-size", type=int, default=24)


def add_grid_search_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--grid-search",
        dest="run_grid_search",
        action="store_true",
        help="Run the low-compute benchmark grid search before training and use the selected parameters.",
    )
    parser.add_argument("--proposed-safe-ratio-values", nargs="+", type=float, default=[1.0])
    parser.add_argument("--proposed-alpha-values", nargs="+", type=float, default=[0.1, 1.0, 5.0, 10.0, 20.0, 50.0])
    parser.add_argument("--proposed-rho-values", nargs="+", type=float, default=[1.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-compute Atari-100k Double DQN optimizer benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train all requested runs and write run_summary.csv")
    add_common_training_args(train_parser, include_heatmap_batch=True)
    add_grid_search_args(train_parser)

    grid_search_parser = subparsers.add_parser(
        "grid-search",
        help="Run the benchmark grid search and write best-parameter JSON files",
    )
    add_common_training_args(grid_search_parser, include_heatmap_batch=True)
    grid_search_parser.set_defaults(seeds=[1])
    add_grid_search_args(grid_search_parser)

    bars_parser = subparsers.add_parser("bars", help="Generate all benchmark summaries and bar plots")
    bars_parser.add_argument("--run-summary-csv", default="outputs/run_summary.csv")
    bars_parser.add_argument("--output-dir", default="outputs")

    heatmaps_parser = subparsers.add_parser("heatmaps", help="Generate all benchmark heatmap figures")
    heatmaps_parser.add_argument("--run-summary-csv", default="outputs/run_summary.csv")
    heatmaps_parser.add_argument("--output-dir", default="outputs")
    heatmaps_parser.add_argument("--seed", type=int, default=1)

    all_parser = subparsers.add_parser("all", help="Grid search, train, then build plots and heatmaps")
    add_common_training_args(all_parser, include_heatmap_batch=False)
    add_grid_search_args(all_parser)
    all_parser.add_argument("--heatmap-seed", type=int, default=1)
    return parser.parse_args()


def build_train_config(args: argparse.Namespace) -> TrainConfig:
    evaluation_frames = getattr(args, "evaluation_frames", DEFAULT_EVALUATION_FRAMES)
    legacy_eval_episodes = getattr(args, "evaluation_episodes", None)
    if legacy_eval_episodes is not None:
        evaluation_frames = int(legacy_eval_episodes) * 108_000

    return TrainConfig(
        games=tuple(args.games),
        methods=tuple(args.methods),
        seeds=tuple(args.seeds),
        total_agent_steps=args.total_agent_steps,
        main_agent_steps=args.total_agent_steps,
        main_emulator_frames=args.total_agent_steps * 4,
        evaluation_frames=evaluation_frames,
        learning_starts=getattr(args, "learning_starts", DEFAULT_LEARNING_STARTS),
        target_update_interval=getattr(args, "target_update_interval", DEFAULT_TARGET_UPDATE_INTERVAL),
        train_frequency=getattr(args, "train_frequency", 4),
        batch_size=getattr(args, "batch_size", 32),
        replay_capacity=getattr(args, "replay_capacity", DEFAULT_REPLAY_CAPACITY),
        learning_rate=getattr(args, "learning_rate", 1e-4),
        adam_eps=getattr(args, "adam_eps", 1e-8),
        rmsprop_eps=getattr(args, "rmsprop_eps", DEFAULT_RMSPROP_EPS),
        grad_error_bound=getattr(args, "grad_error_bound", DEFAULT_GRAD_ERROR_BOUND),
        grad_clip_norm=getattr(args, "grad_clip_norm", 1.0),
        epsilon_start=getattr(args, "epsilon_start", 1.0),
        epsilon_end=getattr(args, "epsilon_end", 0.01),
        epsilon_decay_steps=getattr(args, "epsilon_decay_steps", DEFAULT_EPSILON_DECAY_STEPS),
        proposed_safe_ratio=getattr(args, "proposed_safe_ratio", 1.0),
        clip_rewards=getattr(args, "clip_rewards", True),
        heatmap_batch_size=getattr(args, "heatmap_batch_size", 24),
        checkpoint_interval=getattr(args, "checkpoint_interval", 100_000),
        allow_resume=getattr(args, "allow_resume", True),
    )


def maybe_run_grid_search(args: argparse.Namespace, config: TrainConfig, device: torch.device) -> TrainConfig:
    if args.command != "grid-search" and not getattr(args, "run_grid_search", False):
        return config

    tuned_params_by_game = run_benchmark_grid_search(
        output_dir=args.output_dir,
        config=replace(config, seeds=(config.seeds[0],)),
        device=device,
        proposed_safe_ratio_values=tuple(args.proposed_safe_ratio_values),
        proposed_alpha_values=tuple(args.proposed_alpha_values),
        proposed_rho_values=tuple(args.proposed_rho_values),
    )
    return replace(config, tuned_params_by_game=tuned_params_by_game)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    config = build_train_config(args) if args.command in {"train", "grid-search", "all"} else None

    if args.command == "grid-search":
        maybe_run_grid_search(args, config, device)
        return

    if args.command == "train":
        tuned_config = maybe_run_grid_search(args, config, device)
        run_training(
            output_dir=args.output_dir,
            config=tuned_config,
            device=device,
            game_devices=tuple(args.game_devices) if args.game_devices else None,
        )
        return

    if args.command == "bars":
        generate_all_plots(args.run_summary_csv, args.output_dir)
        return

    if args.command == "heatmaps":
        plot_all_heatmaps(args.run_summary_csv, args.output_dir, args.seed, device)
        return

    tuned_config = maybe_run_grid_search(args, config, device)
    run_training(
        output_dir=args.output_dir,
        config=tuned_config,
        device=device,
        game_devices=tuple(args.game_devices) if args.game_devices else None,
    )
    run_summary_csv = Path(args.output_dir) / "run_summary.csv"
    generate_all_plots(run_summary_csv, args.output_dir)
    plot_all_heatmaps(run_summary_csv, args.output_dir, args.heatmap_seed, device)


if __name__ == "__main__":
    main()
