from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from atari_env import SUPPORTED_GAMES, canonical_game_name, human_normalized_score
from atari_network import AtariQNetwork
from atari_train import CORE_METHODS, METHODS, _batch_double_q_learning, _double_q_loss


METHOD_COLORS = {
    "proposed": "#1b9e77",
    "rmsprop": "#66a61e",
    "rmsprop_layernorm": "#e7298a",
    "rmsprop_proposed": "#2ca02c",
}

CORE_BASELINE_MAP = {method: "rmsprop" for method in CORE_METHODS}
CORE_BASELINE_MAP["rmsprop"] = "rmsprop"


def _read_csv_rows(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _normalized_rows(run_summary_csv: str | Path) -> list[dict[str, float | str | int]]:
    rows = _read_csv_rows(run_summary_csv)
    if not rows:
        raise RuntimeError("run_summary.csv is empty. Train the models first.")

    normalized_rows: list[dict[str, float | str | int]] = []
    for row in rows:
        game = canonical_game_name(row["game"])
        method = row["method"]
        seed = int(row["seed"])
        eval_return = float(row["eval_return"])
        normalized_rows.append(
            {
                "game": game,
                "method": method,
                "seed": seed,
                "eval_return": eval_return,
                "human_normalized_score": human_normalized_score(game, eval_return),
            }
        )
    return normalized_rows


def build_absolute_summary(
    run_summary_csv: str | Path,
    output_dir: str | Path,
    methods: tuple[str, ...],
    filename: str,
) -> Path:
    normalized_rows = _normalized_rows(run_summary_csv)
    summary_rows: list[dict[str, float | str | int]] = []

    for game in SUPPORTED_GAMES:
        for method in methods:
            game_method_rows = [
                row for row in normalized_rows if row["game"] == game and row["method"] == method
            ]
            if not game_method_rows:
                continue

            scores = [float(row["human_normalized_score"]) for row in game_method_rows]
            summary_rows.append(
                {
                    "game": game,
                    "method": method,
                    "num_seeds": len(game_method_rows),
                    "mean_eval_return": float(np.mean([float(row["eval_return"]) for row in game_method_rows])),
                    "mean_human_normalized_score": float(np.mean(scores)),
                    "std_human_normalized_score": float(np.std(scores)),
                }
            )

    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "game",
                "method",
                "num_seeds",
                "mean_eval_return",
                "mean_human_normalized_score",
                "std_human_normalized_score",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    return output_path


def build_relative_summary(
    run_summary_csv: str | Path,
    output_dir: str | Path,
    methods: tuple[str, ...],
    baseline_map: dict[str, str],
    filename: str,
) -> Path:
    normalized_rows = _normalized_rows(run_summary_csv)
    score_by_key = {
        (str(row["game"]), str(row["method"]), int(row["seed"])): float(row["human_normalized_score"])
        for row in normalized_rows
    }

    summary_rows: list[dict[str, float | str | int]] = []
    for game in SUPPORTED_GAMES:
        for method in methods:
            game_method_rows = [
                row for row in normalized_rows if row["game"] == game and row["method"] == method
            ]
            if not game_method_rows:
                continue

            baseline_method = baseline_map[method]
            improvements: list[float] = []
            for row in game_method_rows:
                seed = int(row["seed"])
                baseline_key = (game, baseline_method, seed)
                if baseline_key not in score_by_key:
                    raise RuntimeError(
                        f"Missing baseline '{baseline_method}' for game '{game}' seed {seed} while summarizing '{method}'."
                    )
                improvements.append(float(row["human_normalized_score"]) - score_by_key[baseline_key])

            summary_rows.append(
                {
                    "game": game,
                    "method": method,
                    "baseline_method": baseline_method,
                    "num_seeds": len(improvements),
                    "mean_eval_return": float(np.mean([float(row["eval_return"]) for row in game_method_rows])),
                    "mean_human_normalized_score": float(
                        np.mean([float(row["human_normalized_score"]) for row in game_method_rows])
                    ),
                    "mean_hni_improvement": float(np.mean(improvements)),
                    "std_hni_improvement": float(np.std(improvements)),
                }
            )

    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "game",
                "method",
                "baseline_method",
                "num_seeds",
                "mean_eval_return",
                "mean_human_normalized_score",
                "mean_hni_improvement",
                "std_hni_improvement",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    return output_path


def build_relative_summary_per_seed(
    run_summary_csv: str | Path,
    output_dir: str | Path,
    methods: tuple[str, ...],
    baseline_map: dict[str, str],
    filename: str,
) -> Path:
    normalized_rows = _normalized_rows(run_summary_csv)
    score_by_key = {
        (str(row["game"]), str(row["method"]), int(row["seed"])): float(row["human_normalized_score"])
        for row in normalized_rows
    }

    summary_rows: list[dict[str, float | str | int]] = []
    for game in SUPPORTED_GAMES:
        for method in methods:
            game_method_rows = [
                row for row in normalized_rows if row["game"] == game and row["method"] == method
            ]
            if not game_method_rows:
                continue

            baseline_method = baseline_map[method]
            for row in game_method_rows:
                seed = int(row["seed"])
                baseline_key = (game, baseline_method, seed)
                if baseline_key not in score_by_key:
                    raise RuntimeError(
                        f"Missing baseline '{baseline_method}' for game '{game}' seed {seed} while summarizing '{method}'."
                    )

                summary_rows.append(
                    {
                        "game": game,
                        "seed": seed,
                        "method": method,
                        "baseline_method": baseline_method,
                        "eval_return": float(row["eval_return"]),
                        "human_normalized_score": float(row["human_normalized_score"]),
                        "hni_improvement": float(row["human_normalized_score"]) - score_by_key[baseline_key],
                    }
                )

    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "game",
                "seed",
                "method",
                "baseline_method",
                "eval_return",
                "human_normalized_score",
                "hni_improvement",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    return output_path


def _plot_bars(
    summary_csv: str | Path,
    output_dir: str | Path,
    value_field: str,
    std_field: str | None,
    output_name: str,
    title: str,
    xlabel: str,
) -> Path:
    rows = _read_csv_rows(summary_csv)
    output_path = Path(output_dir) / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_rows = []
    for row in rows:
        method = row["method"]
        label = f"{row['game']} / {method}"
        if "seed" in row and row["seed"] != "":
            label = f"{row['game']} / seed {row['seed']} / {method}"
        plot_rows.append(
            {
                "label": label,
                "method": method,
                "value": float(row[value_field]) * 100.0,
                "std": float(row[std_field]) * 100.0 if std_field else 0.0,
            }
        )

    plot_rows.sort(key=lambda row: row["value"], reverse=True)
    labels = [row["label"] for row in plot_rows]
    values = np.array([row["value"] for row in plot_rows], dtype=float)
    stds = np.array([row["std"] for row in plot_rows], dtype=float)
    colors = [METHOD_COLORS.get(str(row["method"]), "#165DCC") for row in plot_rows]
    y = np.arange(len(plot_rows))

    max_abs = max(float(np.max(np.abs(values))) if len(values) else 0.0, 1.0)
    text_pad = 0.02 * max_abs

    fig_height = max(4.5, 0.55 * len(plot_rows) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(y, values, xerr=stds, color=colors, edgecolor=colors, capsize=3)

    ax.axvline(0.0, color="#333333", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)

    for index, value in enumerate(values):
        if value >= 0:
            x_text = value + text_pad
            ha = "left"
        else:
            x_text = value - text_pad
            ha = "right"
        ax.text(x_text, index, f"{value:.1f}%", va="center", ha=ha, fontsize=9)

    x_min = min(float(np.min(values)) - 6 * text_pad, -0.2 * max_abs)
    x_max = max(float(np.max(values)) + 8 * text_pad, 0.2 * max_abs)
    ax.set_xlim(x_min, x_max)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def generate_all_plots(run_summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    outputs: list[Path] = []

    outputs.append(build_absolute_summary(run_summary_csv, output_dir, METHODS, "atari_hns_summary.csv"))

    core_absolute_csv = build_absolute_summary(run_summary_csv, output_dir, CORE_METHODS, "core_hns_summary.csv")
    outputs.append(core_absolute_csv)
    outputs.append(
        _plot_bars(
            core_absolute_csv,
            output_dir,
            value_field="mean_human_normalized_score",
            std_field="std_human_normalized_score",
            output_name="core_hns_bars.png",
            title="Four-method Atari optimizer comparison",
            xlabel="Human-normalized score (%)",
        )
    )

    core_relative_csv = build_relative_summary(
        run_summary_csv,
        output_dir,
        CORE_METHODS,
        CORE_BASELINE_MAP,
        "core_relative_summary.csv",
    )
    outputs.append(core_relative_csv)
    outputs.append(
        _plot_bars(
            core_relative_csv,
            output_dir,
            value_field="mean_hni_improvement",
            std_field="std_hni_improvement",
            output_name="core_relative_bars.png",
            title="Four-method comparison relative to RMSProp",
            xlabel="Human-normalized improvement vs RMSProp (%)",
        )
    )

    core_relative_per_seed_csv = build_relative_summary_per_seed(
        run_summary_csv,
        output_dir,
        CORE_METHODS,
        CORE_BASELINE_MAP,
        "core_relative_per_seed_summary.csv",
    )
    outputs.append(core_relative_per_seed_csv)
    outputs.append(
        _plot_bars(
            core_relative_per_seed_csv,
            output_dir,
            value_field="hni_improvement",
            std_field=None,
            output_name="core_relative_bars_per_seed.png",
            title="Per-seed comparison relative to RMSProp",
            xlabel="Human-normalized improvement vs RMSProp (%)",
        )
    )

    return outputs


def _load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> tuple[AtariQNetwork, AtariQNetwork]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    online = AtariQNetwork(
        num_actions=int(checkpoint["num_actions"]),
        use_layernorm=bool(checkpoint["use_layernorm"]),
    ).to(device)
    target = AtariQNetwork(
        num_actions=int(checkpoint["num_actions"]),
        use_layernorm=bool(checkpoint["use_layernorm"]),
    ).to(device)
    online.load_state_dict(checkpoint["online_state_dict"])
    target.load_state_dict(checkpoint["target_state_dict"])
    online.eval()
    target.eval()
    return online, target


def _flatten_gradients(model: AtariQNetwork) -> torch.Tensor:
    pieces = []
    for parameter in model.parameters():
        if parameter.grad is not None:
            pieces.append(parameter.grad.view(-1))
    if not pieces:
        return torch.zeros(1)
    return torch.cat(pieces)


def _transition_gradient_matrix(
    checkpoint_path: str | Path,
    batch_path: str | Path,
    device: torch.device,
    gamma: float = 0.99,
) -> np.ndarray:
    online, target = _load_checkpoint(checkpoint_path, device)
    batch = np.load(batch_path)

    gradients = []
    for index in range(len(batch["actions"])):
        online.zero_grad(set_to_none=True)
        state = torch.from_numpy(batch["states"][index : index + 1]).to(device)
        action = torch.tensor([int(batch["actions"][index])], device=device)
        reward = torch.tensor([float(batch["rewards"][index])], device=device)
        next_state = torch.from_numpy(batch["next_states"][index : index + 1]).to(device)
        discount = torch.tensor([float(batch["discounts"][index])], device=device)

        q_tm1 = online(state)
        with torch.no_grad():
            q_t = online(next_state)
            q_target_t = target(next_state)
            discount_t = gamma * discount

        td_errors = _batch_double_q_learning(
            q_tm1=q_tm1,
            a_tm1=action,
            r_t=reward,
            discount_t=discount_t,
            q_target_t=q_target_t,
            q_t=q_t,
        )

        loss = _double_q_loss(td_errors, grad_error_bound=1.0 / 32)
        loss.backward()
        gradients.append(_flatten_gradients(online).detach().cpu())

    gradient_tensor = torch.stack(gradients)
    norms = torch.linalg.norm(gradient_tensor, dim=1, keepdim=True).clamp_min(1e-12)
    normalized = gradient_tensor / norms
    similarity = normalized @ normalized.T
    return similarity.numpy()


def _plot_heatmap_group(
    rows: list[dict[str, str]],
    output_dir: str | Path,
    seed: int,
    device: torch.device,
    methods: tuple[str, ...],
    slug: str,
    title: str,
) -> list[Path]:
    outputs: list[Path] = []
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for game in SUPPORTED_GAMES:
        n_methods = len(methods)
        ncols = min(3, n_methods)
        nrows = math.ceil(n_methods / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.8 * nrows), constrained_layout=True)
        axes_flat = np.atleast_1d(axes).reshape(-1)
        image = None

        for axis, method in zip(axes_flat, methods):
            matching_row = next(
                (
                    row
                    for row in rows
                    if canonical_game_name(row["game"]) == game
                    and row["method"] == method
                    and int(row["seed"]) == seed
                ),
                None,
            )
            if matching_row is None:
                raise RuntimeError(
                    f"Missing run summary row for game '{game}', method '{method}', seed {seed}."
                )
            similarity = _transition_gradient_matrix(
                checkpoint_path=matching_row["checkpoint_path"],
                batch_path=matching_row["heatmap_batch_path"],
                device=device,
            )
            image = axis.imshow(similarity, vmin=-1.0, vmax=1.0, cmap="coolwarm")
            axis.set_title(f"{method} (seed {seed})")
            axis.set_xticks([])
            axis.set_yticks([])

        for axis in axes_flat[n_methods:]:
            axis.axis("off")

        assert image is not None
        fig.colorbar(image, ax=axes_flat[:n_methods].tolist(), shrink=0.88, pad=0.03, label="Gradient similarity")
        fig.suptitle(f"{game} {title}", y=1.02)
        output_path = output_root / f"{game.lower()}_{slug}_heatmaps.png"
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        outputs.append(output_path)

    return outputs


def plot_all_heatmaps(
    run_summary_csv: str | Path,
    output_dir: str | Path,
    seed: int,
    device: torch.device,
) -> list[Path]:
    rows = _read_csv_rows(run_summary_csv)
    outputs: list[Path] = []
    outputs.extend(
        _plot_heatmap_group(
            rows,
            output_dir,
            seed,
            device,
            CORE_METHODS,
            "core",
            "four-method gradient-similarity heatmaps",
        )
    )
    return outputs
