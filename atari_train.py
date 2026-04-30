from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import random
import signal
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from tqdm import tqdm

from atari_env import SUPPORTED_GAMES, canonical_game_name, human_normalized_score, make_atari_env
from atari_eval import evaluate_policy
from atari_network import AtariQNetwork


@dataclass(frozen=True)
class MethodSpec:
    base_optimizer: str
    use_layernorm: bool = False
    use_proposed_controller: bool = False
    use_grad_clip: bool = False


# These method definitions are the benchmark contract for the current codebase.
METHOD_SPECS: dict[str, MethodSpec] = {
    "rmsprop": MethodSpec(base_optimizer="rmsprop"),
    "rmsprop_layernorm": MethodSpec(base_optimizer="rmsprop", use_layernorm=True),
    "rmsprop_proposed": MethodSpec(base_optimizer="rmsprop", use_proposed_controller=True),
}

METHODS = tuple(METHOD_SPECS)
CORE_METHODS = (
    "rmsprop",
    "rmsprop_layernorm",
    "rmsprop_proposed",
)
PROPOSED_LAYERED_METHODS = CORE_METHODS
GRAD_CLIP_LAYERED_METHODS = tuple()

DEFAULT_PROPOSED_SAFE_RATIO = 1.0
# Inactive in the current 4-method benchmark. Keep the old Adam default parked here for later reuse.
# DEFAULT_ADAM_LR = 6.25e-5
DEFAULT_RMSPROP_LR = 2.5e-4
DEFAULT_RMSPROP_EPS = 0.01 / 32**2
DEFAULT_SGD_LR = 1e-4
DEFAULT_GRAD_ERROR_BOUND = 1.0 / 32
DEFAULT_PROPOSED_ALPHA = 1.0
DEFAULT_REPLAY_CAPACITY = 1_000_000
DEFAULT_LEARNING_STARTS = 50_000
DEFAULT_TARGET_UPDATE_INTERVAL = 30_000
DEFAULT_EPSILON_DECAY_STEPS = 1_000_000
DEFAULT_EVALUATION_FRAMES = 500_000
DEFAULT_TRAIN_ITERATION_FRAMES = 1_000_000
DEFAULT_TRAIN_ITERATION_AGENT_STEPS = DEFAULT_TRAIN_ITERATION_FRAMES // 4

PROPOSED_SAFE_RATIO_SEARCH_VALUES = (1.0,)
PROPOSED_ALPHA_SEARCH_VALUES = (0.1, 1.0, 5.0, 10.0, 20.0, 50.0)
PROPOSED_RHO_SEARCH_VALUES = (1.0,)

FRAMES_PER_AGENT_STEP = 4
MAIN_TRAIN_AGENT_STEPS = 50_000_000
MAIN_TRAIN_EMULATOR_FRAMES = MAIN_TRAIN_AGENT_STEPS * FRAMES_PER_AGENT_STEP
GRID_SEARCH_AGENT_STEPS = 1_000_000
GRID_SEARCH_EMULATOR_FRAMES = GRID_SEARCH_AGENT_STEPS * FRAMES_PER_AGENT_STEP


@dataclass
class TrainConfig:
    games: tuple[str, ...] = SUPPORTED_GAMES
    methods: tuple[str, ...] = METHODS
    seeds: tuple[int, ...] = (1, 2, 3)
    total_agent_steps: int = MAIN_TRAIN_AGENT_STEPS
    main_agent_steps: int = MAIN_TRAIN_AGENT_STEPS
    main_emulator_frames: int = MAIN_TRAIN_EMULATOR_FRAMES
    grid_agent_steps: int = GRID_SEARCH_AGENT_STEPS
    grid_emulator_frames: int = GRID_SEARCH_EMULATOR_FRAMES
    replay_capacity: int = DEFAULT_REPLAY_CAPACITY
    batch_size: int = 32
    gamma: float = 0.99
    learning_rate: float = DEFAULT_SGD_LR
    adam_eps: float = 1e-8
    rmsprop_eps: float = DEFAULT_RMSPROP_EPS
    learning_starts: int = DEFAULT_LEARNING_STARTS
    train_frequency: int = 4
    target_update_interval: int = DEFAULT_TARGET_UPDATE_INTERVAL
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = DEFAULT_EPSILON_DECAY_STEPS
    evaluation_frames: int = DEFAULT_EVALUATION_FRAMES
    clip_rewards: bool = True
    grad_error_bound: float = DEFAULT_GRAD_ERROR_BOUND
    grad_clip_norm: float = 1.0
    proposed_safe_ratio: float = DEFAULT_PROPOSED_SAFE_RATIO
    proposed_alpha: float = DEFAULT_PROPOSED_ALPHA
    proposed_rho: float = 1.0
    tuned_params_by_game: dict[str, dict[str, dict[str, Any]]] | None = None
    heatmap_batch_size: int = 24
    log_interval: int = 5_000
    checkpoint_interval: int = 100_000  # 24 hours in seconds, for long SLURM jobs
    allow_resume: bool = True


class _ClipGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
        ctx.lower = lower
        ctx.upper = upper
        return tensor

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return grad_output.clamp(ctx.lower, ctx.upper), None, None


def _clip_gradient(tensor: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    return _ClipGradient.apply(tensor, lower, upper)


def _batch_double_q_learning(
    q_tm1: torch.Tensor,
    a_tm1: torch.Tensor,
    r_t: torch.Tensor,
    discount_t: torch.Tensor,
    q_target_t: torch.Tensor,
    q_t: torch.Tensor,
) -> torch.Tensor:
    q_a_tm1 = q_tm1.gather(1, a_tm1.unsqueeze(1)).squeeze(1)
    best_actions = q_t.argmax(dim=1, keepdim=True)
    q_target_a_t = q_target_t.gather(1, best_actions).squeeze(1)
    target_tm1 = r_t + discount_t * q_target_a_t
    return target_tm1 - q_a_tm1


def _double_q_loss(td_errors: torch.Tensor, grad_error_bound: float) -> torch.Tensor:
    clipped_td_errors = _clip_gradient(td_errors, -grad_error_bound, grad_error_bound)
    losses = 0.5 * clipped_td_errors.pow(2)
    return losses.mean()


def _float_slug(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".12g").replace("-", "neg").replace(".", "p")
    return str(value).replace("-", "_").replace("/", "_")


def _search_combo_name(params: Mapping[str, Any]) -> str:
    if not params:
        return "default"
    return "__".join(f"{key}_{_float_slug(value)}" for key, value in sorted(params.items()))


def _mean_human_normalized_score(rows: list[dict[str, Any]]) -> float:
    scores = [human_normalized_score(str(row["game"]), float(row["eval_return"])) for row in rows]
    if not scores:
        raise RuntimeError("Grid search produced no evaluation rows.")
    return float(np.mean(scores))


def _recent_training_score(training_history_path: str | Path, window: int = 5) -> float:
    values: list[float] = []
    with Path(training_history_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            values.append(float(row["mean_episode_return_last_10"]))
    if not values:
        raise RuntimeError(f"No training-history rows found in {training_history_path}.")
    return float(np.mean(values[-window:]))


def _mean_recent_training_score(rows: list[dict[str, Any]], window: int = 5) -> float:
    scores = [_recent_training_score(str(row["training_history_path"]), window=window) for row in rows]
    if not scores:
        raise RuntimeError("Grid search produced no training-history rows.")
    return float(np.mean(scores))


def _dedup_float_values(values: tuple[float, ...]) -> tuple[float, ...]:
    deduped: list[float] = []
    for value in values:
        candidate = float(value)
        if not any(abs(candidate - existing) < 1e-12 for existing in deduped):
            deduped.append(candidate)
    return tuple(deduped)


def _default_params_for_method(method: str) -> dict[str, float]:
    spec = METHOD_SPECS[method]
    params: dict[str, float] = {}
    if spec.base_optimizer == "sgd":
        params["learning_rate"] = DEFAULT_SGD_LR
    # Inactive in the current 4-method benchmark. Keep the old Adam branch parked here for later reuse.
    # elif spec.base_optimizer == "adam":
    #     params["learning_rate"] = DEFAULT_ADAM_LR
    elif spec.base_optimizer == "rmsprop":
        params["learning_rate"] = DEFAULT_RMSPROP_LR

    if spec.use_proposed_controller:
        params["proposed_safe_ratio"] = DEFAULT_PROPOSED_SAFE_RATIO
        params["proposed_alpha"] = DEFAULT_PROPOSED_ALPHA
        params["proposed_rho"] = 1.0

    if spec.use_grad_clip:
        params["grad_clip_norm"] = 1.0

    return params


def _apply_method_params(config: TrainConfig, params: Mapping[str, Any]) -> TrainConfig:
    updates: dict[str, Any] = {}
    if "gamma_base" in params and "learning_rate" not in params:
        updates["learning_rate"] = float(params["gamma_base"])
    for key in (
        "learning_rate",
        "grad_clip_norm",
        "proposed_safe_ratio",
        "proposed_alpha",
        "proposed_rho",
    ):
        if key in params:
            updates[key] = float(params[key])
    if not updates:
        return config
    return replace(config, **updates)


def _resolve_method_config(config: TrainConfig, game: str, method: str) -> TrainConfig:
    game_name = canonical_game_name(game)
    params = _default_params_for_method(method)
    spec = METHOD_SPECS[method]

    if spec.base_optimizer == "sgd":
        params["learning_rate"] = float(config.learning_rate)
    elif spec.base_optimizer == "rmsprop" and config.learning_rate != DEFAULT_SGD_LR:
        params["learning_rate"] = float(config.learning_rate)

    if spec.use_proposed_controller:
        params["proposed_safe_ratio"] = float(config.proposed_safe_ratio)
        params["proposed_alpha"] = float(config.proposed_alpha)
        params["proposed_rho"] = float(config.proposed_rho)

    if spec.use_grad_clip:
        params["grad_clip_norm"] = float(config.grad_clip_norm)

    if config.tuned_params_by_game is not None:
        params.update(config.tuned_params_by_game.get(game_name, {}).get(method, {}))
    return _apply_method_params(config, params)


def _base_method_for_layered_variant(method: str) -> str:
    if method.endswith("_proposed"):
        return method.removesuffix("_proposed")
    if method.endswith("_grad_clip"):
        return method.removesuffix("_grad_clip")
    return method


def _params_for_method(game: str, method: str, tuned_params_by_game: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    game_name = canonical_game_name(game)
    params = _default_params_for_method(method)
    params.update(tuned_params_by_game.get(game_name, {}).get(method, {}))
    return params


def _record_fixed_method_params(
    output_dir: str | Path,
    config: TrainConfig,
    methods: set[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    output_path = Path(output_dir)
    search_root = output_path / "grid_search"
    search_root.mkdir(parents=True, exist_ok=True)

    recorded: dict[str, dict[str, dict[str, Any]]] = {
        canonical_game_name(game): {} for game in config.games
    }

    for game in config.games:
        game_name = canonical_game_name(game)
        for method in sorted(methods):
            params = _default_params_for_method(method)
            method_root = search_root / game_name.lower() / method
            method_root.mkdir(parents=True, exist_ok=True)
            with (method_root / "best_params.json").open("w") as handle:
                json.dump(
                    {
                        "game": game_name,
                        "method": method,
                        "selection_metric": "fixed_default",
                        "budget": {
                            "grid_agent_steps": config.grid_agent_steps,
                            "grid_emulator_frames": config.grid_emulator_frames,
                        },
                        "best_params": params,
                    },
                    handle,
                    indent=2,
                )
            recorded[game_name][method] = params

    return recorded


def _run_method_grid_search(
    output_dir: str | Path,
    config: TrainConfig,
    device: torch.device,
    method: str,
    param_grid: Mapping[str, tuple[float, ...]],
    inherited_params_by_game: dict[str, dict[str, Any]] | None = None,
    param_grid_by_game: dict[str, Mapping[str, tuple[float, ...]]] | None = None,
    selection_note: str | None = None,
) -> dict[str, dict[str, Any]]:
    selection_metric = "recent_training_mean_last5_then_eval_return"
    output_path = Path(output_dir)
    search_root = output_path / "grid_search"
    search_root.mkdir(parents=True, exist_ok=True)

    best_params_by_game: dict[str, dict[str, Any]] = {}
    best_results_by_game: dict[str, dict[str, Any]] = {}
    for game in config.games:
        game_name = canonical_game_name(game)
        inherited_params = dict((inherited_params_by_game or {}).get(game_name, {}))
        effective_param_grid = dict((param_grid_by_game or {}).get(game_name, param_grid))
        search_space = {key: list(values) for key, values in effective_param_grid.items()}
        param_names = sorted(effective_param_grid.keys())
        combos = list(product(*(effective_param_grid[name] for name in param_names)))
        if not combos:
            combos = [tuple()]
        method_root = search_root / game_name.lower() / method
        method_root.mkdir(parents=True, exist_ok=True)

        results: list[dict[str, Any]] = []
        best_result: dict[str, Any] | None = None

        for combo_values in combos:
            tuned_params = {name: float(value) for name, value in zip(param_names, combo_values)}
            resolved_params = dict(inherited_params)
            resolved_params.update(tuned_params)
            combo_name = _search_combo_name(resolved_params)
            combo_dir = method_root / combo_name
            combo_tuned_params = {game_name: {method: resolved_params}}

            combo_config = replace(
                config,
                games=(game_name,),
                methods=(method,),
                seeds=config.seeds,
                total_agent_steps=config.grid_agent_steps,
                tuned_params_by_game=combo_tuned_params,
            )
            rows = run_training(output_dir=combo_dir, config=combo_config, device=device)

            selection_score = _mean_recent_training_score(rows, window=5)
            score = _mean_human_normalized_score(rows)
            mean_eval_return = float(np.mean([float(row["eval_return"]) for row in rows]))
            result: dict[str, Any] = {
                "game": game_name,
                "method": method,
                "combo_name": combo_name,
                "grid_agent_steps": int(combo_config.grid_agent_steps),
                "grid_emulator_frames": int(combo_config.grid_emulator_frames),
                "selection_score": float(selection_score),
                "score": float(score),
                "mean_eval_return": mean_eval_return,
                "num_runs": len(rows),
                "run_summary_csv": str(combo_dir / "run_summary.csv"),
                "tuned_params_json": json.dumps(tuned_params, sort_keys=True),
                "inherited_params_json": json.dumps(inherited_params, sort_keys=True),
                "resolved_params_json": json.dumps(resolved_params, sort_keys=True),
            }
            for key, value in sorted(resolved_params.items()):
                result[key] = value
            results.append(result)

            if (
                best_result is None
                or selection_score > float(best_result["selection_score"])
                or (
                    abs(selection_score - float(best_result["selection_score"])) < 1e-12
                    and mean_eval_return > float(best_result["mean_eval_return"])
                )
            ):
                best_result = result

        assert best_result is not None

        dynamic_param_names = sorted(
            {
                key
                for result in results
                for key in result.keys()
                if key
                not in {
                    "game",
                    "method",
                    "combo_name",
                    "grid_agent_steps",
                    "grid_emulator_frames",
                    "selection_score",
                    "score",
                    "mean_eval_return",
                    "num_runs",
                    "run_summary_csv",
                    "tuned_params_json",
                    "inherited_params_json",
                    "resolved_params_json",
                }
            }
        )
        results_csv = method_root / "grid_search_results.csv"
        with results_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "game",
                    "method",
                    "combo_name",
                    "grid_agent_steps",
                    "grid_emulator_frames",
                    *dynamic_param_names,
                    "selection_score",
                    "score",
                    "mean_eval_return",
                    "num_runs",
                    "run_summary_csv",
                    "tuned_params_json",
                    "inherited_params_json",
                    "resolved_params_json",
                ],
            )
            writer.writeheader()
            for result in results:
                writer.writerow({key: result.get(key, "") for key in writer.fieldnames})

        best_params = json.loads(str(best_result["resolved_params_json"]))
        with (method_root / "grid_search_results.json").open("w") as handle:
            json.dump(
                {
                    "game": game_name,
                    "method": method,
                    "selection_metric": selection_metric,
                    "selection_note": selection_note,
                    "budget": {
                        "grid_agent_steps": config.grid_agent_steps,
                        "grid_emulator_frames": config.grid_emulator_frames,
                    },
                    "search_space": search_space,
                    "inherited_params": inherited_params,
                    "best_result": best_result,
                    "results": results,
                },
                handle,
                indent=2,
            )
        with (method_root / "best_params.json").open("w") as handle:
            json.dump(
                {
                    "game": game_name,
                    "method": method,
                    "selection_metric": selection_metric,
                    "selection_note": selection_note,
                    "budget": {
                        "grid_agent_steps": config.grid_agent_steps,
                        "grid_emulator_frames": config.grid_emulator_frames,
                    },
                    "inherited_params": inherited_params,
                    "best_params": best_params,
                    "best_result": best_result,
                },
                handle,
                indent=2,
            )

        best_params_by_game[game_name] = best_params
        best_results_by_game[game_name] = best_result

    with (search_root / f"best_{method}_params.json").open("w") as handle:
        json.dump(
            {
                "method": method,
                "selection_metric": selection_metric,
                "selection_note": selection_note,
                "budget": {
                    "grid_agent_steps": config.grid_agent_steps,
                    "grid_emulator_frames": config.grid_emulator_frames,
                    "main_agent_steps": config.main_agent_steps,
                    "main_emulator_frames": config.main_emulator_frames,
                },
                "best_params_by_game": best_params_by_game,
                "best_results_by_game": best_results_by_game,
            },
            handle,
            indent=2,
        )

    return best_params_by_game


def run_benchmark_grid_search(
    output_dir: str | Path,
    config: TrainConfig,
    device: torch.device,
    proposed_safe_ratio_values: tuple[float, ...] = PROPOSED_SAFE_RATIO_SEARCH_VALUES,
    proposed_alpha_values: tuple[float, ...] = PROPOSED_ALPHA_SEARCH_VALUES,
    proposed_rho_values: tuple[float, ...] = PROPOSED_RHO_SEARCH_VALUES,
) -> dict[str, dict[str, dict[str, Any]]]:
    requested_methods = set(config.methods)
    tuned_params_by_game: dict[str, dict[str, dict[str, Any]]] = {
        canonical_game_name(game): {} for game in config.games
    }

    fixed_methods: set[str] = set(requested_methods & {"rmsprop", "rmsprop_layernorm"})
    if requested_methods & {"rmsprop_proposed"}:
        fixed_methods.add("rmsprop")

    fixed_records = _record_fixed_method_params(output_dir=output_dir, config=config, methods=fixed_methods)
    for game_name, methods in fixed_records.items():
        tuned_params_by_game[game_name].update(methods)

    layered_proposed_methods = requested_methods & {
        "rmsprop_proposed",
    }
    for method in sorted(layered_proposed_methods):
        inherited_params_by_game: dict[str, dict[str, Any]] = {}
        param_grid_by_game: dict[str, Mapping[str, tuple[float, ...]]] = {}
        for game in config.games:
            game_name = canonical_game_name(game)
            base_method = _base_method_for_layered_variant(method)
            base_params = _params_for_method(game_name, base_method, tuned_params_by_game)
            inherited_params_by_game[game_name] = {
                "learning_rate": float(base_params["learning_rate"]),
            }
            param_grid_by_game[game_name] = {
                "proposed_safe_ratio": tuple(float(value) for value in proposed_safe_ratio_values),
                "proposed_alpha": tuple(float(value) for value in proposed_alpha_values),
                "proposed_rho": tuple(float(value) for value in proposed_rho_values),
            }

        best_layered = _run_method_grid_search(
            output_dir=output_dir,
            config=config,
            device=device,
            method=method,
            param_grid={},
            inherited_params_by_game=inherited_params_by_game,
            param_grid_by_game=param_grid_by_game,
            selection_note="Main RMSProp-proposed search on top of the fixed plain RMSProp learning rate.",
        )
        for game_name, params in best_layered.items():
            tuned_params_by_game[game_name][method] = params

    search_root = Path(output_dir) / "grid_search"
    for game_name, method_params in tuned_params_by_game.items():
        with (search_root / game_name.lower() / "best_method_params.json").open("w") as handle:
            json.dump(
                {
                    "game": game_name,
                    "selection_metric": "score_or_fixed_default",
                    "best_params_by_method": method_params,
                },
                handle,
                indent=2,
            )
    with (search_root / "best_method_params.json").open("w") as handle:
        json.dump(
            {
                "selection_metric": "score_or_fixed_default",
                "budget": {
                    "grid_agent_steps": config.grid_agent_steps,
                    "grid_emulator_frames": config.grid_emulator_frames,
                    "main_agent_steps": config.main_agent_steps,
                    "main_emulator_frames": config.main_emulator_frames,
                },
                "best_params_by_game": tuned_params_by_game,
            },
            handle,
            indent=2,
        )

    return tuned_params_by_game


class ReplayBuffer:
    def __init__(self, capacity: int, state_shape: tuple[int, ...]) -> None:
        self.capacity = capacity
        self.state_shape = state_shape
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.index = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        discount: float,
    ) -> None:
        self.states[self.index] = state
        self.next_states[self.index] = next_state
        self.actions[self.index] = action
        self.rewards[self.index] = reward
        self.discounts[self.index] = float(discount)
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return self.sample_by_indices(indices)

    def sample_by_indices(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "discounts": self.discounts[indices],
        }

    def __len__(self) -> int:
        return self.size


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # PyTorch exposes ROCm-managed AMD GPUs through the cuda namespace as well.
        torch.cuda.manual_seed_all(seed)


def epsilon_by_agent_step(agent_step: int, config: TrainConfig) -> float:
    if agent_step <= config.learning_starts:
        return float(config.epsilon_start)
    progress = min((agent_step - config.learning_starts) / float(config.epsilon_decay_steps), 1.0)
    return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)


class DoubleDQNAgent:
    def __init__(self, num_actions: int, method: str, config: TrainConfig, device: torch.device) -> None:
        self.method = method
        self.spec = METHOD_SPECS[method]
        self.config = config
        self.device = device
        self.use_layernorm = self.spec.use_layernorm

        self.online = AtariQNetwork(num_actions=num_actions, use_layernorm=self.use_layernorm).to(device)
        self.target = AtariQNetwork(num_actions=num_actions, use_layernorm=self.use_layernorm).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        if self.spec.base_optimizer == "sgd":
            self.optimizer = torch.optim.SGD(self.online.parameters(), lr=config.learning_rate)
        # Inactive in the current 4-method benchmark. Keep the old Adam optimizer branch parked here for later reuse.
        # elif self.spec.base_optimizer == "adam":
        #     self.optimizer = torch.optim.Adam(
        #         self.online.parameters(),
        #         lr=config.learning_rate,
        #         eps=config.adam_eps,
        #     )
        elif self.spec.base_optimizer == "rmsprop":
            self.optimizer = torch.optim.RMSprop(
                self.online.parameters(),
                lr=config.learning_rate,
                alpha=0.95,
                eps=config.rmsprop_eps,
                centered=True,
            )
        else:
            raise ValueError(f"Unsupported optimizer family '{self.spec.base_optimizer}'.")

    def act(self, state: np.ndarray, epsilon: float, action_space_n: int) -> int:
        if random.random() < epsilon:
            return random.randrange(action_space_n)
        state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return int(self.online(state_tensor).argmax(dim=1).item())

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def _batch_to_tensors(self, batch: dict[str, np.ndarray]) -> tuple[torch.Tensor, ...]:
        states = torch.from_numpy(batch["states"]).to(self.device)
        actions = torch.from_numpy(batch["actions"]).to(self.device)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device)
        next_states = torch.from_numpy(batch["next_states"]).to(self.device)
        discounts = torch.from_numpy(batch["discounts"]).to(self.device)
        return states, actions, rewards, next_states, discounts

    def train_step(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        states, actions, rewards, next_states, discounts = self._batch_to_tensors(batch)

        q_tm1 = self.online(states)
        with torch.no_grad():
            q_t = self.online(next_states)
            q_target_t = self.target(next_states)
            discount_t = self.config.gamma * discounts
        td_errors = _batch_double_q_learning(
            q_tm1=q_tm1,
            a_tm1=actions,
            r_t=rewards,
            discount_t=discount_t,
            q_target_t=q_target_t,
            q_t=q_t,
        )
        loss = _double_q_loss(td_errors, grad_error_bound=self.config.grad_error_bound)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_norm_sq = 0.0
        for parameter in self.online.parameters():
            if parameter.grad is not None:
                grad_norm_sq += float(parameter.grad.pow(2).sum().item())
        grad_norm = grad_norm_sq ** 0.5

        if self.spec.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=self.config.grad_clip_norm)

        if self.spec.use_proposed_controller:
            gamma_max_safe = self.config.proposed_safe_ratio * self.config.learning_rate
            effective_lr = min(
                self.config.learning_rate,
                gamma_max_safe / (1.0 + self.config.proposed_alpha * (grad_norm ** self.config.proposed_rho)),
            )
        else:
            effective_lr = self.config.learning_rate

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = float(effective_lr)

        self.optimizer.step()
        return {
            "loss": float(loss.item()),
            "step_size": float(effective_lr),
            "grad_norm": float(grad_norm),
        }


def save_checkpoint(
    agent: DoubleDQNAgent,
    agent_step: int,
    game: str,
    method: str,
    seed: int,
    num_actions: int,
    run_dir: Path,
    checkpoint_name: str = "checkpoint_final.pt",
    optimizer_state_dict: dict[str, Any] | None = None,
    last_loss: float | None = None,
    last_step_size: float | None = None,
    last_grad_norm: float | None = None,
) -> Path:
    checkpoint_path = run_dir / checkpoint_name
    payload: dict[str, Any] = {
        "frame": agent_step,
        "agent_step": agent_step,
        "emulator_frame": agent_step * FRAMES_PER_AGENT_STEP,
        "game": canonical_game_name(game),
        "method": method,
        "seed": seed,
        "num_actions": num_actions,
        "use_layernorm": agent.use_layernorm,
        "online_state_dict": agent.online.state_dict(),
        "target_state_dict": agent.target.state_dict(),
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if last_loss is not None:
        payload["last_loss"] = float(last_loss)
    if last_step_size is not None:
        payload["last_step_size"] = float(last_step_size)
    if last_grad_norm is not None:
        payload["last_grad_norm"] = float(last_grad_norm)

    torch.save(payload, checkpoint_path)
    return checkpoint_path


def _training_history_fieldnames() -> list[str]:
    return [
        "agent_step",
        "emulator_frame",
        "epsilon",
        "loss",
        "step_size",
        "grad_norm",
        "mean_episode_return_last_10",
        "completed_episodes",
        "nonzero_return_episodes",
        "nonzero_return_last_10",
    ]


def _read_training_history(training_csv: Path) -> list[dict[str, float]]:
    if not training_csv.exists():
        return []
    rows: list[dict[str, float]] = []
    with training_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({key: float(value) for key, value in row.items()})
    return rows


def _write_training_history(training_csv: Path, training_rows: list[dict[str, float]]) -> None:
    with training_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_training_history_fieldnames())
        writer.writeheader()
        for row in training_rows:
            writer.writerow(row)


def save_heatmap_batch(buffer: ReplayBuffer, batch_size: int, run_dir: Path) -> Path:
    indices = np.random.randint(0, len(buffer), size=batch_size)
    batch = buffer.sample_by_indices(indices)
    batch_path = run_dir / "heatmap_batch_final.npz"
    np.savez_compressed(batch_path, **batch)
    return batch_path


def train_single_run(
    game: str,
    method: str,
    seed: int,
    output_dir: Path,
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    game = canonical_game_name(game)
    if method not in METHODS:
        raise ValueError(f"Unsupported method '{method}'. Expected one of {METHODS}.")

    effective_config = _resolve_method_config(config, game, method)

    set_seed(seed)
    run_dir = output_dir / game.lower() / method / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    run_summary_path = run_dir / "run_summary.json"
    final_checkpoint_path = run_dir / "checkpoint_final.pt"
    latest_checkpoint_path = run_dir / "checkpoint_latest.pt"
    training_csv = run_dir / "training_history.csv"

    if run_summary_path.exists() and final_checkpoint_path.exists():
        with run_summary_path.open() as handle:
            return json.load(handle)

    env = make_atari_env(game, seed=seed)
    initial_state, _ = env.reset(seed=seed)
    buffer = ReplayBuffer(effective_config.replay_capacity, initial_state.shape)
    agent = DoubleDQNAgent(num_actions=env.action_space.n, method=method, config=effective_config, device=device)

    state = initial_state
    episode_return = 0.0
    completed_episode_returns: list[float] = []
    training_rows = _read_training_history(training_csv)
    last_loss = 0.0
    last_step_size = float(effective_config.learning_rate)
    last_grad_norm = 0.0
    start_step = 0

    if effective_config.allow_resume and latest_checkpoint_path.exists():
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        start_step = int(checkpoint.get("agent_step", 0))
        if start_step < effective_config.total_agent_steps:
            agent.online.load_state_dict(checkpoint["online_state_dict"])
            agent.target.load_state_dict(checkpoint["target_state_dict"])
            optimizer_state = checkpoint.get("optimizer_state_dict")
            if optimizer_state is not None:
                agent.optimizer.load_state_dict(optimizer_state)
            last_loss = float(checkpoint.get("last_loss", last_loss))
            last_step_size = float(checkpoint.get("last_step_size", last_step_size))
            last_grad_norm = float(checkpoint.get("last_grad_norm", last_grad_norm))
            # Resume from a clean episode; ALE env state itself is not persisted.
            state, _ = env.reset(seed=seed)

    if start_step >= effective_config.total_agent_steps:
        env.close()
        if run_summary_path.exists():
            with run_summary_path.open() as handle:
                return json.load(handle)
        raise RuntimeError(
            f"Found checkpoint at or beyond total_agent_steps for {game}-{method}-seed{seed} without run_summary.json."
        )

    interrupted = False

    def _handle_interrupt(signum: int, frame: Any) -> None:
        nonlocal interrupted
        interrupted = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_interrupt)
    signal.signal(signal.SIGINT, _handle_interrupt)

    progress = tqdm(
        range(start_step + 1, effective_config.total_agent_steps + 1),
        desc=f"{game}-{method}-seed{seed}",
        initial=start_step,
        total=effective_config.total_agent_steps,
    )
    for agent_step in progress:
        if interrupted:
            save_checkpoint(
                agent=agent,
                agent_step=agent_step - 1,
                game=game,
                method=method,
                seed=seed,
                num_actions=env.action_space.n,
                run_dir=run_dir,
                checkpoint_name="checkpoint_latest.pt",
                optimizer_state_dict=agent.optimizer.state_dict(),
                last_loss=last_loss,
                last_step_size=last_step_size,
                last_grad_norm=last_grad_norm,
            )
            _write_training_history(training_csv, training_rows)
            env.close()
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            raise RuntimeError(
                f"Training interrupted for {game}-{method}-seed{seed}; checkpoint_latest.pt saved for resume."
            )

        epsilon = epsilon_by_agent_step(agent_step, effective_config)
        action = agent.act(state, epsilon, env.action_space.n)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        raw_reward = float(reward)
        train_reward = float(np.clip(raw_reward, -1.0, 1.0)) if effective_config.clip_rewards else raw_reward
        transition_discount = 0.0 if done or bool(info.get("zero_discount", False)) else 1.0
        buffer.add(state, action, train_reward, next_state, transition_discount)
        episode_return += raw_reward
        state = next_state

        if agent_step >= effective_config.learning_starts and agent_step % effective_config.train_frequency == 0:
            stats = agent.train_step(buffer.sample(effective_config.batch_size))
            last_loss = stats["loss"]
            last_step_size = stats["step_size"]
            last_grad_norm = stats["grad_norm"]

        if agent_step % effective_config.target_update_interval == 0:
            agent.update_target()

        if done:
            completed_episode_returns.append(episode_return)
            episode_return = 0.0
            state, _ = env.reset()

        if agent_step % effective_config.log_interval == 0 or agent_step == effective_config.total_agent_steps:
            mean_last_10 = float(np.mean(completed_episode_returns[-10:])) if completed_episode_returns else 0.0
            completed_episodes = len(completed_episode_returns)
            nonzero_return_episodes = sum(ret != 0.0 for ret in completed_episode_returns)
            nonzero_return_last_10 = sum(ret != 0.0 for ret in completed_episode_returns[-10:])
            progress.set_postfix(
                loss=f"{last_loss:.3e}",
                eps=f"{epsilon:.3f}",
                return10=f"{mean_last_10:.2f}",
                episodes=str(completed_episodes),
                nz10=str(nonzero_return_last_10),
            )
            training_rows.append(
                {
                    "agent_step": float(agent_step),
                    "emulator_frame": float(agent_step * FRAMES_PER_AGENT_STEP),
                    "epsilon": float(epsilon),
                    "loss": float(last_loss),
                    "step_size": float(last_step_size),
                    "grad_norm": float(last_grad_norm),
                    "mean_episode_return_last_10": mean_last_10,
                    "completed_episodes": float(completed_episodes),
                    "nonzero_return_episodes": float(nonzero_return_episodes),
                    "nonzero_return_last_10": float(nonzero_return_last_10),
                }
            )

        if agent_step % effective_config.checkpoint_interval == 0:
            save_checkpoint(
                agent=agent,
                agent_step=agent_step,
                game=game,
                method=method,
                seed=seed,
                num_actions=env.action_space.n,
                run_dir=run_dir,
                checkpoint_name="checkpoint_latest.pt",
                optimizer_state_dict=agent.optimizer.state_dict(),
                last_loss=last_loss,
                last_step_size=last_step_size,
                last_grad_norm=last_grad_norm,
            )
            _write_training_history(training_csv, training_rows)

    env.close()
    signal.signal(signal.SIGTERM, prev_sigterm)
    signal.signal(signal.SIGINT, prev_sigint)

    if len(buffer) < effective_config.heatmap_batch_size:
        raise RuntimeError("Replay buffer is too small to save the gradient-similarity batch.")

    checkpoint_path = save_checkpoint(
        agent=agent,
        agent_step=effective_config.total_agent_steps,
        game=game,
        method=method,
        seed=seed,
        num_actions=env.action_space.n,
        run_dir=run_dir,
        checkpoint_name="checkpoint_final.pt",
        optimizer_state_dict=agent.optimizer.state_dict(),
        last_loss=last_loss,
        last_step_size=last_step_size,
        last_grad_norm=last_grad_norm,
    )
    heatmap_batch_path = save_heatmap_batch(buffer, effective_config.heatmap_batch_size, run_dir)
    eval_return = evaluate_policy(
        model=agent.online,
        game=game,
        seed=seed,
        num_eval_frames=effective_config.evaluation_frames,
        device=device,
        epsilon=0.01,
    )

    _write_training_history(training_csv, training_rows)

    summary = {
        "game": game,
        "method": method,
        "seed": seed,
        "learning_rate": float(effective_config.learning_rate),
        "adam_eps": float(effective_config.adam_eps),
        "rmsprop_eps": float(effective_config.rmsprop_eps),
        "grad_error_bound": float(effective_config.grad_error_bound),
        "grad_clip_norm": float(effective_config.grad_clip_norm),
        "proposed_safe_ratio": float(effective_config.proposed_safe_ratio),
        "proposed_alpha": float(effective_config.proposed_alpha),
        "proposed_rho": float(effective_config.proposed_rho),
        "clip_rewards": bool(effective_config.clip_rewards),
        "main_agent_steps": int(effective_config.main_agent_steps),
        "main_emulator_frames": int(effective_config.main_emulator_frames),
        "grid_agent_steps": int(effective_config.grid_agent_steps),
        "grid_emulator_frames": int(effective_config.grid_emulator_frames),
        "run_agent_steps": int(effective_config.total_agent_steps),
        "run_emulator_frames": int(effective_config.total_agent_steps * FRAMES_PER_AGENT_STEP),
        "evaluation_frames": int(effective_config.evaluation_frames),
        "eval_return": float(eval_return),
        "checkpoint_path": str(checkpoint_path),
        "heatmap_batch_path": str(heatmap_batch_path),
        "training_history_path": str(training_csv),
    }
    with run_summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)

    if latest_checkpoint_path.exists():
        latest_checkpoint_path.unlink()

    return summary


def _set_worker_device(device: torch.device) -> None:
    # Keep each worker from spawning large BLAS/OpenMP thread pools.
    # Multiple workers with unrestricted thread pools can thrash CPU caches
    # and degrade throughput on high-core NUMA nodes.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if device.type == "cuda" and device.index is not None and torch.cuda.is_available():
        torch.cuda.set_device(device)


def _run_game_group(
    game: str,
    output_dir: str | Path,
    config: TrainConfig,
    device_name: str,
) -> list[dict[str, Any]]:
    device = torch.device(device_name)
    _set_worker_device(device)

    rows: list[dict[str, Any]] = []
    for method in config.methods:
        for seed in config.seeds:
            rows.append(
                train_single_run(
                    game=game,
                    method=method,
                    seed=seed,
                    output_dir=Path(output_dir),
                    config=config,
                    device=device,
                )
            )
    return rows


def run_training(
    output_dir: str | Path,
    config: TrainConfig,
    device: torch.device,
    game_devices: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    # if game_devices:
    #     if len(game_devices) < len(config.games):
    #         raise ValueError(
    #             f"Received {len(game_devices)} game devices for {len(config.games)} games. "
    #             "Provide at least one device per game."
    #         )
    #
    #     max_workers = len(config.games)
    #     with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn")) as executor:
    #         futures = [
    #             executor.submit(
    #                 _run_game_group,
    #                 canonical_game_name(game),
    #                 output_path,
    #                 replace(config, games=(canonical_game_name(game),)),
    #                 game_devices[index],
    #             )
    #             for index, game in enumerate(config.games)
    #         ]
    #         for future in futures:
    #             all_rows.extend(future.result())
    # else:
    _set_worker_device(device)
    for game in config.games:
        for method in config.methods:
            for seed in config.seeds:
                row = train_single_run(
                    game=game,
                    method=method,
                    seed=seed,
                    output_dir=output_path,
                    config=config,
                    device=device,
                )
                all_rows.append(row)

    summary_csv = output_path / "run_summary.csv"
    with summary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "game",
                "method",
                "seed",
                "learning_rate",
                "adam_eps",
                "rmsprop_eps",
                "grad_error_bound",
                "grad_clip_norm",
                "proposed_safe_ratio",
                "proposed_alpha",
                "proposed_rho",
                "clip_rewards",
                "main_agent_steps",
                "main_emulator_frames",
                "grid_agent_steps",
                "grid_emulator_frames",
                "run_agent_steps",
                "run_emulator_frames",
                "evaluation_frames",
                "eval_return",
                "checkpoint_path",
                "heatmap_batch_path",
                "training_history_path",
            ],
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    with (output_path / "train_config.json").open("w") as handle:
        json.dump(asdict(config), handle, indent=2)

    return all_rows
