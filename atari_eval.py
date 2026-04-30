from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from atari_env import canonical_game_name, human_normalized_score, make_atari_env
from atari_network import AtariQNetwork


def evaluate_policy(
    model: AtariQNetwork,
    game: str,
    seed: int,
    num_eval_frames: int,
    device: torch.device,
    epsilon: float = 0.01,
) -> float:
    env = make_atari_env(game, seed=seed + 10_000)
    model.eval()
    returns: list[float] = []
    frame_count = 0
    episode_index = 0
    last_partial_return = 0.0

    with torch.no_grad():
        while frame_count < num_eval_frames:
            state, _ = env.reset(seed=seed + 10_000 + episode_index)
            done = False
            total_reward = 0.0

            while not done and frame_count < num_eval_frames:
                if torch.rand(1).item() < epsilon:
                    action = env.action_space.sample()
                else:
                    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                    action = int(model(state_tensor).argmax(dim=1).item())

                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                frame_count += 4
                state = next_state
                done = terminated or truncated

            if done:
                returns.append(total_reward)
            else:
                last_partial_return = total_reward
            episode_index += 1

    env.close()
    if not returns:
        returns = [last_partial_return]
    return float(sum(returns) / max(len(returns), 1))


def load_online_network(checkpoint_path: str | Path, device: torch.device) -> tuple[AtariQNetwork, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = AtariQNetwork(
        num_actions=int(checkpoint["num_actions"]),
        use_layernorm=bool(checkpoint["use_layernorm"]),
    ).to(device)
    model.load_state_dict(checkpoint["online_state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    game: str,
    seed: int,
    num_eval_frames: int,
    device: torch.device,
    epsilon: float = 0.01,
) -> dict[str, float]:
    model, checkpoint = load_online_network(checkpoint_path, device)
    mean_return = evaluate_policy(
        model=model,
        game=canonical_game_name(game),
        seed=seed,
        num_eval_frames=num_eval_frames,
        device=device,
        epsilon=epsilon,
    )
    return {
        "eval_return": mean_return,
        "human_normalized_score": human_normalized_score(game, mean_return),
        "checkpoint_frame": float(checkpoint["frame"]),
    }