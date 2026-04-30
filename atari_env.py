from __future__ import annotations

from collections import deque

import ale_py
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import AtariPreprocessing


gym.register_envs(ale_py)


SUPPORTED_GAMES = ("Enduro", "Atlantis", "RoadRunner")

ATARI_HUMAN_SCORES = {
    "enduro": 860.5,
    "atlantis": 29028.1,
    "roadrunner": 7845.0,
}

ATARI_RANDOM_SCORES = {
    "enduro": 0.0,
    "atlantis": 12850.0,
    "roadrunner": 11.5,
}


class ZeroDiscountOnLifeLoss(gym.Wrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._lives: int | None = None

    def _current_lives(self) -> int | None:
        ale = getattr(self.unwrapped, "ale", None)
        if ale is None:
            return None
        return int(ale.lives())

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._lives = self._current_lives()
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        lives = self._current_lives()
        zero_discount = False
        if self._lives is not None and lives is not None:
            zero_discount = lives < self._lives and lives > 0 and not terminated and not truncated
        self._lives = lives

        step_info = dict(info)
        step_info["zero_discount"] = bool(zero_discount)
        return observation, reward, terminated, truncated, step_info


class FrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, num_frames: int = 4) -> None:
        super().__init__(env)
        self.num_frames = num_frames
        self.frames: deque[np.ndarray] = deque(maxlen=num_frames)

        base_space = env.observation_space
        if not isinstance(base_space, spaces.Box):
            raise TypeError("Atari preprocessing must expose a Box observation space.")

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(num_frames, *base_space.shape),
            dtype=base_space.dtype,
        )

    def _stack(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.num_frames):
            self.frames.append(observation)
        return self._stack(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(observation)
        return self._stack(), reward, terminated, truncated, info


class RandomNoopsOnReset(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        min_noop_steps: int = 1,
        max_noop_steps: int = 30,
        noop_action: int = 0,
        seed: int | None = None,
    ) -> None:
        super().__init__(env)
        if max_noop_steps < min_noop_steps:
            raise ValueError("max_noop_steps must be greater than or equal to min_noop_steps.")
        self.min_noop_steps = int(min_noop_steps)
        self.max_noop_steps = int(max_noop_steps)
        self.noop_action = int(noop_action)
        self._rng = np.random.RandomState(seed)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        num_noops = int(self._rng.randint(self.min_noop_steps, self.max_noop_steps + 1))

        for _ in range(num_noops):
            observation, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                observation, info = self.env.reset()

        return observation, info


def canonical_game_name(game: str) -> str:
    cleaned = game.strip().lower()
    for supported in SUPPORTED_GAMES:
        if cleaned == supported.lower():
            return supported
    raise ValueError(f"Unsupported game '{game}'. Expected one of {SUPPORTED_GAMES}.")


def make_atari_env(game: str, seed: int, repeat_action_probability: float = 0.0) -> gym.Env:
    game_name = canonical_game_name(game)
    env = gym.make(
        f"ALE/{game_name}-v5",
        frameskip=1,
        repeat_action_probability=repeat_action_probability,
        full_action_space=False,
        max_num_frames_per_episode=108_000,
    )
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        terminal_on_life_loss=False,
        screen_size=84,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,
    )
    env = ZeroDiscountOnLifeLoss(env)
    env = FrameStack(env, num_frames=4)
    env = RandomNoopsOnReset(env, min_noop_steps=1, max_noop_steps=30, noop_action=0, seed=seed)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env


def human_normalized_score(game: str, score: float) -> float:
    key = canonical_game_name(game).lower()
    random_score = ATARI_RANDOM_SCORES[key]
    human_score = ATARI_HUMAN_SCORES[key]
    return (score - random_score) / (human_score - random_score)