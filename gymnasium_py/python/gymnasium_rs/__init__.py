"""Gymnasium-compatible Python wrappers for Rust `gymnasium_rs` environments."""

from __future__ import annotations

import gymnasium as gym

from . import gymnasium_rs as _sys

NativeEnv = _sys.NativeEnv
NativeVectorEnv = _sys.NativeVectorEnv
HAS_ENVS = _sys.HAS_ENVS


class RustEnv(gym.Env):
    """Thin Gymnasium Env wrapper around a Rust-native environment."""

    def __init__(
        self,
        env_id: str,
        *,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> None:
        self._inner = NativeEnv(env_id, seed=seed, render_mode=render_mode)
        self.metadata = self._inner.metadata
        self.render_mode = self._inner.render_mode
        self.action_space = self._inner.action_space
        self.observation_space = self._inner.observation_space
        self.spec = None

    @property
    def unwrapped(self) -> "RustEnv":
        return self

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options:
            raise NotImplementedError(
                "RustEnv reset options are not supported by the scalar Python adapter yet"
            )
        return self._inner.reset(seed=seed)

    def step(self, action):
        return self._inner.step(action)

    def render(self):
        return self._inner.render()

    def close(self) -> None:
        self._inner.close()

    def __repr__(self) -> str:
        return f"RustEnv(id={self._inner.env_id!r})"


class RustVectorEnv(gym.vector.VectorEnv):
    """Thin Gymnasium VectorEnv wrapper around Rust-native vector environments."""

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        *,
        seed: int | list[int | None] | None = None,
        render_mode: str | None = None,
        auto_reset_mode: (
            str | gym.vector.AutoresetMode
        ) = gym.vector.AutoresetMode.NEXT_STEP,
    ) -> None:
        super().__init__()
        self._inner = NativeVectorEnv(
            env_id,
            num_envs,
            seed=seed,
            render_mode=render_mode,
            auto_reset_mode=_auto_reset_mode_to_rust(auto_reset_mode),
        )
        self.num_envs = self._inner.num_envs
        self.metadata = self._inner.metadata
        self.autoreset_mode = _auto_reset_mode_from_rust(self._inner.auto_reset_mode)
        self.metadata["autoreset_mode"] = self.autoreset_mode
        self.render_mode = self._inner.render_mode
        self.single_action_space = self._inner.single_action_space
        self.single_observation_space = self._inner.single_observation_space
        self.action_space = self._inner.action_space
        self.observation_space = self._inner.observation_space
        self.spec = None
        self.closed = False

    @property
    def unwrapped(self) -> "RustVectorEnv":
        return self

    def reset(
        self,
        *,
        seed: int | list[int | None] | None = None,
        options: dict | None = None,
    ):
        reset_mask = None
        if options is not None:
            options = dict(options)
            reset_mask = options.pop("reset_mask", None)
            if options:
                unsupported = ", ".join(sorted(options))
                raise NotImplementedError(
                    f"RustVectorEnv reset options are not supported yet: {unsupported}"
                )
        return self._inner.reset(seed=seed, reset_mask=reset_mask)

    def step(self, actions):
        return self._inner.step(actions)

    def render(self):
        return self._inner.render()

    def close(self, **kwargs) -> None:
        if self.closed:
            return
        self._inner.close()
        self.closed = True

    def __repr__(self) -> str:
        return f"RustVectorEnv(id={self._inner.env_id!r}, num_envs={self.num_envs})"


def make(
    env_id: str,
    *,
    seed: int | None = None,
    render_mode: str | None = None,
) -> RustEnv:
    return RustEnv(env_id, seed=seed, render_mode=render_mode)


def make_vec(
    env_id: str,
    *,
    num_envs: int,
    seed: int | list[int | None] | None = None,
    render_mode: str | None = None,
    auto_reset_mode: (
        str | gym.vector.AutoresetMode
    ) = gym.vector.AutoresetMode.NEXT_STEP,
) -> RustVectorEnv:
    return RustVectorEnv(
        env_id,
        num_envs,
        seed=seed,
        render_mode=render_mode,
        auto_reset_mode=auto_reset_mode,
    )


def available_env_ids() -> list[str]:
    return list(_sys.available_env_ids())


def has_envs() -> bool:
    return bool(_sys.has_envs())


def _auto_reset_mode_to_rust(mode: str | gym.vector.AutoresetMode) -> str:
    if isinstance(mode, gym.vector.AutoresetMode):
        return mode.value
    return str(mode)


def _auto_reset_mode_from_rust(mode: str) -> gym.vector.AutoresetMode:
    modes = {
        "next_step": gym.vector.AutoresetMode.NEXT_STEP,
        "same_step": gym.vector.AutoresetMode.SAME_STEP,
        "disabled": gym.vector.AutoresetMode.DISABLED,
    }
    return modes[mode]


__all__ = [
    "HAS_ENVS",
    "NativeEnv",
    "NativeVectorEnv",
    "RustEnv",
    "RustVectorEnv",
    "available_env_ids",
    "has_envs",
    "make",
    "make_vec",
]

__gymnasium_rs_sys__ = _sys
