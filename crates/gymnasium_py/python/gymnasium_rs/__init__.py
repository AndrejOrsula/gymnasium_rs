"""Gymnasium-compatible Python wrappers for Rust `gymnasium_rs` environments."""

from __future__ import annotations

from copy import copy
from functools import partial
from threading import RLock

import gymnasium as gym

from . import gymnasium_rs as _sys

NativeEnv = _sys.NativeEnv
NativeVectorEnv = _sys.NativeVectorEnv
HAS_ENVS = _sys.HAS_ENVS
PYTHON_CONVERSION_MAX_ELEMENTS = _sys.PYTHON_CONVERSION_MAX_ELEMENTS
PYTHON_CONVERSION_MAX_STRING_BYTES = _sys.PYTHON_CONVERSION_MAX_STRING_BYTES


def _validate_reset_options(
    options: dict, *, allow_reset_mask: bool
) -> tuple[object | None, object | None, object | None, str | None]:
    """Validate reset-option keys without copies or dictionary/string hooks.

    Returns the ``reset_mask``, ``params``, ``initial_state`` and ``tag`` values,
    each ``None`` when the option was not supplied. ``params`` is the reserved
    key of the parameter contract: for a scalar env it is a mapping of
    parameter name to value, and for a vector env it is either one such mapping
    applied to every lane or one entry per lane.
    """

    if not isinstance(options, dict):
        raise TypeError("reset options must be a dict")
    option_count = dict.__len__(options)
    if option_count > PYTHON_CONVERSION_MAX_ELEMENTS:
        raise ValueError(
            "Python reset options element budget exceeded: "
            f"observed {option_count}, limit {PYTHON_CONVERSION_MAX_ELEMENTS}"
        )

    string_bytes = 0
    unsupported = None
    reset_mask = None
    params = None
    initial_state = None
    tag = None
    for key, value in dict.items(options):
        if not isinstance(key, str):
            raise TypeError("reset option keys must be strings")
        # Use base-string descriptors so hostile ``str`` subclasses cannot run
        # Python hooks before conversion budgets are enforced. Reject by
        # character count before encoding, bounding UTF-8 accounting to four
        # times the byte limit for one already-resident Python string.
        key_length = str.__len__(key)
        if key_length > PYTHON_CONVERSION_MAX_STRING_BYTES:
            raise ValueError(
                "Python reset options string byte budget exceeded: "
                f"observed at least {key_length}, limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )
        string_bytes += len(str.encode(key, "utf-8"))
        if string_bytes > PYTHON_CONVERSION_MAX_STRING_BYTES:
            raise ValueError(
                "Python reset options string byte budget exceeded: "
                f"observed {string_bytes}, limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )
        is_reset_mask = str.__eq__(key, "reset_mask") is True
        is_params = str.__eq__(key, "params") is True
        is_initial_state = str.__eq__(key, "initial_state") is True
        is_tag = str.__eq__(key, "tag") is True
        if is_reset_mask and allow_reset_mask:
            reset_mask = value
        elif is_params:
            params = value
        elif is_initial_state:
            initial_state = value
        elif is_tag:
            if not isinstance(value, str):
                raise TypeError("reset option `tag` must be a string")
            tag_length = str.__len__(value)
            if tag_length > PYTHON_CONVERSION_MAX_STRING_BYTES:
                raise ValueError(
                    "Python reset tag string byte budget exceeded: "
                    f"observed at least {tag_length}, "
                    f"limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
                )
            tag_bytes = len(str.encode(value, "utf-8"))
            if tag_bytes > PYTHON_CONVERSION_MAX_STRING_BYTES:
                raise ValueError(
                    "Python reset tag string byte budget exceeded: "
                    f"observed {tag_bytes}, limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
                )
            if string_bytes + tag_bytes > PYTHON_CONVERSION_MAX_STRING_BYTES:
                raise ValueError(
                    "Python reset options string byte budget exceeded: "
                    f"observed at least {string_bytes + tag_bytes}, "
                    f"limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
                )
            string_bytes += tag_bytes
            tag = str.__str__(value)
        elif unsupported is None:
            unsupported = str.__str__(key)

    if unsupported is not None:
        raise NotImplementedError(
            f"Rust{'Vector' if allow_reset_mask else ''}Env reset options are not supported yet: "
            f"{unsupported}"
        )
    return reset_mask, params, initial_state, tag


# Gymnasium's registry is process-global.  This lock serializes calls made by
# this package; callers that mutate ``gym.envs.registry`` directly remain
# outside the lock and can still race with registration.  Keep both objects
# across ``importlib.reload`` so existing registrations remain owned by this
# module instance.
if "_REGISTRATION_LOCK" not in globals():
    _REGISTRATION_LOCK = RLock()
if "_REGISTRATION_LEDGER" not in globals():
    # public ID -> (private token, exact EnvSpec, exact entry point,
    #               native ID, public ID)
    _REGISTRATION_LEDGER: dict[str, tuple[object, object, object, str, str]] = {}
_REGISTRY_MISSING = object()


class _NativeEnvSpec(gym.envs.registration.EnvSpec):
    """Report native identity while adapting Gymnasium's single-slash input syntax."""

    def make(self, **kwargs):
        registered = copy(self)
        registered.id = _native_id_to_public_id(self.id)
        # Saved parameters are defaults for recreation. Explicit keywords win,
        # while RustEnv still rejects duplicates supplied twice by the caller.
        registered.kwargs = dict(self.kwargs)
        registered.kwargs["params"] = {
            name: value
            for name, value in (self.kwargs.get("params") or {}).items()
            if name not in kwargs
        }
        return gym.make(registered, **kwargs)


def _identity_spec(inner):
    spec = _NativeEnvSpec(
        id=_native_id_to_public_id(inner.env_id),
        entry_point=partial(RustEnv, inner.env_id, _time_limit=False),
        max_episode_steps=_sys._max_episode_steps(inner.env_id, inner.options),
        kwargs={
            "params": inner.params,
            "render_mode": inner.render_mode,
            **inner.options,
        },
    )
    spec.id = inner.env_id
    spec.options = dict(inner.options)
    return spec


class RustEnv(gym.Env):
    """Thin Gymnasium Env wrapper around a Rust-native environment.

    A keyword argument named by one of the row's declared options (``action``,
    ``task``, ``map``) selects that option's value; every other keyword
    argument is a parameter. ``env_id`` of the result names the public row; metadata records its complete resolved options.
    """

    def __init__(
        self,
        env_id: str,
        *,
        seed: int | None = None,
        render_mode: str | None = None,
        params: dict | None = None,
        _time_limit: bool = True,
        **param_kwargs,
    ) -> None:
        _require_envs()
        options, param_kwargs = _split_options(env_id, param_kwargs)
        params = _merge_params(params, param_kwargs)
        self._inner = NativeEnv(
            env_id,
            seed=seed,
            render_mode=render_mode,
            params=params,
            options=options,
            time_limit=_time_limit,
        )
        self.metadata = self._inner.metadata
        self.render_mode = self._inner.render_mode
        self.action_space = self._inner.action_space
        self.observation_space = self._inner.observation_space
        self.spec = _identity_spec(self._inner)

    @property
    def spec(self):
        return self._spec

    @spec.setter
    def spec(self, value):
        if value is not None:
            value = copy(value)
            value.__class__ = _NativeEnvSpec
            value.id = self._inner.env_id
            value.options = dict(self._inner.options)
            value.entry_point = partial(RustEnv, self._inner.env_id, _time_limit=False)
            value.kwargs = {**value.kwargs, **value.options}
        self._spec = value

    @property
    def unwrapped(self) -> "RustEnv":
        return self

    @property
    def params(self) -> dict:
        """Current parameter values, keyed by canonical schema name."""

        return self._inner.params

    @property
    def options(self) -> dict[str, str]:
        """Complete resolved catalog option values."""
        return self._inner.options

    def params_schema(self) -> list[dict]:
        """The published parameter schema, in schema order."""

        return self._inner.params_schema()

    def set_params(self, params: dict | None = None, **param_kwargs) -> None:
        """Write ``Dynamic`` parameters between steps."""

        self._inner.set_params(_merge_params(params, param_kwargs))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        params = None
        initial_state = None
        tag = None
        if options is not None:
            _, params, initial_state, tag = _validate_reset_options(
                options, allow_reset_mask=False
            )
        result = self._inner.reset(
            seed=seed, params=params, initial_state=initial_state, tag=tag
        )
        # The native environment owns its own RNG; seed the Python-side
        # ``np_random`` from the same seed, as ``gymnasium.Env.reset`` does, once
        # the native reset has succeeded.
        super().reset(seed=seed)
        return result

    def step(self, action):
        return self._inner.step(action)

    def render(self):
        frame = self._inner.render()
        # Gymnasium's human mode displays the frame and returns None. Native
        # frames are text, so the display is this process's stdout.
        if self.render_mode == "human":
            print(frame)
            return None
        return frame

    def close(self) -> None:
        self._inner.close()

    def __repr__(self) -> str:
        return f"RustEnv(id={self._inner.env_id!r}, options={self.options!r})"


class RustVectorEnv(gym.vector.VectorEnv):
    """Thin Gymnasium VectorEnv wrapper around Rust-native vector environments.

    Row options are keyword arguments, as for :class:`RustEnv`; every lane
    runs the selected combination.
    """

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
        params: dict | None = None,
        vectorization_mode: str | gym.VectorizeMode = "sync",
        **param_kwargs,
    ) -> None:
        _require_envs()
        options, param_kwargs = _split_options(env_id, param_kwargs)
        params = _merge_params(params, param_kwargs)
        super().__init__()
        self._inner = NativeVectorEnv(
            env_id,
            num_envs,
            seed=seed,
            render_mode=render_mode,
            auto_reset_mode=_auto_reset_mode_to_rust(auto_reset_mode),
            params=params,
            options=options,
            vectorization_mode=_vectorization_mode_to_rust(vectorization_mode),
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
        self.spec = _identity_spec(self._inner)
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
        params = None
        initial_state = None
        tag = None
        if options is not None:
            reset_mask, params, initial_state, tag = _validate_reset_options(
                options, allow_reset_mask=True
            )
        if initial_state is not None or tag is not None:
            raise NotImplementedError(
                "RustVectorEnv reset options initial_state and tag are not supported yet"
            )
        return self._inner.reset(seed=seed, reset_mask=reset_mask, params=params)

    @property
    def params(self) -> list[dict]:
        """Per-lane parameter values, in lane order."""

        return self._inner.params

    @property
    def options(self) -> dict[str, str]:
        """Complete resolved catalog option values."""
        return self._inner.options

    def params_schema(self) -> list[dict]:
        """The published parameter schema, in schema order."""

        return self._inner.params_schema()

    def set_params(
        self, params: dict | None = None, *, index: int | None = None, **param_kwargs
    ) -> None:
        """Write ``Dynamic`` parameters to one lane, or to every lane."""

        self._inner.set_params(_merge_params(params, param_kwargs), index=index)

    def step(self, actions):
        return self._inner.step(actions)

    def step_async(self, actions) -> None:
        self._inner.step_async(actions)

    def step_wait(self, timeout: float | None = None):
        return self._inner.step_wait(timeout)

    def reset_async(self, seed=None, options=None) -> None:
        reset_mask = params = None
        if options is not None:
            reset_mask, params, initial_state, tag = _validate_reset_options(
                options, allow_reset_mask=True
            )
            if initial_state is not None or tag is not None:
                raise NotImplementedError(
                    "RustVectorEnv reset options initial_state and tag are not supported yet"
                )
        self._inner.reset_async(seed=seed, reset_mask=reset_mask, params=params)

    def reset_wait(self, timeout: float | None = None):
        return self._inner.reset_wait(timeout)

    def render(self):
        frames = self._inner.render()
        # As RustEnv.render: human mode displays each worker's text frame and
        # reports None per worker, like SyncVectorEnv over human-mode envs.
        if self.render_mode == "human":
            for frame in frames:
                print(frame)
            return tuple(None for _ in frames)
        return frames

    def close(self, **kwargs) -> None:
        if self.closed:
            return
        self._inner.close()
        self.closed = True

    def __repr__(self) -> str:
        return f"RustVectorEnv(id={self._inner.env_id!r}, options={self.options!r}, num_envs={self.num_envs})"


def _split_options(env_id: str, kwargs: dict) -> tuple[dict | None, dict]:
    """Separate the row's declared option keyword arguments from parameter ones.

    Option names (``action``, ``task``, ``map``) are disjoint from every
    parameter name, so a keyword argument is an option exactly when the row
    declares an option of that name. The catalog validates the values and the
    combination at construction.
    """

    if not kwargs:
        return None, kwargs
    names = _sys._option_names(env_id)
    if not names:
        return None, kwargs
    options = {}
    remaining = {}
    for key, value in dict.items(kwargs):
        # Exact ``str`` only: a subclass's ``__eq__``/``__hash__`` never runs here.
        if type(key) is str and key in names:
            options[key] = value
        else:
            remaining[key] = value
    return (options or None), remaining


def _merge_params(params: dict | None, param_kwargs: dict) -> dict:
    """Combine an explicit ``params`` mapping with parameter keyword arguments.

    Both spellings exist because both are natural: ``make(env_id, gravity=5.0)``
    reads like Gymnasium's own constructor kwargs, while ``params={...}`` is what
    a program with a computed level passes. A name given twice is an error rather
    than a silent precedence rule, because the two spellings would otherwise
    disagree about which value the environment received.
    """

    explicit_count = 0 if params is None else _parameter_mapping_count(params)
    keyword_count = _parameter_mapping_count(param_kwargs)
    # Match the Rust conversion budget: one mapping entry charges its key and
    # scalar value, before item traversal or any result allocation.
    total_count = 2 * (explicit_count + keyword_count)
    if total_count > PYTHON_CONVERSION_MAX_ELEMENTS:
        raise ValueError(
            "Python parameter map element budget exceeded: "
            f"observed {total_count}, limit {PYTHON_CONVERSION_MAX_ELEMENTS}"
        )

    explicit_items, string_bytes = (
        ([], 0) if params is None else _validated_parameter_items(params, 0)
    )
    keyword_items, _ = _validated_parameter_items(param_kwargs, string_bytes)

    explicit_names = {name for name, _ in explicit_items}
    keyword_names = {name for name, _ in keyword_items}
    duplicates = sorted(explicit_names & keyword_names)
    if duplicates:
        raise ValueError(
            "parameter(s) given both in params and as keyword arguments: "
            + ", ".join(duplicates)
        )
    merged = dict(explicit_items)
    merged.update(keyword_items)
    return merged


def _parameter_mapping_count(mapping: dict) -> int:
    if not isinstance(mapping, dict):
        raise TypeError("params must be a dict of parameter name to value")
    count = dict.__len__(mapping)
    return count


def _validated_parameter_items(
    mapping: dict, string_bytes: int
) -> tuple[list[tuple[str, object]], int]:
    """Inspect one dict-family parameter mapping without invoking its hooks."""

    items: list[tuple[str, object]] = []
    for key, value in dict.items(mapping):
        if not isinstance(key, str):
            raise TypeError("parameter names must be strings")
        # Base descriptors avoid ``str`` subclass hooks and return an exact
        # built-in string before duplicate checks, sorting, and dict writes.
        character_count = str.__len__(key)
        if character_count > PYTHON_CONVERSION_MAX_STRING_BYTES:
            raise ValueError(
                "Python parameter map string byte budget exceeded: "
                f"observed at least {character_count}, "
                f"limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )
        if string_bytes + character_count > PYTHON_CONVERSION_MAX_STRING_BYTES:
            raise ValueError(
                "Python parameter map string byte budget exceeded: "
                f"observed at least {string_bytes + character_count}, "
                f"limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )
        string_bytes += len(str.encode(key, "utf-8"))
        if string_bytes > PYTHON_CONVERSION_MAX_STRING_BYTES:
            raise ValueError(
                "Python parameter map string byte budget exceeded: "
                f"observed {string_bytes}, limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )
        name = key if type(key) is str else str.__str__(key)
        if not isinstance(value, (bool, int, float)):
            raise TypeError(f"parameter '{name}' must be a bool, int, or float")
        items.append((name, value))
    return items, string_bytes


def _require_envs() -> None:
    if not HAS_ENVS:
        raise RuntimeError(
            "Rust-native environments are unavailable because gymnasium_rs was built "
            "without the 'envs' feature"
        )


def make(
    env_id: str,
    *,
    seed: int | None = None,
    render_mode: str | None = None,
    params: dict | None = None,
    order_enforce: bool = False,
    disable_env_checker: bool = True,
    **param_kwargs,
) -> gym.Env:
    """Create a native environment with optional Gymnasium API wrappers.

    The direct-construction defaults preserve the unwrapped ``RustEnv``. Set
    ``order_enforce=True`` to reject stepping or rendering before reset, and
    ``disable_env_checker=False`` to check the first reset, step and render.
    Keyword arguments named by the row's options select a combination, e.g.
    ``make("rs/classic_control/cart_pole", action="discrete")``; the rest are
    parameters.
    """
    env = RustEnv(
        env_id,
        seed=seed,
        render_mode=render_mode,
        params=params,
        **param_kwargs,
    )
    if not disable_env_checker:
        env = gym.wrappers.PassiveEnvChecker(env)
    if order_enforce:
        env = gym.wrappers.OrderEnforcing(env)
    return env


def make_vec(
    env_id: str,
    *,
    num_envs: int,
    seed: int | list[int | None] | None = None,
    render_mode: str | None = None,
    auto_reset_mode: (
        str | gym.vector.AutoresetMode
    ) = gym.vector.AutoresetMode.NEXT_STEP,
    params: dict | None = None,
    vectorization_mode: str | gym.VectorizeMode = "sync",
    **param_kwargs,
) -> RustVectorEnv:
    return RustVectorEnv(
        env_id,
        num_envs,
        seed=seed,
        render_mode=render_mode,
        auto_reset_mode=auto_reset_mode,
        params=params,
        vectorization_mode=vectorization_mode,
        **param_kwargs,
    )


def available_env_ids() -> list[str]:
    return list(_sys.available_env_ids())


def has_envs() -> bool:
    return bool(_sys.has_envs())


def _auto_reset_mode_to_rust(mode: str | gym.vector.AutoresetMode) -> str:
    if isinstance(mode, gym.vector.AutoresetMode):
        return mode.value
    return str(mode)


def _vectorization_mode_to_rust(mode: str | gym.VectorizeMode) -> str:
    if isinstance(mode, gym.VectorizeMode):
        return mode.value
    return str(mode)


def _auto_reset_mode_from_rust(mode: str) -> gym.vector.AutoresetMode:
    modes = {
        "next_step": gym.vector.AutoresetMode.NEXT_STEP,
        "same_step": gym.vector.AutoresetMode.SAME_STEP,
        "disabled": gym.vector.AutoresetMode.DISABLED,
    }
    return modes[mode]


def _native_id_to_public_id(native_id: str) -> str:
    """Translate a native "rs/..." env id into one gymnasium's ENV_ID_RE accepts.

    Native ids (e.g. "rs/classic_control/cart_pole") use more than one path segment after
    the namespace, which ENV_ID_RE rejects (at most one "/"). Fold every segment into
    CamelCase and pin a "-v0" suffix instead, e.g. "rs/ClassicControlCartPole-v0".
    """
    body = native_id.removeprefix("rs/")
    words = [word for word in body.replace("_", "/").split("/") if word]
    return f"rs/{''.join(word.capitalize() for word in words)}-v0"


def _entry_point_for(native_id: str):
    # The registered spec carries the native limit, so ``gym.make`` applies the
    # only ``TimeLimit`` and its ``max_episode_steps`` override (including -1)
    # behaves as it does for Gymnasium's own environments.
    #
    # The registration is the row's default combination. ``gym.make`` applies
    # that spec's limit and threshold whatever options it forwards, so a
    # combination whose own limit or threshold differs is refused here rather
    # than silently run under the default's; ``gymnasium_rs.make`` builds it
    # with its own.
    def _entry_point(**kwargs):
        options, _ = _split_options(native_id, kwargs)
        if options is not None:
            _refuse_unregistered_limits(native_id, options)
        return RustEnv(native_id, _time_limit=False, **kwargs)

    return _entry_point


def _refuse_unregistered_limits(native_id: str, options: dict) -> None:
    selected = (
        _sys._max_episode_steps(native_id, options),
        _sys._reward_threshold(native_id, options),
    )
    registered = (
        _sys._max_episode_steps(native_id),
        _sys._reward_threshold(native_id),
    )
    if selected != registered:
        chosen = ", ".join(
            f"{name}={value!r}" for name, value in sorted(options.items())
        )
        raise ValueError(
            f"options {chosen} of {native_id!r} select a combination with "
            f"max_episode_steps={selected[0]!r} and reward_threshold={selected[1]!r}, "
            f"but the Gymnasium registration {_native_id_to_public_id(native_id)!r} "
            f"applies the default combination's max_episode_steps={registered[0]!r} "
            f"and reward_threshold={registered[1]!r}; use "
            f"gymnasium_rs.make({native_id!r}, {chosen}) instead"
        )


def _registered_max_episode_steps(native_id: str) -> int | None:
    return _sys._max_episode_steps(native_id)


def _registered_reward_threshold(native_id: str) -> float | None:
    return _sys._reward_threshold(native_id)


def _is_owned_spec(spec: object, native_id: str, public_id: str) -> bool:
    with _REGISTRATION_LOCK:
        record = _REGISTRATION_LEDGER.get(public_id)
        if record is None:
            return False

        (
            _,
            recorded_spec,
            recorded_entry_point,
            recorded_native_id,
            recorded_public_id,
        ) = record
        return (
            recorded_spec is spec
            and recorded_entry_point is getattr(spec, "entry_point", None)
            and recorded_native_id == native_id
            and recorded_public_id == public_id
            and getattr(spec, "id", None) == public_id
        )


def _registration_collision(
    native_id: str, public_id: str
) -> gym.error.RegistrationError:
    return gym.error.RegistrationError(
        f"Gymnasium environment ID {public_id!r} is already registered, "
        "but its entry is not owned by gymnasium_rs for native ID "
        f"{native_id!r}"
    )


def _rollback_registrations(
    inserted: list[tuple[str, object]],
    ledger_updates: list[tuple[str, object, object]],
) -> None:
    for public_id, spec in reversed(inserted):
        if gym.envs.registry.get(public_id, _REGISTRY_MISSING) is spec:
            gym.envs.registry.pop(public_id, None)

    for public_id, previous_record, record in reversed(ledger_updates):
        if _REGISTRATION_LEDGER.get(public_id, _REGISTRY_MISSING) is not record:
            continue
        if previous_record is _REGISTRY_MISSING:
            _REGISTRATION_LEDGER.pop(public_id, None)
        else:
            _REGISTRATION_LEDGER[public_id] = previous_record  # type: ignore[assignment]


def _register_public_env_ids() -> None:
    with _REGISTRATION_LOCK:
        pairs: list[tuple[str, str]] = []
        max_steps: dict[str, int | None] = {}
        reward_thresholds: dict[str, float | None] = {}
        native_for_public: dict[str, str] = {}
        for native_id in available_env_ids():
            public_id = _native_id_to_public_id(native_id)
            if public_id in native_for_public:
                prior_native_id = native_for_public[public_id]
                raise gym.error.RegistrationError(
                    f"multiple native IDs ({prior_native_id!r} and {native_id!r}) "
                    f"map to public Gymnasium ID {public_id!r}"
                )
            native_for_public[public_id] = native_id
            pairs.append((native_id, public_id))
            max_steps[public_id] = _registered_max_episode_steps(native_id)
            reward_thresholds[public_id] = _registered_reward_threshold(native_id)

        # Complete collision preflight before changing the process-global
        # registry.  Owned entries are accepted only when the private ledger
        # records these exact spec and entry-point objects for this mapping.
        for native_id, public_id in pairs:
            spec = gym.envs.registry.get(public_id, _REGISTRY_MISSING)
            if spec is not _REGISTRY_MISSING and not _is_owned_spec(
                spec, native_id, public_id
            ):
                raise _registration_collision(native_id, public_id)

        inserted: list[tuple[str, object]] = []
        ledger_updates: list[tuple[str, object, object]] = []
        try:
            for native_id, public_id in pairs:
                current = gym.envs.registry.get(public_id, _REGISTRY_MISSING)
                if current is not _REGISTRY_MISSING:
                    if _is_owned_spec(current, native_id, public_id):
                        continue
                    raise _registration_collision(native_id, public_id)

                entry_point = _entry_point_for(native_id)
                try:
                    gym.register(
                        id=public_id,
                        entry_point=entry_point,
                        max_episode_steps=max_steps[public_id],
                        reward_threshold=reward_thresholds[public_id],
                        order_enforce=True,
                        disable_env_checker=False,
                    )
                except BaseException:
                    # A custom/monkeypatched register may insert a spec and
                    # then raise.  Capture it only when its entry point is the
                    # exact callable created by this invocation.
                    registered = gym.envs.registry.get(public_id, _REGISTRY_MISSING)
                    if (
                        registered is not _REGISTRY_MISSING
                        and getattr(registered, "entry_point", None) is entry_point
                    ):
                        inserted.append((public_id, registered))
                    raise

                registered = gym.envs.registry.get(public_id, _REGISTRY_MISSING)
                if (
                    registered is not _REGISTRY_MISSING
                    and getattr(registered, "entry_point", None) is entry_point
                ):
                    inserted.append((public_id, registered))
                if (
                    registered is _REGISTRY_MISSING
                    or getattr(registered, "id", None) != public_id
                    or getattr(registered, "entry_point", None) is not entry_point
                ):
                    raise gym.error.RegistrationError(
                        f"Gymnasium failed to install its registration for "
                        f"public ID {public_id!r}"
                    )

                previous_record = _REGISTRATION_LEDGER.get(public_id, _REGISTRY_MISSING)
                record = (
                    object(),
                    registered,
                    entry_point,
                    native_id,
                    public_id,
                )
                ledger_updates.append((public_id, previous_record, record))
                _REGISTRATION_LEDGER[public_id] = record
        except BaseException:
            _rollback_registrations(inserted, ledger_updates)
            raise


_register_public_env_ids()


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
