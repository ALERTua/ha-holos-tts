"""Settings that the server reads from environment variables."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .constants import MAX_SPEED, MIN_SPEED

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

TRUE_VALUES = ("1", "true", "yes", "on", "y", "t")
FALSE_VALUES = ("0", "false", "no", "off", "n", "f", "")
DEVICES = ("cpu", "cuda")
# m2m100 is the CTranslate2 M2M100 verbalizer, gemma is the ONNX build of gemma-3-270m-uk-verbalizer,
# lilnormalizer is the ONNX build of lilnormalizer-uk
VERBALIZER_MODELS = ("m2m100", "gemma", "lilnormalizer")
# the names that both Python logging and uvicorn accept; the aliases are the other names of logging
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LOG_LEVEL_ALIASES = {"WARN": "WARNING", "FATAL": "CRITICAL"}
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
# the range of TARGET_LOUDNESS in LUFS; above -14 the limiter cannot reach the target, 0 turns the step off
LOUDNESS_LOW = -30.0
LOUDNESS_HIGH = -14.0
# None on Windows and macOS, which have no os.sched_getaffinity
SCHED_GETAFFINITY: Callable[[int], set[int]] | None = getattr(os, "sched_getaffinity", None)


class SettingsError(ValueError):
    """An environment variable holds a value that the server cannot use."""


def _bool(env: Mapping[str, str], name: str, *, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default

    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True

    if value in FALSE_VALUES:
        return False

    msg = f"{name}={raw!r} is not a boolean. Use 1 or 0."
    raise SettingsError(msg)


def _int(env: Mapping[str, str], name: str, *, default: int, minimum: int = 0) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default

    value = raw.strip()
    if not (value.isascii() and value.lstrip("-").isdigit()):
        msg = f"{name}={raw!r} is not a whole number."
        raise SettingsError(msg)

    number = int(value)
    if number < minimum:
        msg = f"{name}={raw!r} is less than {minimum}."
        raise SettingsError(msg)

    return number


def _float(env: Mapping[str, str], name: str, *, default: float, low: float, high: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default

    try:
        number = float(raw.strip())
    except ValueError as e:
        msg = f"{name}={raw!r} is not a number."
        raise SettingsError(msg) from e

    if not low <= number <= high:
        msg = f"{name}={raw!r} is outside the range {low}..{high}."
        raise SettingsError(msg)

    return number


def _target_loudness(env: Mapping[str, str], name: str, *, default: float) -> float:
    """Read a loudness target in LUFS from LOUDNESS_LOW to LOUDNESS_HIGH, or 0 that turns the step off."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default

    try:
        value = float(raw.strip())
    except ValueError as e:
        msg = f"{name}={raw!r} is not a number."
        raise SettingsError(msg) from e

    # a NaN fails both comparisons, so it gets the same error as a value out of range
    if value != 0 and not LOUDNESS_LOW <= value <= LOUDNESS_HIGH:
        msg = f"{name}={raw!r} is outside the range {LOUDNESS_LOW}..{LOUDNESS_HIGH}. Use 0 to turn it off."
        raise SettingsError(msg)

    return value


def _cpu_limit_threads() -> int:
    """Whole CPUs of the container limit (cgroup v2), or 0 when there is no limit or the file is unusable."""
    try:
        quota, period = CGROUP_CPU_MAX.read_text(encoding="ascii").split()
    except (OSError, ValueError):
        return 0

    if not (quota.isdigit() and period.isdigit() and int(period) > 0):
        return 0

    return math.ceil(int(quota) / int(period))


def _affinity_threads() -> int:
    """Size of the affinity set (`--cpuset-cpus`), or 0 when it holds all host CPUs or is unknown."""
    if SCHED_GETAFFINITY is None:
        return 0

    try:
        cpus = len(SCHED_GETAFFINITY(0))
    except OSError:
        return 0

    # glibc counts the host CPUs (musl counts the set), so a set of all of them is no pinning
    host = os.cpu_count()
    if host is not None and cpus >= host:
        return 0

    return cpus


def _auto_threads() -> int:
    """Threads for THREADS=0: the smaller of the container CPU limit and the affinity set, 0 when neither limits."""
    return min((n for n in (_cpu_limit_threads(), _affinity_threads()) if n), default=0)


def _choice(env: Mapping[str, str], name: str, *, default: str, choices: tuple[str, ...]) -> str:
    value = env.get(name, default).strip().lower() or default
    if value not in choices:
        msg = f"{name}={value!r} is not one of {', '.join(choices)}."
        raise SettingsError(msg)

    return value


def _log_level(env: Mapping[str, str], name: str, *, default: str) -> str:
    raw = env.get(name, "")
    value = raw.strip().upper() or default
    value = LOG_LEVEL_ALIASES.get(value, value)
    if value not in LOG_LEVELS:
        msg = f"{name}={raw!r} is not one of {', '.join(LOG_LEVELS)}."
        raise SettingsError(msg)

    return value


@dataclass(frozen=True)
class Settings:
    """
    Server settings. Each field has the environment variable of the same name in upper case.

    The one exception: VOICES_DIR sets the field voices_dir_override.
    """

    http_host: str = "0.0.0.0"  # noqa: S104 - the server runs in a container and must be reachable
    http_port: int = 8000
    wyoming_host: str = "0.0.0.0"  # noqa: S104
    wyoming_port: int = 10200
    data_dir: Path = field(default_factory=lambda: Path("/data"))
    voices_dir_override: Path | None = None
    device: str = "cpu"
    verbalizer_device: str = "cpu"
    verbalizer_model: str = "lilnormalizer"
    default_voice: str = "Speaker_67"
    default_speed: float = 1.0
    target_loudness: float = -16.0
    voices_patriotyk: bool = True
    voices_morkon: bool = True
    verbalize: bool = True
    preload: bool = True
    web_ui: bool = False
    unload_after_seconds: int = 0
    verbalizer_unload_after_seconds: int = 0
    threads: int = 0
    log_level: str = "INFO"

    @property
    def voices_dir(self) -> Path:
        """Folder with extra voice files that the user adds."""
        return self.voices_dir_override or self.data_dir / "voices"

    @property
    def cache_dir(self) -> Path:
        """Folder for files that the server derives from the downloaded models and can make again."""
        return self.data_dir / "cache"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read the settings from the environment, with the defaults of this class."""
        env = os.environ if env is None else env
        defaults = cls()
        device = _choice(env, "DEVICE", default=defaults.device, choices=DEVICES)
        threads = _int(env, "THREADS", default=defaults.threads)
        return cls(
            http_host=env.get("HTTP_HOST", defaults.http_host),
            http_port=_int(env, "HTTP_PORT", default=defaults.http_port),
            wyoming_host=env.get("WYOMING_HOST", defaults.wyoming_host),
            wyoming_port=_int(env, "WYOMING_PORT", default=defaults.wyoming_port),
            data_dir=Path(env.get("DATA_DIR", str(defaults.data_dir))),
            # an empty value must not become the path "."
            voices_dir_override=Path(env["VOICES_DIR"]) if env.get("VOICES_DIR") else defaults.voices_dir_override,
            device=device,
            verbalizer_device=_choice(env, "VERBALIZER_DEVICE", default=device, choices=DEVICES),
            verbalizer_model=_choice(
                env, "VERBALIZER_MODEL", default=defaults.verbalizer_model, choices=VERBALIZER_MODELS
            ),
            default_voice=env.get("DEFAULT_VOICE", defaults.default_voice).strip() or defaults.default_voice,
            default_speed=_float(env, "DEFAULT_SPEED", default=defaults.default_speed, low=MIN_SPEED, high=MAX_SPEED),
            target_loudness=_target_loudness(env, "TARGET_LOUDNESS", default=defaults.target_loudness),
            voices_patriotyk=_bool(env, "VOICES_PATRIOTYK", default=defaults.voices_patriotyk),
            voices_morkon=_bool(env, "VOICES_MORKON", default=defaults.voices_morkon),
            # AUTO_USE_VERBALIZER is the name that the older styletts2 API used for the same switch
            verbalize=_bool(
                env,
                "VERBALIZE",
                default=_bool(env, "AUTO_USE_VERBALIZER", default=defaults.verbalize),
            ),
            preload=_bool(env, "PRELOAD", default=defaults.preload),
            web_ui=_bool(env, "WEB_UI", default=defaults.web_ui),
            unload_after_seconds=_int(env, "UNLOAD_AFTER_SECONDS", default=defaults.unload_after_seconds),
            verbalizer_unload_after_seconds=_int(
                env,
                "VERBALIZER_UNLOAD_AFTER_SECONDS",
                default=defaults.verbalizer_unload_after_seconds,
            ),
            # the libraries start a thread per host core, so a container limit or CPU pinning must set the number
            threads=threads or _auto_threads(),
            log_level=_log_level(env, "LOG_LEVEL", default=defaults.log_level),
        )
