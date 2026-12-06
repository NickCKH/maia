"""Load and validate config/seasonality.yaml against the universe."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from maia import settings
from maia.analytics.seasonality import COMPONENTS, SeasonParams
from maia.universe import _STEM_RE, AssetSpec, Universe

DEFAULT_STORE_YEARS = 11


class SeasonalityConfigError(ValueError):
    """Raised when config/seasonality.yaml is inconsistent."""


@dataclass(frozen=True)
class SeasonalityConfig:
    params: SeasonParams = field(default_factory=SeasonParams)
    store_years: int = DEFAULT_STORE_YEARS
    benchmark_assets: dict[str, AssetSpec] = field(default_factory=dict)
    benchmark_by_type: dict[str, str] = field(default_factory=dict)
    benchmark_overrides: dict[str, str] = field(default_factory=dict)

    def benchmark_for(self, stem: str, universe: Universe) -> str | None:
        """The stem's benchmark, or None if it has none or is its own benchmark."""
        b = self.benchmark_overrides.get(stem) or self.benchmark_by_type.get(universe.spec(stem).type)
        return None if b in (None, stem) else b


def season_universe(universe: Universe, cfg: SeasonalityConfig) -> Universe:
    """The universe plus the seasonality-only benchmark assets (pulled into the seasonality store)."""
    return Universe(types=universe.types, assets={**universe.assets, **cfg.benchmark_assets},
                    synthetics=universe.synthetics, baskets=universe.baskets)


def _params(raw: dict, errors: list[str]) -> SeasonParams:
    names = {f.name for f in fields(SeasonParams)}
    kw = {}
    for key, value in (raw or {}).items():
        if key not in names:
            errors.append(f"grading: unknown setting {key!r}")
            continue
        try:
            if key == "weights":
                if set(value) != set(COMPONENTS):
                    errors.append(f"grading.weights: need exactly {list(COMPONENTS)}")
                    continue
                value = tuple((str(k), float(v)) for k, v in value.items())
            elif key in ("recency_scores", "history_factor"):
                value = tuple((int(k), float(v)) for k, v in value.items())
            elif key == "shifts":
                value = tuple(int(v) for v in value)
            elif key == "beta_full_r2":
                value = None if value is None else float(value)
        except (AttributeError, TypeError, ValueError) as exc:
            errors.append(f"grading.{key}: {exc}")
            continue
        kw[key] = value
    try:
        return SeasonParams(**kw)
    except TypeError as exc:
        errors.append(f"grading: {exc}")
        return SeasonParams()


def load_config(universe: Universe, config_dir: Path | str | None = None) -> SeasonalityConfig:
    path = Path(config_dir or settings.CONFIG_DIR) / "seasonality.yaml"
    if not path.exists():
        return SeasonalityConfig()
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    errors: list[str] = []
    params = _params(raw.get("grading"), errors)

    extra: dict[str, AssetSpec] = {}
    for item in raw.get("benchmark_assets") or []:
        try:
            a = AssetSpec(**item)
        except TypeError as exc:
            errors.append(f"benchmark asset {item}: {exc}")
            continue
        if not _STEM_RE.match(a.stem):
            errors.append(f"benchmark asset {a.stem!r}: stem may only use letters, digits and underscore")
        if a.stem in universe.stems or a.stem in extra:
            errors.append(f"benchmark asset {a.stem!r}: duplicate stem (already in the universe?)")
        if a.type not in universe.types:
            errors.append(f"benchmark asset {a.stem!r}: unknown type {a.type!r}")
        extra[a.stem] = a

    bm = raw.get("benchmarks") or {}
    by_type = {str(k): str(v) for k, v in (bm.get("by_type") or {}).items()}
    overrides = {str(k): str(v) for k, v in (bm.get("overrides") or {}).items()}
    known = set(universe.stems) | set(extra)
    for t, b in by_type.items():
        if t not in universe.types:
            errors.append(f"benchmarks.by_type: unknown type {t!r}")
        if b not in known:
            errors.append(f"benchmarks.by_type.{t}: benchmark {b!r} is not in the universe or benchmark_assets")
    for s, b in overrides.items():
        if s not in universe.stems:
            errors.append(f"benchmarks.overrides: {s!r} is not in the universe")
        if b not in known:
            errors.append(f"benchmarks.overrides.{s}: benchmark {b!r} is not in the universe or benchmark_assets")

    if errors:
        raise SeasonalityConfigError("Invalid seasonality config:\n  " + "\n  ".join(errors))
    return SeasonalityConfig(params=params, store_years=int(raw.get("store_years", DEFAULT_STORE_YEARS)),
                             benchmark_assets=extra, benchmark_by_type=by_type, benchmark_overrides=overrides)
