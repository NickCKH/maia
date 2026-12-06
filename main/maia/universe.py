"""Load and validate the asset universe from config/*.yaml.

The YAML files are the single source of truth: asset types, pulled assets and synthetic assets.
Everything else (file stems, type filters, screener rows) derives from the Universe returned here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from maia import settings

_STEM_RE = re.compile(r"^[A-Za-z0-9_]+$")


class UniverseError(ValueError):
    """Raised when the config files are inconsistent."""


@dataclass(frozen=True)
class AssetType:
    key: str
    label: str
    change_mode: str  # "pct" or "diff"
    unit: str
    decimals: int = 2
    diff_scale: float = 1.0

    def move(self, start: float, end: float) -> float:
        """Size of a move from `start` to `end` in this type's convention."""
        if self.change_mode == "pct":
            return (end / start - 1.0) * 100.0 if start else float("nan")
        return (end - start) * self.diff_scale


@dataclass(frozen=True)
class AssetSpec:
    stem: str
    name: str
    ticker: str
    type: str
    source: str = "bloomberg"
    daily_ticker: str | None = None
    intraday_ticker: str | None = None
    daily_field: str = "PX_LAST"
    bar_type: str = "TRADE"

    @property
    def ticker_daily(self) -> str:
        return self.daily_ticker or self.ticker

    @property
    def ticker_intraday(self) -> str:
        return self.intraday_ticker or self.ticker


@dataclass(frozen=True)
class SyntheticSpec:
    stem: str
    name: str
    type: str
    legs: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Basket:
    """A peer group for the Analytics window: every asset of the listed types, plus extra members."""
    name: str
    types: tuple[str, ...] = ()
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class Universe:
    types: dict[str, AssetType]
    assets: dict[str, AssetSpec]
    synthetics: dict[str, SyntheticSpec] = field(default_factory=dict)
    baskets: tuple[Basket, ...] = ()

    def basket_members(self, basket: Basket) -> list[str]:
        """Stems in the basket, in universe order (type matches first, then extra members)."""
        by_type = [s for s in self.stems if self.spec(s).type in basket.types]
        return by_type + [s for s in basket.members if s not in by_type]

    @property
    def stems(self) -> list[str]:
        """All screenable stems: pulled assets first (config order), then synthetics."""
        return [*self.assets, *self.synthetics]

    def spec(self, stem: str) -> AssetSpec | SyntheticSpec:
        return self.assets.get(stem) or self.synthetics[stem]

    def name(self, stem: str) -> str:
        return self.spec(stem).name

    def type_of(self, stem: str) -> AssetType:
        return self.types[self.spec(stem).type]


def _read_yaml(path: Path, key: str):
    if not path.exists():
        return [] if key != "types" else {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get(key) or ([] if key != "types" else {})


def load_universe(config_dir: Path | str | None = None) -> Universe:
    config_dir = Path(config_dir or settings.CONFIG_DIR)
    errors: list[str] = []

    types: dict[str, AssetType] = {}
    for key, raw in _read_yaml(config_dir / "asset_types.yaml", "types").items():
        try:
            t = AssetType(key=key, **raw)
        except TypeError as exc:
            errors.append(f"asset type {key}: {exc}")
            continue
        if t.change_mode not in ("pct", "diff"):
            errors.append(f"asset type {key}: change_mode must be pct or diff, got {t.change_mode!r}")
        types[key] = t

    def check_common(kind: str, stem: str, typ: str, seen: set[str]) -> None:
        if not _STEM_RE.match(stem):
            errors.append(f"{kind} {stem!r}: stem may only use letters, digits and underscore")
        if stem in seen:
            errors.append(f"{kind} {stem!r}: duplicate stem")
        if typ not in types:
            errors.append(f"{kind} {stem!r}: unknown type {typ!r} (add it to asset_types.yaml)")
        seen.add(stem)

    seen: set[str] = set()
    assets: dict[str, AssetSpec] = {}
    for raw in _read_yaml(config_dir / "assets.yaml", "assets"):
        try:
            a = AssetSpec(**raw)
        except TypeError as exc:
            errors.append(f"asset {raw}: {exc}")
            continue
        check_common("asset", a.stem, a.type, seen)
        assets[a.stem] = a

    synthetics: dict[str, SyntheticSpec] = {}
    for raw in _read_yaml(config_dir / "synthetics.yaml", "synthetics"):
        try:
            legs = tuple((str(s), float(w)) for s, w in raw.pop("legs"))
            s = SyntheticSpec(legs=legs, **raw)
        except (TypeError, KeyError, ValueError) as exc:
            errors.append(f"synthetic {raw}: {exc}")
            continue
        check_common("synthetic", s.stem, s.type, seen)
        for leg, _ in s.legs:
            if leg not in assets:
                errors.append(f"synthetic {s.stem!r}: leg {leg!r} is not a pulled asset")
        synthetics[s.stem] = s

    baskets: list[Basket] = []
    for raw in _read_yaml(config_dir / "baskets.yaml", "baskets"):
        try:
            b = Basket(name=str(raw["name"]), types=tuple(raw.get("types") or ()),
                       members=tuple(raw.get("members") or ()))
        except (TypeError, KeyError) as exc:
            errors.append(f"basket {raw}: {exc}")
            continue
        for t in b.types:
            if t not in types:
                errors.append(f"basket {b.name!r}: unknown type {t!r}")
        for m in b.members:
            if m not in seen:
                errors.append(f"basket {b.name!r}: member {m!r} is not in the universe")
        baskets.append(b)

    if errors:
        raise UniverseError("Invalid universe config:\n  " + "\n  ".join(errors))
    return Universe(types=types, assets=assets, synthetics=synthetics, baskets=tuple(baskets))
