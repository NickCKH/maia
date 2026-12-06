"""Load and validate config/ratesrv.yaml."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from maia import settings
from maia.analytics.forwards import node_pairs, parse_fwd
from maia.analytics.nss import NSSSettings
from maia.universe import _STEM_RE, AssetSpec, Universe

DEFAULT_STORE_YEARS = 10
_TENOR_RE = re.compile(r"^(\d+)([MY])$")


class RatesRVConfigError(ValueError):
    """Raised when config/ratesrv.yaml is inconsistent."""


def parse_tenor(label: str) -> float:
    """'6M' -> 0.5, '10Y' -> 10.0. Raises ValueError for anything else."""
    m = _TENOR_RE.match(str(label).strip().upper())
    if not m:
        raise ValueError(f"tenor {label!r} must look like 6M or 10Y")
    n = int(m.group(1))
    if n <= 0:
        raise ValueError(f"tenor {label!r} must be positive")
    return n / 12.0 if m.group(2) == "M" else float(n)


@dataclass(frozen=True)
class Tenor:
    label: str
    years: float
    ticker: str


@dataclass(frozen=True)
class CurveSpec:
    key: str
    name: str
    type: str
    tenors: tuple[Tenor, ...]  # sorted by maturity

    @property
    def labels(self) -> list[str]:
        return [t.label for t in self.tenors]

    @property
    def years(self) -> list[float]:
        return [t.years for t in self.tenors]

    def stem(self, label: str) -> str:
        """Store file stem for one tenor, e.g. USD_SOFR_10Y."""
        return f"{self.key}_{label}"

    @property
    def stems(self) -> list[str]:
        return [self.stem(t.label) for t in self.tenors]


@dataclass(frozen=True)
class PanelParams:
    max_fill_days: int = 3
    min_print_share: float = 0.5
    jump_bp: float = 25.0
    spike_bp: float = 8.0


@dataclass(frozen=True)
class PCAParams:
    window: int = 261       # trading days in each rolling PCA fit (inclusive of the fit day)
    n_factors: int = 3      # PCs kept in the fair-value rebuild
    z_window: int = 261     # trading days of point-in-time residuals behind each z-score
    z_min_obs: int = 60     # fewer residuals than this -> no z-score yet


@dataclass(frozen=True)
class FairValueParams:
    model: str = "nss"                                       # "nss" (Nelson-Siegel-Svensson) or "pca"
    nss: NSSSettings = field(default_factory=NSSSettings)   # NSS fit settings (see analytics/nss.py)


@dataclass(frozen=True)
class ForwardParams:
    enabled: bool = False
    grid: str | tuple[str, ...] = "nodes"  # "nodes" = forwards between quoted tenors, or explicit labels


VIEWS = {"par": "Par swaps", "fwd": "Forwards"}


@dataclass(frozen=True)
class RatesRVConfig:
    store_years: int = DEFAULT_STORE_YEARS
    panel: PanelParams = field(default_factory=PanelParams)
    pca: PCAParams = field(default_factory=PCAParams)
    forwards: ForwardParams = field(default_factory=ForwardParams)
    fair_value: FairValueParams = field(default_factory=FairValueParams)
    curves: dict[str, CurveSpec] = field(default_factory=dict)

    @property
    def views(self) -> list[str]:
        """Curve views that are built and shown: always par, plus forwards when enabled."""
        return ["par", "fwd"] if self.forwards.enabled else ["par"]

    def maturities(self, curve: str, view: str) -> list[float]:
        """Years per panel column: the tenor for par, the forward's midpoint for forwards (4y1y -> 4.5)."""
        if view == "fwd":
            return [(a + b) / 2 for a, b in self.forward_pairs(curve)]
        return self.curves[curve].years

    def forward_pairs(self, curve: str) -> list[tuple[int, int]]:
        """(start, end) years of each forward for one curve, in maturity order."""
        g = self.forwards.grid
        if g == "nodes":
            return node_pairs(self.curves[curve].years)
        return [(a, a + n) for a, n in (parse_fwd(lbl) for lbl in g)]


def rv_universe(universe: Universe, cfg: RatesRVConfig, curves: list[str] | None = None) -> Universe:
    """A Universe holding one pulled asset per curve tenor, so maia's refresh() can fill the RV store."""
    assets: dict[str, AssetSpec] = {}
    for key in curves or cfg.curves:
        c = cfg.curves[key]
        for t in c.tenors:
            stem = c.stem(t.label)
            assets[stem] = AssetSpec(stem=stem, name=f"{c.name} {t.label}", ticker=t.ticker, type=c.type)
    return Universe(types=universe.types, assets=assets)


def _panel(raw: dict | None, errors: list[str]) -> PanelParams:
    names = {f.name: f.type for f in fields(PanelParams)}
    kw = {}
    for key, value in (raw or {}).items():
        if key not in names:
            errors.append(f"panel: unknown setting {key!r}")
            continue
        try:
            kw[key] = int(value) if key == "max_fill_days" else float(value)
        except (TypeError, ValueError) as exc:
            errors.append(f"panel.{key}: {exc}")
    p = PanelParams(**kw)
    if p.max_fill_days < 0:
        errors.append("panel.max_fill_days: must be >= 0")
    if not 0 < p.min_print_share <= 1:
        errors.append("panel.min_print_share: must be in (0, 1]")
    return p


def _pca(raw: dict | None, errors: list[str]) -> PCAParams:
    names = {f.name for f in fields(PCAParams)}
    kw = {}
    for key, value in (raw or {}).items():
        if key not in names:
            errors.append(f"pca: unknown setting {key!r}")
            continue
        try:
            kw[key] = int(value)
        except (TypeError, ValueError) as exc:
            errors.append(f"pca.{key}: {exc}")
    p = PCAParams(**kw)
    if p.window < 20:
        errors.append("pca.window: must be at least 20 days")
    if p.n_factors < 1:
        errors.append("pca.n_factors: must be at least 1")
    if not 2 <= p.z_min_obs <= p.z_window:
        errors.append("pca.z_min_obs: must be between 2 and z_window")
    return p


def _forwards(raw: dict | None, errors: list[str]) -> ForwardParams:
    raw = raw or {}
    unknown = set(raw) - {"enabled", "grid"}
    if unknown:
        errors.append(f"forwards: unknown setting(s) {sorted(unknown)}")
    grid = raw.get("grid", "nodes")
    if grid != "nodes":
        if not isinstance(grid, list) or not grid:
            errors.append("forwards.grid: use 'nodes' or a list of forwards like [1y1y, 2y1y, 10y2y]")
            grid = "nodes"
        else:
            labels = []
            for lbl in grid:
                try:
                    a, n = parse_fwd(str(lbl))
                except ValueError as exc:
                    errors.append(f"forwards.grid: {exc}")
                    continue
                if a < 1:
                    errors.append(f"forwards.grid: {lbl!r} must start in 1y or later")
                labels.append(f"{a}y{n}y")
            if len(set(labels)) != len(labels):
                errors.append("forwards.grid: duplicate forwards")
            grid = tuple(sorted(labels, key=lambda s: parse_fwd(s)))
    return ForwardParams(enabled=bool(raw.get("enabled", False)), grid=grid)


def _fair_value(raw: dict | None, errors: list[str]) -> FairValueParams:
    raw = dict(raw or {})
    model = str(raw.pop("model", "nss"))
    if model not in ("nss", "pca"):
        errors.append(f"fair_value.model: must be nss or pca, got {model!r}")
        model = "nss"
    names = {f.name for f in fields(NSSSettings)}
    kw = {}
    for key, value in raw.items():
        if key not in names:
            errors.append(f"fair_value: unknown setting {key!r}")
            continue
        try:
            kw[key] = int(value) if key == "tau_points" else float(value)
        except (TypeError, ValueError) as exc:
            errors.append(f"fair_value.{key}: {exc}")
    s = NSSSettings(**kw)
    if not 0 < s.tau_min < s.tau_max:
        errors.append("fair_value: need 0 < tau_min < tau_max")
    if s.tau_points < 2 or s.min_ratio < 1 or s.stickiness < 0:
        errors.append("fair_value: tau_points >= 2, min_ratio >= 1 and stickiness >= 0")
    return FairValueParams(model=model, nss=s)


def _check_forwards(spec: CurveSpec, fp: ForwardParams, n_factors: int, errors: list[str]) -> None:
    where = f"curve {spec.key!r} forwards"
    if spec.tenors and spec.years[0] > 1:
        errors.append(f"{where}: the bootstrap needs a quote at 1Y or shorter, the first is {spec.labels[0]}")
    pairs = node_pairs(spec.years) if fp.grid == "nodes" else [(a, a + n) for a, n in map(parse_fwd, fp.grid)]
    if pairs and max(b for _, b in pairs) > max(spec.years):
        errors.append(f"{where}: forwards end beyond the longest tenor ({spec.labels[-1]})")
    if len(pairs) <= n_factors:
        errors.append(f"{where}: {len(pairs)} forwards, need more than pca.n_factors={n_factors}")


def _curve(key: str, raw: dict, universe: Universe, errors: list[str]) -> CurveSpec | None:
    where = f"curve {key!r}"
    if not _STEM_RE.match(key):
        errors.append(f"{where}: name may only use letters, digits and underscore")
    if not isinstance(raw, dict):
        errors.append(f"{where}: expected a mapping with name / type / tenors")
        return None
    unknown = set(raw) - {"name", "type", "tenors"}
    if unknown:
        errors.append(f"{where}: unknown setting(s) {sorted(unknown)}")
    typ = str(raw.get("type", "RATES"))
    if typ not in universe.types:
        errors.append(f"{where}: unknown type {typ!r} (add it to asset_types.yaml)")
    tenors: list[Tenor] = []
    seen: dict[float, str] = {}
    for label, ticker in (raw.get("tenors") or {}).items():
        label = str(label).strip().upper()
        try:
            years = parse_tenor(label)
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            continue
        if years in seen:
            errors.append(f"{where}: tenors {seen[years]!r} and {label!r} are the same maturity")
            continue
        if not ticker or not str(ticker).strip():
            errors.append(f"{where}: tenor {label!r} has no ticker")
            continue
        seen[years] = label
        tenors.append(Tenor(label=label, years=years, ticker=str(ticker).strip()))
    if len(tenors) < 4:
        errors.append(f"{where}: needs at least 4 tenors for a 3-factor PCA, got {len(tenors)}")
    tenors.sort(key=lambda t: t.years)
    return CurveSpec(key=key, name=str(raw.get("name", key)), type=typ, tenors=tuple(tenors))


def load_config(universe: Universe, config_dir: Path | str | None = None) -> RatesRVConfig:
    path = Path(config_dir or settings.CONFIG_DIR) / "ratesrv.yaml"
    if not path.exists():
        return RatesRVConfig()
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    errors: list[str] = []
    unknown = set(raw) - {"store_years", "panel", "pca", "forwards", "fair_value", "curves"}
    if unknown:
        errors.append(f"unknown top-level setting(s) {sorted(unknown)}")
    panel = _panel(raw.get("panel"), errors)
    pca = _pca(raw.get("pca"), errors)
    fwd = _forwards(raw.get("forwards"), errors)
    fv = _fair_value(raw.get("fair_value"), errors)
    curves: dict[str, CurveSpec] = {}
    for key, c in (raw.get("curves") or {}).items():
        spec = _curve(str(key), c, universe, errors)
        if spec is not None:
            curves[spec.key] = spec
            if pca.n_factors >= len(spec.tenors) and len(spec.tenors) >= 4:
                errors.append(f"curve {spec.key!r}: pca.n_factors={pca.n_factors} needs more tenors")
            if fwd.enabled and len(spec.tenors) >= 4:
                _check_forwards(spec, fwd, pca.n_factors, errors)

    if errors:
        raise RatesRVConfigError("Invalid ratesrv config:\n  " + "\n  ".join(errors))
    return RatesRVConfig(store_years=int(raw.get("store_years", DEFAULT_STORE_YEARS)), panel=panel, pca=pca,
                         forwards=fwd, fair_value=fv, curves=curves)
