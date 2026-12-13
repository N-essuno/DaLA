"""YAML configuration for create_dala.py.

Example (see configs/ for complete files)::

    name: dala_wiki_v1            # files: la_output/<name>/, HF repo: <hf_namespace>/<name>
    input:
      type: wikipedia             # ud (default) | wikipedia
      path: output/wikipedia/dawiki_new_20261020_20261124_sentences.parquet  # or a list
      exclude_machine_translations: true   # optional: drop Content Translation articles
      created_before: 2026-12-01           # optional: articles created before (UTC)
      exclude_titles: [Leapmotor]          # optional: article titles to drop
    splits:                       # omit for the ScaLA split sizes
      train: 0.8
      test: 0.15                  # validation = the rest
    generative: false
    generative_sizes:             # generative only, optional: samples kept per split
      train: 1024                 # (after filtering), e.g. the ScaLA sizes
      val: 256
      test: 2048

Relative paths are resolved against the project root.
"""
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Same as dala_corrupt.CORRUPTION_ORDERS (not imported to keep this module light).
CORRUPTION_ORDERS = ("ud", "wikipedia")
INPUT_TYPES = {"ud", "wikipedia"}
# Proportions used by the legacy configuration when creating the generative
# version without explicit proportions (see create_dala.py).
GENERATIVE_DEFAULT_SPLITS = (0.8, 0.15)

TOP_LEVEL_KEYS = {"name", "input", "splits", "full_train", "corruption_order", "generative",
                  "generative_sizes", "push_to_hub", "private", "hf_namespace", "output_dir"}
GENERATIVE_SIZE_KEYS = ("train", "val", "test")
INPUT_KEYS = {
    "ud": {"type"},
    "wikipedia": {"type", "path", "only_candidates", "exclude_translations",
                  "exclude_machine_translations", "exclude_ai_declared", "created_before",
                  "exclude_titles"},
}


@dataclass
class InputConfig:
    type: str = "ud"
    # One or more sentences parquet files (concatenated)
    paths: list[Path] = field(default_factory=list)
    only_candidates: bool = True
    exclude_translations: bool = False
    exclude_machine_translations: bool = False
    exclude_ai_declared: bool = False
    created_before: dt.datetime | None = None
    exclude_titles: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path | None:
        """The input file, if there is exactly one."""
        return self.paths[0] if len(self.paths) == 1 else None

    def describe(self) -> str:
        if not self.paths:
            return self.type
        files = ", ".join(str(p) for p in self.paths)
        filters = [key for key in ("exclude_translations", "exclude_machine_translations",
                                   "exclude_ai_declared") if getattr(self, key)]
        if self.created_before is not None:
            filters.append(f"created_before {self.created_before.isoformat()}")
        if self.exclude_titles:
            filters.append(f"exclude_titles ({len(self.exclude_titles)})")
        return f"{self.type} ({files})" + (f" [{', '.join(filters)}]" if filters else "")


@dataclass
class DalaConfig:
    name: str
    input: InputConfig = field(default_factory=InputConfig)
    # None means ScaLA split sizes (train 512, test 1024, val 128 sentences,
    # i.e. twice as many samples, plus a full_train split).
    train_proportion: float | None = None
    test_proportion: float | None = None
    # ScaLA split sizes only: also create the full_train split.
    full_train: bool = True
    # Order in which the corruption functions are tried (see dala_corrupt.CORRUPTION_ORDERS).
    corruption_order: str = "ud"
    generative: bool = False
    # Generative only: number of samples drawn from each split after filtering
    # (missing split = keep all), as GEN_TRAIN_SIZE etc. in create_dala.py.
    generative_sizes: dict[str, int] = field(default_factory=dict)
    push_to_hub: bool = True
    private: bool = True  # visibility of the HF dataset repo
    hf_namespace: str = "giannor"
    output_dir: Path = PROJECT_ROOT / "la_output"

    @property
    def use_split_proportions(self) -> bool:
        return self.train_proportion is not None

    @property
    def dataset_id(self) -> str:
        return f"{self.hf_namespace}/{self.name}"

    @property
    def dataset_dir(self) -> Path:
        """Folder with the CSVs and the summary: <output_dir>/<name>/."""
        return self.output_dir / self.name

    def describe(self) -> str:
        if self.use_split_proportions:
            val = 1 - self.train_proportion - self.test_proportion
            splits = f"train {self.train_proportion:g} / test {self.test_proportion:g} / val {val:g}"
        else:
            splits = "ScaLA sizes (1024 / 2048 / 256 samples" + (" + full_train)" if self.full_train else ")")
        source = self.input.describe()
        generative = str(self.generative)
        if self.generative_sizes:
            generative += " (sampled sizes: " + " / ".join(
                f"{k} {v}" for k, v in self.generative_sizes.items()) + ")"
        return (f"name: {self.name}\ninput: {source}\nsplits: {splits}\n"
                f"corruption order: {self.corruption_order}\n"
                f"generative: {generative}\noutput: {self.dataset_dir}/\n"
                f"push to hub: {self.hub_description}")

    @property
    def hub_description(self) -> str:
        if not self.push_to_hub:
            return "no"
        return f"{self.dataset_id} ({'private' if self.private else 'public'})"


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _check_keys(section: str, values: dict, allowed: set[str]) -> None:
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown key(s) in {section}: {', '.join(sorted(unknown))}. "
                         f"Allowed: {', '.join(sorted(allowed))}")


def _check_bool(section: str, value) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{section} must be true or false, got {value!r}")
    return value


def _parse_input(raw) -> InputConfig:
    if raw is None:
        return InputConfig()
    if isinstance(raw, str):
        raw = {"type": raw}
    if not isinstance(raw, dict):
        raise ValueError("input must be a mapping or one of: " + ", ".join(sorted(INPUT_TYPES)))

    input_type = raw.get("type", "ud")
    if input_type not in INPUT_TYPES:
        raise ValueError(f"input.type must be one of {sorted(INPUT_TYPES)}, got {input_type!r}")
    _check_keys("input", raw, INPUT_KEYS[input_type])

    config = InputConfig(type=input_type)
    if input_type == "wikipedia":
        paths = raw.get("path")
        if isinstance(paths, str):
            paths = [paths]
        if not paths or not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
            raise ValueError("input.path is required for input.type 'wikipedia': a "
                             "*_sentences.parquet file from fetch_recent_wikipedia.py, or a list")
        config.paths = [resolve_path(p) for p in paths]
        for key in ["only_candidates", "exclude_translations", "exclude_machine_translations",
                    "exclude_ai_declared"]:
            if key in raw:
                setattr(config, key, _check_bool(f"input.{key}", raw[key]))
        if "created_before" in raw:
            config.created_before = _parse_datetime("input.created_before", raw["created_before"])
        if "exclude_titles" in raw:
            titles = raw["exclude_titles"]
            if not isinstance(titles, list) or not all(isinstance(t, str) and t.strip() for t in titles):
                raise ValueError("input.exclude_titles must be a list of article titles")
            config.exclude_titles = [t.strip() for t in titles]
    return config


def _parse_datetime(section: str, value) -> dt.datetime:
    """An ISO date or datetime (YAML may already parse it), interpreted as UTC if naive."""
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, dt.date):
        parsed = dt.datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        try:
            parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{section} must be an ISO date or datetime, got {value!r}") from None
    else:
        raise ValueError(f"{section} must be an ISO date or datetime, got {value!r}")
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _parse_splits(raw) -> tuple[float | None, float | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise ValueError("splits must be a mapping with 'train' and 'test' proportions")
    _check_keys("splits", raw, {"train", "test"})
    if set(raw) != {"train", "test"}:
        raise ValueError("splits needs both 'train' and 'test' (validation gets the rest)")

    train, test = raw["train"], raw["test"]
    for key, value in [("train", train), ("test", test)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise ValueError(f"splits.{key} must be a number between 0 and 1, got {value!r}")
    if train + test >= 1:
        raise ValueError(f"splits.train + splits.test must be < 1 to leave a validation "
                         f"split, got {train + test:g}")
    return float(train), float(test)


def _parse_generative_sizes(raw) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError("generative_sizes must be a mapping with train / val / test sizes")
    _check_keys("generative_sizes", raw, set(GENERATIVE_SIZE_KEYS))
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"generative_sizes.{key} must be a positive integer, got {value!r}")
    return {key: raw[key] for key in GENERATIVE_SIZE_KEYS if key in raw}


def load_config(path: str | Path) -> DalaConfig:
    """Read and validate a DaLA YAML config."""
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the config must be a YAML mapping")

    try:
        _check_keys("config", raw, TOP_LEVEL_KEYS)
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name is required: the dataset name without split, e.g. 'dala_gen_v2'")
        if "/" in name:
            raise ValueError(f"name must not contain '/' ({name!r}): set the HF user or "
                             "organisation with hf_namespace instead")

        config = DalaConfig(name=name.strip(), input=_parse_input(raw.get("input")))
        config.train_proportion, config.test_proportion = _parse_splits(raw.get("splits"))
        config.full_train = _check_bool("full_train", raw.get("full_train", True))
        if "full_train" in raw and config.use_split_proportions:
            raise ValueError("full_train is only used with the ScaLA split sizes (no `splits`)")
        config.corruption_order = raw.get("corruption_order", "ud")
        if config.corruption_order not in CORRUPTION_ORDERS:
            raise ValueError(f"corruption_order must be one of {list(CORRUPTION_ORDERS)}, "
                             f"got {config.corruption_order!r}")
        config.generative = _check_bool("generative", raw.get("generative", False))
        config.generative_sizes = _parse_generative_sizes(raw.get("generative_sizes"))
        if config.generative_sizes and not config.generative:
            raise ValueError("generative_sizes is only used with generative: true")
        config.push_to_hub = _check_bool("push_to_hub", raw.get("push_to_hub", True))
        config.private = _check_bool("private", raw.get("private", True))
        config.hf_namespace = str(raw.get("hf_namespace", config.hf_namespace))
        if "output_dir" in raw:
            config.output_dir = resolve_path(raw["output_dir"])
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None

    # Same behaviour as the legacy configuration: the generative version is
    # created with split proportions, 0.8 / 0.15 unless given explicitly.
    if config.generative and not config.use_split_proportions:
        config.train_proportion, config.test_proportion = GENERATIVE_DEFAULT_SPLITS
    return config
