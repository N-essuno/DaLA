"""YAML configuration for create_dala.py.

Example (see configs/ for complete files)::

    name: dala_wiki_v1            # files: la_output/<name>/, HF repo: <hf_namespace>/<name>
    input:
      type: wikipedia             # ud (default) | wikipedia
      path: output/wikipedia/dawiki_new_20261020_20261124_sentences.parquet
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
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_TYPES = {"ud", "wikipedia"}
# Proportions used by the legacy configuration when creating the generative
# version without explicit proportions (see create_dala.py).
GENERATIVE_DEFAULT_SPLITS = (0.8, 0.15)

TOP_LEVEL_KEYS = {"name", "input", "splits", "generative", "generative_sizes", "push_to_hub",
                  "private", "hf_namespace", "output_dir"}
GENERATIVE_SIZE_KEYS = ("train", "val", "test")
INPUT_KEYS = {
    "ud": {"type"},
    "wikipedia": {"type", "path", "only_candidates", "exclude_translations",
                  "exclude_ai_declared"},
}


@dataclass
class InputConfig:
    type: str = "ud"
    path: Path | None = None
    only_candidates: bool = True
    exclude_translations: bool = False
    exclude_ai_declared: bool = False


@dataclass
class DalaConfig:
    name: str
    input: InputConfig = field(default_factory=InputConfig)
    # None means ScaLA split sizes (train 512, test 1024, val 128 sentences,
    # i.e. twice as many samples, plus a full_train split).
    train_proportion: float | None = None
    test_proportion: float | None = None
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
            splits = "ScaLA sizes (1024 / 2048 / 256 samples + full_train)"
        source = self.input.type if self.input.path is None else f"{self.input.type} ({self.input.path})"
        generative = str(self.generative)
        if self.generative_sizes:
            generative += " (sampled sizes: " + " / ".join(
                f"{k} {v}" for k, v in self.generative_sizes.items()) + ")"
        return (f"name: {self.name}\ninput: {source}\nsplits: {splits}\n"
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
        if not raw.get("path"):
            raise ValueError("input.path is required for input.type 'wikipedia' "
                             "(a *_sentences.parquet file from fetch_recent_wikipedia.py)")
        config.path = resolve_path(raw["path"])
        for key in ["only_candidates", "exclude_translations", "exclude_ai_declared"]:
            if key in raw:
                setattr(config, key, _check_bool(f"input.{key}", raw[key]))
    return config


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
