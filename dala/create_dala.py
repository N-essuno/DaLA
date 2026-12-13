"""Create the DaLA datasets and upload them to the HF Hub.

Two ways of running:
    python create_dala.py                          # settings from the constants below
    python create_dala.py --config ../configs/dala_wikipedia.yaml   # settings from YAML

See dala_config.py and configs/ for the YAML format.
"""
import argparse
import os
import textwrap
import warnings
from pathlib import Path

import pandas as pd
from datasets.arrow_dataset import Dataset
from datasets.dataset_dict import DatasetDict
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.hf_api import HfApi
from dotenv import load_dotenv

from pandas.errors import SettingWithCopyWarning

from dala_config import DalaConfig, load_config
from dala_corrupt import corrupt_dala
from dala_summary import write_summary
from load_ud import load_dadt_pos
from dala_utils import join_tokens

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv('envs.env')
load_dotenv(PROJECT_ROOT / 'envs.env')
hf_token = os.getenv("HF_TOKEN")


def require_hf_token() -> str:
    """Fail early (before corrupting anything) if the dataset cannot be pushed."""
    if hf_token is None or hf_token == "":
        raise ValueError("HF_TOKEN not found in environment variables. Please set it in envs.env.")
    return hf_token


MIN_NUM_CHARS_IN_DOCUMENT = 2
MAX_NUM_CHARS_IN_DOCUMENT = 5000

SOURCE_DATASET = "tv2r"  # Options: "ud", "tv2r"
TV2R_DALA_INPUT_PATH = PROJECT_ROOT / "it_version" / "data" / "tv2r_dala_input.parquet"
CORRUPTION_NUM_WORKERS = min(30, max(1, (os.cpu_count() or 2) - 1))
CORRUPTION_CHUNK_SIZE = 500
CORRUPTION_RANDOM_SEED = 4242

# ScaLA proportions (set USE_SPLIT_PROPORTIONS = False)
# train = 512*2 = 1024 samples
# test = 1024*2 = 2048 samples
# validation = 128*2 = 256 samples

# DaLA medium proportions
# TRAIN_PROPORTION = 0.6
# TEST_PROPORTION = 0.35
# SIZE_NAME = "medium_"

# DaLA large proportions
TRAIN_PROPORTION = 0.8
TEST_PROPORTION = 0.15
SIZE_NAME = ""

USE_SPLIT_PROPORTIONS = False

CREATE_GENERATIVE = False
INCLUDE_CORRECT = True # If True and CREATE_GENERATIVE is True, the non corrupted sentences as included as samples

# If creating generative version, keep split proportions and optionally
# sample fixed split sizes after filtering.
GEN_TRAIN_SIZE = None
GEN_TEST_SIZE = None
GEN_VAL_SIZE = None

if CREATE_GENERATIVE:
    USE_SPLIT_PROPORTIONS = True
    TRAIN_PROPORTION = 0.8
    TEST_PROPORTION = 0.15
    SIZE_NAME = ""

GEN_STR = "gen_"

VERSION = "tv2r_default"

if not CREATE_GENERATIVE:
    GEN_STR = ""

if not USE_SPLIT_PROPORTIONS:
    SIZE_NAME = ""

DATASET_ID = f"giannor/dala_{GEN_STR}{SIZE_NAME}{VERSION}"

EXCLUDED_GENERATIVE_CORRUPTIONS = {"delete", "flip_neighbours"}

def filter_and_sample_split(
    dataset_split: Dataset,
    split_name: str,
    sample_size: int | None = None,
) -> Dataset:
    """Filter disallowed corruption types and optionally sample a fixed-size split."""
    filtered = dataset_split.filter(
        lambda example: example.get("corruption_type") not in EXCLUDED_GENERATIVE_CORRUPTIONS
    )

    if sample_size is None:
        return filtered

    if len(filtered) < sample_size:
        raise ValueError(
            f"Not enough samples in {split_name} after filtering "
            f"({len(filtered)} < {sample_size})."
        )

    return filtered.shuffle(seed=4242).select(range(sample_size))

def load_source_dataframe(
    source_dataset: str,
    source_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load a sentence dataframe in the format expected by the corruption pipeline."""
    if source_dataset == "ud":
        # Load the POS dataset
        pos_dataset = load_dadt_pos()

        # Merge the DDT POS dataframes to a single dataframe, with columns `ids`,
        # `tokens`, `doc` and `pos_tags`
        return pd.concat(pos_dataset.values(), ignore_index=True)

    if source_dataset == "tv2r":
        path = Path(source_path) if source_path is not None else TV2R_DALA_INPUT_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"TV2R DALA input file not found: {path}. "
                "Create it with: python it_version/preprocess.py --write-dala-input"
            )

        df = pd.read_parquet(path)
        required_columns = {"tokens", "doc", "pos_tags"}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required TV2R DALA input column(s): {missing}")
        for column in ["ids", "tokens", "pos_tags"]:
            if column in df.columns:
                df[column] = df[column].map(as_python_list)
        return df

    raise ValueError("source_dataset must be either 'ud' or 'tv2r'.")


def as_python_list(value):
    """Normalize parquet nested values to lists expected by corruption code."""
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def main(
    use_split_proportions: bool,
    create_generative_version=False,
    version="test",
    source_dataset: str = SOURCE_DATASET,
    source_path: str | Path | None = None,
    corruption_num_workers: int = CORRUPTION_NUM_WORKERS,
    corruption_chunk_size: int = CORRUPTION_CHUNK_SIZE,
    corruption_random_seed: int = CORRUPTION_RANDOM_SEED,
) -> DatasetDict[str, Dataset] | None:
    """Create the DaLA dataset and upload it to the HF Hub (settings from the constants)."""
    lang = "da"
    gen_str = "gen_" if create_generative_version else ""
    token = require_hf_token()

    df = load_source_dataframe(source_dataset=source_dataset, source_path=source_path)
    dataset = build_dala(
        df,
        use_split_proportions=use_split_proportions,
        train_proportion=TRAIN_PROPORTION,
        test_proportion=TEST_PROPORTION,
        create_generative_version=create_generative_version,
        corruption_num_workers=corruption_num_workers,
        corruption_chunk_size=corruption_chunk_size,
        corruption_random_seed=corruption_random_seed,
    )
    save_dala(
        dataset,
        output_dir=Path("../la_output"),
        file_stem=f"dala_{lang}_{gen_str}{SIZE_NAME}{version}",
        dataset_id=DATASET_ID,
        push_to_hub=True,
        private=True,
        token=token,
    )
    return dataset


def main_from_config(
    config: DalaConfig,
    corruption_num_workers: int = CORRUPTION_NUM_WORKERS,
    corruption_chunk_size: int = CORRUPTION_CHUNK_SIZE,
    corruption_random_seed: int = CORRUPTION_RANDOM_SEED,
) -> DatasetDict[str, Dataset]:
    """Create the DaLA dataset with the settings of a YAML config."""
    print("DaLA config:\n" + textwrap.indent(config.describe(), "  "))
    token = require_hf_token() if config.push_to_hub else None

    if config.input.type == "ud":
        df = load_source_dataframe(source_dataset="ud")
    else:
        # Imported here so that the UD/legacy path does not depend on it.
        from load_wikipedia import load_wikipedia_pos

        df = load_wikipedia_pos(
            config.input.paths,
            only_candidates=config.input.only_candidates,
            exclude_translations=config.input.exclude_translations,
            exclude_machine_translations=config.input.exclude_machine_translations,
            exclude_ai_declared=config.input.exclude_ai_declared,
            created_before=config.input.created_before,
            exclude_titles=config.input.exclude_titles,
        )

    dataset = build_dala(
        df,
        use_split_proportions=config.use_split_proportions,
        train_proportion=config.train_proportion,
        test_proportion=config.test_proportion,
        create_generative_version=config.generative,
        corruption_num_workers=corruption_num_workers,
        corruption_chunk_size=corruption_chunk_size,
        corruption_random_seed=corruption_random_seed,
        gen_train_size=config.generative_sizes.get("train"),
        gen_val_size=config.generative_sizes.get("val"),
        gen_test_size=config.generative_sizes.get("test"),
        include_full_train=config.full_train,
        corruption_order=config.corruption_order,
    )
    write_summary(
        dataset,
        path=config.dataset_dir / f"{config.name}_summary.md",
        name=config.name,
        settings=config.describe(),
    )
    save_dala(
        dataset,
        output_dir=config.dataset_dir,
        file_stem=config.name,
        dataset_id=config.dataset_id,
        push_to_hub=config.push_to_hub,
        private=config.private,
        token=token,
    )
    return dataset


def build_dala(
    df: pd.DataFrame,
    use_split_proportions: bool,
    train_proportion: float | None,
    test_proportion: float | None,
    create_generative_version: bool,
    corruption_num_workers: int = CORRUPTION_NUM_WORKERS,
    corruption_chunk_size: int = CORRUPTION_CHUNK_SIZE,
    corruption_random_seed: int = CORRUPTION_RANDOM_SEED,
    gen_train_size: int | None = GEN_TRAIN_SIZE,
    gen_val_size: int | None = GEN_VAL_SIZE,
    gen_test_size: int | None = GEN_TEST_SIZE,
    include_full_train: bool = True,
    corruption_order: str = "ud",
) -> DatasetDict[str, Dataset]:
    """Filter, split and corrupt the source sentences into the DaLA splits.

    :param df: Source sentences with columns `tokens`, `doc` and `pos_tags`.
    :param use_split_proportions: Use `train_proportion` / `test_proportion` (validation
        gets the rest); otherwise use the ScaLA split sizes and add a `full_train` split.
    :param gen_train_size, gen_val_size, gen_test_size: Generative version only: number
        of samples to draw from each split after filtering (None = keep all).
    :param include_full_train: With the ScaLA split sizes, also create the `full_train` split.
    :param corruption_order: Order in which the corruption functions are tried ("ud" or "wikipedia").
    :return: The DaLA splits.
    """
    if create_generative_version:
        print(f"Creating DaLA dataset (generative version)...")
    else:
        print(f"Creating DaLA dataset...")

    # Drop the duplicates
    df = df.drop_duplicates(subset="doc").reset_index(drop=True)

    # Remove samples with five or fewer tokens
    df = df[df.tokens.map(lambda lst: len(lst) > 5)]

    # Remove samples with five or fewer distinct POS tags
    df = df[df.pos_tags.map(lambda lst: len(set(lst)) > 5)]

    # Remove samples with an odd number of quotes
    df = df[df.doc.map(lambda doc: doc.count('"') % 2 == 0)]

    # Remove samples which starts with punctuation
    df = df[df.pos_tags.map(lambda lst: lst[0] not in ["PUNCT", "SYM"])]

    # Remove samples containing more than one '=' character, as this is used to
    # indicate a tag
    df = df[df.doc.map(lambda doc: doc.count("=") <= 1)]

    # Remove samples containing 'SLUTORD', as this is used to indicate a tag
    df = df[~df.doc.str.contains("SLUTORD")]

    # Create a training, validation, and test set. Note that we
    # will corrupt the data, so this is only half the size of the final
    # datasets. In the case where the dataframe does not contain enough samples
    # for all the splits, we keep halving the test size until we have enough
    # samples.
    full_dataset_size = len(df)

    if use_split_proportions:
        train_size = int(full_dataset_size * train_proportion)
        test_size = int(full_dataset_size * test_proportion)
        val_size = full_dataset_size - train_size - test_size
    else:
        train_size = 512
        test_size = 1024
        val_size = 128

    while test_size >= 128:
        try:
            val_df = df.sample(n=val_size, random_state=4242)
            df_filtered = df[~df.index.isin(val_df.index)]
            test_df = df_filtered.sample(n=test_size, random_state=4242)
            full_train_df = df_filtered[~df_filtered.index.isin(test_df.index)]
            train_df = full_train_df.sample(n=train_size, random_state=4242)
            break
        except ValueError:
            test_size //= 2
    else:
        raise ValueError(
            f"Not enough samples to create the splits. Found {len(df):,} "
            f"samples, but need at least 768."
        )

    # Only work with samples where the document is not very large or small We do
    # it after we have made the splits to ensure that the dataset is minimally
    # affected.
    new_train_df = train_df.copy()
    new_train_df["text_len"] = new_train_df.doc.str.len()
    new_train_df = (new_train_df
                    .query(f"text_len >= {MIN_NUM_CHARS_IN_DOCUMENT}")
                    .query(f"text_len <= {MAX_NUM_CHARS_IN_DOCUMENT}")
                    )

    new_val_df = val_df.copy()
    new_val_df["text_len"] = new_val_df.doc.str.len()
    new_val_df = (new_val_df
                  .query(f"text_len >= {MIN_NUM_CHARS_IN_DOCUMENT}")
                  .query(f"text_len <= {MAX_NUM_CHARS_IN_DOCUMENT}")
                  )

    new_test_df = test_df.copy()
    new_test_df["text_len"] = new_test_df.doc.str.len()
    new_test_df = (new_test_df
                   .query(f"text_len >= {MIN_NUM_CHARS_IN_DOCUMENT}")
                   .query(f"text_len <= {MAX_NUM_CHARS_IN_DOCUMENT}")
                   )

    new_full_train_df = full_train_df.copy()
    new_full_train_df["text_len"] = new_full_train_df.doc.str.len()
    new_full_train_df = (new_full_train_df
                         .query(f"text_len >= {MIN_NUM_CHARS_IN_DOCUMENT}")
                         .query(f"text_len <= {MAX_NUM_CHARS_IN_DOCUMENT}")
                         )

    # Add the corrupted data and turn the dataframes into Hugging Face Dataset objects
    train = prepare_df(
        new_train_df,
        split="train",
        create_generative_version=create_generative_version,
        corruption_num_workers=corruption_num_workers,
        corruption_chunk_size=corruption_chunk_size,
        corruption_random_seed=corruption_random_seed,
        corruption_order=corruption_order,
    )
    val = prepare_df(
        new_val_df,
        split="val",
        create_generative_version=create_generative_version,
        corruption_num_workers=corruption_num_workers,
        corruption_chunk_size=corruption_chunk_size,
        corruption_random_seed=corruption_random_seed,
        corruption_order=corruption_order,
    )
    test = prepare_df(
        new_test_df,
        split="test",
        create_generative_version=create_generative_version,
        corruption_num_workers=corruption_num_workers,
        corruption_chunk_size=corruption_chunk_size,
        corruption_random_seed=corruption_random_seed,
        corruption_order=corruption_order,
    )

    # Generative: exclude basic corruptions and optionally sample fixed split sizes
    if create_generative_version:
        train = filter_and_sample_split(train, "train", gen_train_size)
        val = filter_and_sample_split(val, "val", gen_val_size)
        test = filter_and_sample_split(test, "test", gen_test_size)

    if not use_split_proportions and include_full_train:
        full_train = prepare_df(
            new_full_train_df,
            split="train",
            create_generative_version=create_generative_version,
            is_full_train=True,
            corruption_num_workers=corruption_num_workers,
            corruption_chunk_size=corruption_chunk_size,
            corruption_random_seed=corruption_random_seed,
            corruption_order=corruption_order,
        )
        dataset = DatasetDict(
            train=train, val=val, test=test, full_train=full_train
        )
    else:
        dataset = DatasetDict(
            train=train, val=val, test=test
        )

    return dataset


def save_dala(
    dataset: DatasetDict[str, Dataset],
    output_dir: Path,
    file_stem: str,
    dataset_id: str,
    push_to_hub: bool,
    private: bool,
    token: str | None,
) -> None:
    """Save every split to `<output_dir>/<file_stem>_<split>.csv` and push to the HF Hub."""
    # Save the dataset to CSV files
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split in dataset.items():
        split.to_csv(str(output_dir / f"{file_stem}_{split_name}.csv"))
    print(f"DaLA: saved {', '.join(dataset)} splits to {output_dir}/{file_stem}_<split>.csv")

    if not push_to_hub:
        return

    # Remove the dataset from Hugging Face Hub if it already exists
    try:
        api = HfApi()
        api.delete_repo(dataset_id, repo_type="dataset")
    except RepositoryNotFoundError:
        pass

    # Push the dataset to the Hugging Face Hub
    visibility = "private" if private else "public"
    print(f"DaLA: pushing dataset to HuggingFace ({dataset_id}, {visibility})...")
    dataset.push_to_hub(dataset_id, private=private, token=token)


def prepare_df(
    df: pd.DataFrame,
    split: str,
    create_generative_version: bool,
    is_full_train=False,
    corruption_num_workers: int = CORRUPTION_NUM_WORKERS,
    corruption_chunk_size: int = CORRUPTION_CHUNK_SIZE,
    corruption_random_seed: int = CORRUPTION_RANDOM_SEED,
    corruption_order: str = "ud",
) -> Dataset:
    """Prepare a dataframe by adding an equal number of corruptions to it.

    :param df: The dataframe to prepare.
    :param split: The split to prepare the dataframe for.
    :return: The prepared dataset.
    """
    if is_full_train:
        temp_split_name = "full_train"
    else:
        temp_split_name = split

    print(f"DaLA: Creating {temp_split_name} split...")

    if is_full_train:
        print(f"\tINFO: Standard proportions do not include all possible samples train/val/test splits. This split contains all of them.")

    if create_generative_version:
        print(f"\tINFO: Creating generative version of the split.")
        if INCLUDE_CORRECT:
            print(f"\tINFO: Including correct sentences in the generative split.")

    print(
        f"\tINFO: Corrupting with {corruption_num_workers} worker(s) "
        f"(chunk size: {corruption_chunk_size})."
    )

    # Reset the index of the dataframe
    df.reset_index(drop=True, inplace=True)

    # Get the corrupted strings (corrupted, corruption_type, original, affected_token_1, affected_token_2)
    corrupted_list = corrupt_dala(
        df,
        create_generative_version,
        num_workers=corruption_num_workers,
        chunk_size=corruption_chunk_size,
        random_seed=corruption_random_seed,
        corruption_order=corruption_order,
    )

    # Add the corrupted strings to the dataframe
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=SettingWithCopyWarning)
        df["corrupted"] = [tup[0] for tup in corrupted_list]
        df["corruption_type"] = [tup[1] for tup in corrupted_list]
        df["original"] = [tup[2] for tup in corrupted_list]
        df["affected_token_1"] = [tup[3] for tup in corrupted_list]
        df["affected_token_2"] = [tup[4] for tup in corrupted_list]

    if create_generative_version:
        # Restructure the dataframe to have columns 'original', 'corrupted', 'corruption_type', with one sample per row
        df = pd.DataFrame(
            dict(
                original=df.original.tolist(),
                corrupted=df.corrupted.explode().tolist(),
                corruption_type=df.corruption_type.explode().tolist(),
                affected_token_1=df.affected_token_1.tolist(),
                affected_token_2=df.affected_token_2.tolist(),
            )
        )
        if INCLUDE_CORRECT:
            correct_df = pd.DataFrame(
                dict(
                    original=df.original.tolist(),
                    corrupted=df.original.tolist(),
                    corruption_type=[None for _ in range(len(df))],
                    affected_token_1=[None for _ in range(len(df))],
                    affected_token_2=[None for _ in range(len(df))],
                )
            )
            df = pd.concat([df, correct_df], ignore_index=True)
    else:
        # Restructure the dataframe to have columns 'text', 'corruption_type' and 'label', with one sample per row
        df = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        text=df.tokens.map(join_tokens).tolist(),
                        corruption_type=[None for _ in range(len(df))],
                        label=["correct" for _ in range(len(df))],
                    )
                ),
                pd.DataFrame(
                    dict(
                        text=df.corrupted.explode().tolist(),
                        corruption_type=df.corruption_type.explode().tolist(),
                        label=["incorrect" for _ in range(len(df))],
                    )
                ),
            ]
        )

    # Shuffle the dataframe
    df = df.sample(frac=1.0, random_state=4242).reset_index(drop=True)

    if is_full_train:
        print(f"DaLA: full_train split created (including all samples)")
    else:
        print(f"DaLA: {split} created")

    # Convert the dataframe to a Hugging Face Dataset and return it
    return Dataset.from_pandas(df, split=split)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the DaLA datasets and upload them to the HF Hub.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config (see configs/). Without it, the constants in this file are used.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.config is not None:
        main_from_config(load_config(args.config))
    else:
        main(
            use_split_proportions=USE_SPLIT_PROPORTIONS,
            create_generative_version=CREATE_GENERATIVE,
            version=VERSION,
            source_dataset=SOURCE_DATASET,
            corruption_num_workers=CORRUPTION_NUM_WORKERS,
            corruption_chunk_size=CORRUPTION_CHUNK_SIZE,
            corruption_random_seed=CORRUPTION_RANDOM_SEED,
        )
