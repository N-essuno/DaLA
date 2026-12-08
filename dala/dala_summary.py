"""Summary of a created DaLA dataset: split sizes and error (corruption type) distribution."""
import datetime as dt
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from datasets.dataset_dict import DatasetDict
from scipy.special import kl_div

# Readable names, as used in the paper / data_proportion.ipynb.
ERROR_DESCRIPTIONS = {
    "flip_neighbours": "Basic 1 (flip neighbors)",
    "delete": "Basic 2 (delete)",
    "flip_en_et_suffix": "Suffix determiner",
    "flip_pronouns": "Pronouns obj vs subj",
    "flip_indefinite_article": "Indefinite determiner",
    "flip_far_for": "Får vs for",
    "corrupt_noun_r": "R mistake (nouns)",
    "corrupt_ende_ene": "Ende vs ene",
    "corrupt_verb_r": "R mistake (verbs)",
    "corrupt_adjective_r": "R mistake (adjectives)",
    "flip_han_hun_to_det": "Han/hun vs det",
    "corrupt_spelling": "Spelling errors",
    "flip_ligge_laegge": "Ligge vs lægge",
    "flip_nogle_nogen": "Nogle vs nogen",
    "flip_som_der": "Som vs der",
    "corrupt_genitive": "Genitive",
}
# Splits compared pairwise (full_train contains train, so it is left out).
COMPARED_SPLITS = ["train", "val", "test"]


def error_counts(dataset: DatasetDict) -> pd.DataFrame:
    """Number of corrupted samples per error type (rows) and split (columns)."""
    counts = {
        split_name: split.to_pandas()["corruption_type"].value_counts()
        for split_name, split in dataset.items()
    }
    table = pd.DataFrame(counts).fillna(0).astype(int)
    table["all"] = table[[s for s in COMPARED_SPLITS if s in table.columns]].sum(axis=1)
    return table.sort_values("all", ascending=False)


def split_distances(proportions: pd.DataFrame) -> pd.DataFrame:
    """Distribution distances between splits (same measures as data_proportion.ipynb)."""
    rows = []
    splits = [s for s in COMPARED_SPLITS if s in proportions.columns]
    for first, second in combinations(splits, 2):
        p, q = proportions[first].to_numpy(float), proportions[second].to_numpy(float)
        m = 0.5 * (p + q)
        rows.append({
            "splits": f"{first} vs {second}",
            "JS divergence": 0.5 * (kl_div(p, m).sum() + kl_div(q, m).sum()),
            "Total variation": 0.5 * np.abs(p - q).sum(),
            "Hellinger": np.sqrt(((np.sqrt(p) - np.sqrt(q)) ** 2).sum()) / np.sqrt(2),
        })
    return pd.DataFrame(rows)


def _markdown_table(df: pd.DataFrame, text_columns: int = 1) -> str:
    """Markdown table; the first ``text_columns`` are left-aligned, the rest right-aligned."""
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    align = "|" + "|".join("---" if i < text_columns else "---:" for i in range(len(df.columns))) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, align, *body])


def build_summary(dataset: DatasetDict, name: str, settings: str) -> str:
    """Markdown summary with settings, split sizes and the error distribution."""
    sizes = []
    for split_name, split in dataset.items():
        corruption = split.to_pandas()["corruption_type"]
        sizes.append({"split": split_name, "samples": len(corruption),
                      "correct": int(corruption.isna().sum()),
                      "corrupted": int(corruption.notna().sum())})

    counts = error_counts(dataset)
    proportions = counts / counts.sum().replace(0, 1)
    distribution = pd.DataFrame({
        "error type": counts.index,
        "description": [ERROR_DESCRIPTIONS.get(e, "") for e in counts.index],
    })
    for column in counts.columns:
        distribution[f"{column} n"] = counts[column].to_numpy()
        distribution[f"{column} %"] = [f"{100 * v:.2f}" for v in proportions[column]]
    totals = {"error type": "**total**", "description": ""}
    for column in counts.columns:
        totals[f"{column} n"] = int(counts[column].sum())
        totals[f"{column} %"] = "100.00"
    distribution = pd.concat([distribution, pd.DataFrame([totals])], ignore_index=True)

    distances = split_distances(proportions)
    for column in distances.columns[1:]:
        distances[column] = distances[column].map(lambda v: f"{v:.4f}")

    created = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    sections = [
        f"# DaLA summary: {name}",
        f"Created: {created}",
        "## Settings\n\n```\n" + settings.strip() + "\n```",
        "## Splits\n\n" + _markdown_table(pd.DataFrame(sizes)),
        "## Error distribution\n\n"
        "Counts (`n`) and percentages (`%`) of the corrupted samples in each split. "
        "`all` is train + val + test.\n\n" + _markdown_table(distribution, text_columns=2),
    ]
    if not distances.empty:
        sections.append(
            "## Distance between split error distributions\n\n"
            "0 = identical distributions (JS divergence in nats).\n\n" + _markdown_table(distances)
        )
    return "\n\n".join(sections) + "\n"


def write_summary(dataset: DatasetDict, path: Path, name: str, settings: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_summary(dataset, name, settings), encoding="utf-8")
    print(f"DaLA: summary written to {path}")
