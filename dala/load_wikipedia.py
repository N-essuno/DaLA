"""Load the Wikipedia sentences produced by fetch_recent_wikipedia.py for DaLA.

The sentences parquet only contains raw text, so the sentences are tokenised and
POS-tagged with spaCy here, producing the same columns as load_ud.py
(``ids``, ``tokens``, ``doc``, ``pos_tags``) plus provenance columns.
"""
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from dala_corrupt import SPACY_MODEL_NAME, SpacyModelSingleton

PROVENANCE_COLUMNS = ["page_id", "revid", "title", "created_at", "is_translation", "is_ai_declared"]


def load_wikipedia_pos(
    path: str | Path,
    only_candidates: bool = True,
    exclude_translations: bool = False,
    exclude_ai_declared: bool = False,
    spacy_model: str = SPACY_MODEL_NAME,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Load and POS-tag a ``*_sentences.parquet`` file from fetch_recent_wikipedia.py.

    Args:
        path:
            The sentences parquet file.
        only_candidates:
            Keep only sentences flagged ``is_candidate`` (complete sentences that
            pass the DaLA filters that do not need POS tags).
        exclude_translations:
            Drop sentences from articles declared as translations.
        exclude_ai_declared:
            Drop sentences from articles declared as AI-generated.
        spacy_model:
            spaCy model used for tokenisation and POS tags (the corruption step
            uses the same model by default).
        batch_size:
            spaCy ``nlp.pipe`` batch size.

    Returns:
        A dataframe with columns ``ids``, ``tokens``, ``doc``, ``pos_tags`` and
        the provenance columns of the input.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Wikipedia sentences file not found: {path}. "
            "Create it with: python dala/fetch_recent_wikipedia.py"
        )

    df = pd.read_parquet(path)
    missing = {"text", "is_candidate", "is_translation"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not a fetch_recent_wikipedia.py sentences file "
                         f"(missing column(s): {', '.join(sorted(missing))})")

    if only_candidates:
        df = df[df.is_candidate]
    if exclude_translations:
        df = df[~df.is_translation]
    if exclude_ai_declared and "is_ai_declared" in df.columns:
        df = df[~df.is_ai_declared]
    df = df.reset_index(drop=True)
    print(f"Wikipedia: {len(df):,} sentences selected from {path.name}")

    nlp = SpacyModelSingleton(spacy_model)
    records = []
    for doc in tqdm(nlp.pipe(df.text.tolist(), batch_size=batch_size),
                    total=len(df), desc="POS-tagging Wikipedia sentences"):
        tokens = [token.text for token in doc]
        records.append({
            "ids": [str(idx) for idx in range(1, len(tokens) + 1)],
            "tokens": tokens,
            "doc": doc.text,
            "pos_tags": [token.pos_ for token in doc],
        })

    tagged = pd.DataFrame.from_records(records, columns=["ids", "tokens", "doc", "pos_tags"])
    provenance = [column for column in PROVENANCE_COLUMNS if column in df.columns]
    return pd.concat([tagged, df[provenance]], axis=1)
