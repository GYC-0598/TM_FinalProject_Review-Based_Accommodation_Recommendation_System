"""Shared utilities for the statistical extension; no model dependencies."""
from __future__ import annotations
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'output' / 'recommendation'
OUTPUT = ROOT / 'output' / 'statistics'
SEED = 20261201
BOOTSTRAP = 5000
ALPHA = 0.05
ASPECTS = ['cleanliness', 'location', 'service', 'facilities', 'quietness', 'value', 'wi_fi']
MAIN_ASPECTS = ASPECTS[:4]
METHODS = ['rating', 'tfidf', 'bert']
DISPLAY = {'rating': 'Rating', 'tfidf': 'TF-IDF', 'bert': 'BERT', 'wi_fi': 'Wi-Fi'}


def read_csv(path, required=(), ids=()):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}. See STATISTICS_README.md.')
    df = pd.read_csv(path, dtype={key: 'string' for key in ids}, encoding='utf-8-sig')
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    for key in ids:
        if df[key].isna().any() or df[key].str.strip().eq('').any():
            raise ValueError(f'{path.name}: missing {key}')
    return df


def unique(df, keys, name):
    if df.duplicated(keys).any():
        raise ValueError(f'{name}: duplicate keys {keys}')


def numeric(df, columns, allow_missing=False):
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors='raise')
        x = df[col].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(x).any() or (not allow_missing and np.isnan(x).any()):
            raise ValueError(f'{col}: invalid or missing numeric data')
    return df


def write_csv(df, out, name):
    Path(out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out) / name, index=False, encoding='utf-8-sig')


def write_json(obj, out, name):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def metadata(out, paths, **kwargs):
    files = {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    write_json({'python': platform.python_version(), 'packages': {p: version(p) for p in ['numpy','pandas','scipy','statsmodels','matplotlib']}, 'input_sha256': files, **kwargs}, out, 'run_metadata.json')


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    # An undefined test is not a discovery; count it in the family as p=1.
    valid = np.isfinite(p)
    adjusted = multipletests(np.where(valid, p, 1.), alpha=ALPHA, method='holm')[1]
    return np.where(valid, adjusted, np.nan)


def describe(df, columns):
    return df[columns].describe().T.rename_axis('variable').reset_index().rename(columns={'count':'n','50%':'median'})


def validate_settings(n_boot, seed):
    if n_boot < 1 or seed < 0:
        raise ValueError('bootstrap must be positive and seed nonnegative')
