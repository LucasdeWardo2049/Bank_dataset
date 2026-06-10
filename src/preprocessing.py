"""Funcoes reutilizaveis de carga, limpeza e preprocessamento."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv"
FALLBACK_DATA_PATHS = [
    PROJECT_ROOT / "data" / "bank_marketing.csv",
    PROJECT_ROOT / "dataset.csv",
]
TARGET_COLUMN = "y"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Carrega o dataset local com deteccao automatica de separador."""
    if path is None:
        if DEFAULT_DATA_PATH.exists():
            path = DEFAULT_DATA_PATH
        else:
            path = next((candidate for candidate in FALLBACK_DATA_PATHS if candidate.exists()), FALLBACK_DATA_PATHS[0])

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset nao encontrado: {data_path}")

    return pd.read_csv(data_path, sep=None, engine="python")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicados, normaliza textos e preenche valores ausentes."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.astype(str).str.strip()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    numeric_columns = cleaned.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        median = cleaned[column].median()
        cleaned[column] = cleaned[column].fillna(median)

    categorical_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in categorical_columns:
        if cleaned[column].isna().any():
            mode = cleaned[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)

    return cleaned


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza a variavel alvo e preserva as demais variaveis do dataset."""
    engineered = df.copy()
    engineered.columns = engineered.columns.astype(str).str.strip()

    if TARGET_COLUMN not in engineered.columns and "deposit" in engineered.columns:
        engineered = engineered.rename(columns={"deposit": TARGET_COLUMN})

    if TARGET_COLUMN not in engineered.columns:
        raise ValueError("A coluna alvo precisa estar como 'deposit' ou 'y'.")

    target = engineered[TARGET_COLUMN]
    if pd.api.types.is_numeric_dtype(target):
        unique_values = set(pd.Series(target).dropna().astype(int).unique())
        if not unique_values.issubset({0, 1}):
            raise ValueError("Alvo numerico deve conter apenas 0 e 1.")
        engineered[TARGET_COLUMN] = target.astype(int)
        return engineered

    normalized_target = target.astype("string").str.strip().str.lower()
    target_map = {"no": 0, "yes": 1, "0": 0, "1": 1}
    engineered[TARGET_COLUMN] = normalized_target.map(target_map)

    if engineered[TARGET_COLUMN].isna().any():
        invalid_values = sorted(normalized_target[engineered[TARGET_COLUMN].isna()].dropna().unique())
        raise ValueError(f"Valores invalidos na coluna alvo: {invalid_values}")

    engineered[TARGET_COLUMN] = engineered[TARGET_COLUMN].astype(int)
    return engineered


def split_data(
    df: pd.DataFrame,
    include_duration: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em treino e teste estratificados."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError("Execute feature_engineering antes de split_data.")

    features = df.drop(columns=[TARGET_COLUMN]).copy()
    if not include_duration and "duration" in features.columns:
        features = features.drop(columns=["duration"])

    target = df[TARGET_COLUMN].astype(int)
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def _make_one_hot_encoder() -> OneHotEncoder:
    """Cria OneHotEncoder compativel com versoes novas e antigas do sklearn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    """Monta pipeline de preprocessamento para dados tabulares mistos."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", _make_one_hot_encoder(), categorical_features),
        ],
        remainder="drop",
    )


def prepare_dataset(
    path: str | Path | None = None,
    include_duration: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Carrega, limpa, padroniza e divide o dataset em uma unica chamada."""
    raw = load_data(path)
    cleaned = clean_data(raw)
    engineered = feature_engineering(cleaned)
    return split_data(
        engineered,
        include_duration=include_duration,
        test_size=test_size,
        random_state=random_state,
    )
