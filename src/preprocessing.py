"""Funcoes reutilizaveis de carga, limpeza e preprocessamento."""

from __future__ import annotations

from pathlib import Path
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
    data_path = resolve_data_path(path)
    return pd.read_csv(data_path, sep=None, engine="python")


def resolve_data_path(path: str | Path | None = None) -> Path:
    """Resolve the dataset path from explicit, default, or fallback locations."""
    if path is not None:
        return validate_existing_path(Path(path))
    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    fallback_path = next((candidate for candidate in FALLBACK_DATA_PATHS if candidate.exists()), FALLBACK_DATA_PATHS[0])
    return validate_existing_path(fallback_path)


def validate_existing_path(data_path: Path) -> Path:
    """Validate that a dataset path exists."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset nao encontrado: {data_path}. Esperado: arquivo CSV existente.")
    return data_path


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicados, normaliza textos e preenche valores ausentes."""
    cleaned = normalize_column_names(df)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = normalize_text_values(cleaned)
    cleaned = fill_numeric_medians(cleaned)
    return fill_categorical_modes(cleaned)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names."""
    normalized = df.copy()
    normalized.columns = normalized.columns.astype(str).str.strip()
    return normalized


def normalize_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Strip text columns and standardize empty markers."""
    normalized = df.copy()
    text_columns = normalized.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        normalized[column] = normalized[column].astype("string").str.strip()
        normalized[column] = normalized[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return normalized


def fill_numeric_medians(df: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric columns with medians."""
    filled = df.copy()
    numeric_columns = filled.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        filled[column] = filled[column].fillna(filled[column].median())
    return filled


def fill_categorical_modes(df: pd.DataFrame) -> pd.DataFrame:
    """Fill categorical columns with their mode or unknown."""
    filled = df.copy()
    categorical_columns = filled.select_dtypes(include=["object", "string"]).columns
    for column in categorical_columns:
        if filled[column].isna().any():
            filled[column] = filled[column].fillna(categorical_fill_value(filled[column]))
    return filled


def categorical_fill_value(series: pd.Series) -> str:
    """Return the mode or unknown for a categorical series."""
    mode = series.mode(dropna=True)
    return str(mode.iloc[0]) if not mode.empty else "unknown"


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Padroniza a variavel alvo e preserva as demais variaveis do dataset."""
    engineered = ensure_target_column(normalize_column_names(df))
    engineered[TARGET_COLUMN] = convert_target_values(engineered[TARGET_COLUMN])
    return engineered


def ensure_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the target column exists as y."""
    if TARGET_COLUMN in df.columns:
        return df.copy()
    if "deposit" in df.columns:
        return df.rename(columns={"deposit": TARGET_COLUMN})
    raise ValueError(f"Coluna alvo ausente: {list(df.columns)}. Esperado: coluna 'deposit' ou 'y'.")


def convert_target_values(target: pd.Series) -> pd.Series:
    """Convert numeric or yes/no target values to 0/1."""
    if pd.api.types.is_numeric_dtype(target):
        return convert_numeric_target(target)
    return convert_text_target(target)


def convert_numeric_target(target: pd.Series) -> pd.Series:
    """Validate and convert numeric target values."""
    unique_values = set(pd.Series(target).dropna().astype(int).unique())
    if unique_values.issubset({0, 1}):
        return target.astype(int)
    raise ValueError(f"Alvo numerico invalido: {sorted(unique_values)}. Esperado: apenas 0 e 1.")


def convert_text_target(target: pd.Series) -> pd.Series:
    """Convert yes/no text target values."""
    normalized_target = target.astype("string").str.strip().str.lower()
    target_map = {"no": 0, "yes": 1, "0": 0, "1": 1}
    converted_target = normalized_target.map(target_map)
    if not converted_target.isna().any():
        return converted_target.astype(int)
    invalid_values = sorted(normalized_target[converted_target.isna()].dropna().unique())
    raise ValueError(f"Valores invalidos na coluna alvo: {invalid_values}. Esperado: yes/no ou 1/0.")


def split_data(
    df: pd.DataFrame,
    include_duration: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em treino e teste estratificados."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Coluna alvo ausente: {list(df.columns)}. Esperado: '{TARGET_COLUMN}'.")

    features = split_features(df, include_duration)
    target = df[TARGET_COLUMN].astype(int)
    return train_test_split(features, target, test_size=test_size, random_state=random_state, stratify=target)


def split_features(df: pd.DataFrame, include_duration: bool) -> pd.DataFrame:
    """Return feature columns for train/test split."""
    features = df.drop(columns=[TARGET_COLUMN]).copy()
    if not include_duration and "duration" in features.columns:
        return features.drop(columns=["duration"])
    return features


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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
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
