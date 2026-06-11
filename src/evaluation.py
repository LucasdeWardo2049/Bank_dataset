"""Funcoes de avaliacao e visualizacao para modelos binarios."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from time import perf_counter
from typing import Protocol, cast

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


METRIC_COLUMNS = ["Modelo", "Accuracy", "Precision", "Recall", "F1", "Kappa", "Tempo"]


class PredictEstimator(Protocol):
    """Minimal estimator protocol for class predictions."""

    def predict(self, feature_matrix: object) -> object:
        """Return class predictions."""


class PredictProbaEstimator(PredictEstimator, Protocol):
    """Estimator with predict_proba support."""

    def predict_proba(self, feature_matrix: object) -> np.ndarray:
        """Return class probabilities."""


class DecisionFunctionEstimator(PredictEstimator, Protocol):
    """Estimator with decision_function support."""

    def decision_function(self, feature_matrix: object) -> np.ndarray:
        """Return decision scores."""


def get_prediction_scores(model: object, X: object) -> np.ndarray:
    """Retorna probabilidades/scores para a classe positiva."""
    if hasattr(model, "predict_proba"):
        scores = cast(PredictProbaEstimator, model).predict_proba(X)
        return scores[:, 1]
    if hasattr(model, "decision_function"):
        return cast(DecisionFunctionEstimator, model).decision_function(X)
    predictions = cast(PredictEstimator, model).predict(X)
    return np.asarray(predictions).ravel()


def compute_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_score: Iterable[float],
    model_name: str,
    elapsed_time: float | None = None,
) -> dict[str, float | str]:
    """Calcula metricas padronizadas para classificacao binaria."""
    return {
        "Modelo": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Kappa": cohen_kappa_score(y_true, y_pred),
        "Tempo": float(elapsed_time) if elapsed_time is not None else np.nan,
    }


def evaluate_estimator(model: PredictEstimator, X_test: object, y_test: Iterable[int], model_name: str) -> dict[str, float | str]:
    """Avalia um estimador treinado e mede tempo de inferencia."""
    start = perf_counter()
    y_pred = model.predict(X_test)
    y_score = get_prediction_scores(model, X_test)
    elapsed = perf_counter() - start
    return compute_metrics(y_test, y_pred, y_score, model_name, elapsed)


def plot_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    title: str = "Matriz de Confusao",
    ax: Axes | None = None,
) -> Axes:
    """Plota matriz de confusao para classes no/yes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    matrix = confusion_matrix(y_true, y_pred)
    draw_confusion_heatmap(matrix, ax)
    ax.set_title(title)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    return ax


def draw_confusion_heatmap(matrix: np.ndarray, ax: Axes) -> None:
    """Draw a no/yes confusion matrix heatmap."""
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["no", "yes"],
        yticklabels=["no", "yes"],
        ax=ax,
    )


def plot_roc_curve(
    y_true: Iterable[int],
    y_score: Iterable[float],
    title: str = "Curva ROC",
    ax: Axes | None = None,
) -> Axes:
    """Plota curva ROC."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    fpr, tpr, _ = roc_curve(y_true, y_score)
    score = roc_auc_score(y_true, y_score)
    ax.plot(fpr, tpr, label=f"ROC-AUC = {score:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    return ax


def plot_precision_recall(
    y_true: Iterable[int],
    y_score: Iterable[float],
    title: str = "Curva Precision-Recall",
    ax: Axes | None = None,
) -> Axes:
    """Plota curva Precision-Recall."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)
    ax.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    return ax


def compare_models(results: list[Mapping[str, object]] | pd.DataFrame, sort_by: str = "F1") -> pd.DataFrame:
    """Retorna tabela comparativa ordenada pela metrica escolhida."""
    table = pd.DataFrame(results).copy()
    if sort_by in table.columns:
        table = table.sort_values(sort_by, ascending=False)
    return table.reset_index(drop=True)


def plot_training_history(
    history: dict[str, list[float]],
    title: str = "Historico de Treinamento",
    ax: Axes | None = None,
) -> Axes:
    """Plota curvas de loss de treino e validacao."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    ax.plot(history.get("train_loss", []), label="train loss")
    ax.plot(history.get("val_loss", []), label="validation loss")
    ax.set_title(title)
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Loss")
    ax.legend()
    return ax


def generate_summary_table(
    results: list[Mapping[str, object]] | pd.DataFrame,
    sort_by: str = "F1",
    decimals: int = 4,
) -> pd.DataFrame:
    """Gera tabela final no formato do README."""
    table = compare_models(results, sort_by=sort_by)
    for column in ["Accuracy", "Precision", "Recall", "F1", "Kappa", "Tempo"]:
        if column in table.columns:
            table[column] = table[column].astype(float).round(decimals)
    return table[[column for column in METRIC_COLUMNS if column in table.columns]]
