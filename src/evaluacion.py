"""
Funciones para el cálculo de métricas y la evaluación de los modelos de clasificación.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calcular_metricas(y_real, y_pred, y_proba: Optional[np.ndarray] = None) -> dict:
    """
    Calcula las principales métricas de clasificación.

    Parámetros
    ----------
    y_real : array-like
        Valores reales de la variable objetivo.
    y_pred : array-like
        Valores predichos por el modelo.
    y_proba : array-like, opcional
        Probabilidades estimadas de la clase positiva. Si se provee, se calcula
        también el ROC-AUC.

    Retorna
    -------
    dict
        Diccionario con las métricas: accuracy, precision, recall, f1_score
        y, opcionalmente, roc_auc.
    """
    metricas = {
        "accuracy": accuracy_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "f1_score": f1_score(y_real, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metricas["roc_auc"] = roc_auc_score(y_real, y_proba)

    return metricas


def generar_reporte_clasificacion(y_real, y_pred) -> str:
    """
    Genera el classification report de Scikit-learn como texto.

    Parámetros
    ----------
    y_real : array-like
        Valores reales de la variable objetivo.
    y_pred : array-like
        Valores predichos por el modelo.

    Retorna
    -------
    str
        Reporte de clasificación (precision, recall, f1-score por clase).
    """
    return classification_report(
        y_real, y_pred, target_names=["No acepta", "Acepta"], zero_division=0
    )


def crear_tabla_metricas(resultados: Dict[str, dict]) -> pd.DataFrame:
    """
    Crea una tabla comparativa de métricas a partir de un diccionario de resultados.

    Parámetros
    ----------
    resultados : Dict[str, dict]
        Diccionario donde cada clave es el nombre del modelo y cada valor es
        un diccionario de métricas (como el que retorna `calcular_metricas`).

    Retorna
    -------
    pd.DataFrame
        Tabla con los modelos como filas y las métricas como columnas.
    """
    tabla = pd.DataFrame(resultados).T
    tabla.index.name = "modelo"
    return tabla
