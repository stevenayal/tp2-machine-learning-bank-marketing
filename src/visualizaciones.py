"""
Funciones de visualización reutilizables para el análisis exploratorio
y la evaluación de los modelos.

Todas las funciones reciben los datos que necesitan como parámetros
(no dependen de variables globales) y permiten guardar opcionalmente
la imagen generada.
"""

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix


def _guardar_figura(fig: plt.Figure, ruta_guardado: Optional[str]) -> None:
    """Guarda la figura en la ruta indicada, creando la carpeta si no existe."""
    if ruta_guardado is not None:
        carpeta = os.path.dirname(ruta_guardado)
        if carpeta and not os.path.exists(carpeta):
            os.makedirs(carpeta, exist_ok=True)
        fig.savefig(ruta_guardado, bbox_inches="tight", dpi=150)


def graficar_distribucion_objetivo(
    y: pd.Series, ruta_guardado: Optional[str] = None
) -> None:
    """
    Grafica la distribución (conteo) de la variable objetivo.

    Parámetros
    ----------
    y : pd.Series
        Variable objetivo (valores binarios 0/1).
    ruta_guardado : str, opcional
        Ruta donde guardar la imagen generada.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    conteo = y.value_counts().sort_index()
    etiquetas = ["No acepta", "Acepta"]
    ax.bar(etiquetas, conteo.values, color=["#4C72B0", "#DD8452"])
    ax.set_title("Distribución de la variable objetivo")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Cantidad de clientes")
    for i, valor in enumerate(conteo.values):
        ax.text(i, valor, str(valor), ha="center", va="bottom")

    _guardar_figura(fig, ruta_guardado)
    plt.show()


def graficar_matriz_confusion(
    y_real, y_pred, ruta_guardado: Optional[str] = None
) -> None:
    """
    Grafica la matriz de confusión con etiquetas "No acepta" / "Acepta".

    Parámetros
    ----------
    y_real : array-like
        Valores reales de la variable objetivo.
    y_pred : array-like
        Valores predichos por el modelo.
    ruta_guardado : str, opcional
        Ruta donde guardar la imagen generada.
    """
    matriz = confusion_matrix(y_real, y_pred)
    etiquetas = ["No acepta", "Acepta"]

    fig, ax = plt.subplots(figsize=(5, 5))
    display = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=etiquetas)
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión")

    _guardar_figura(fig, ruta_guardado)
    plt.show()


def graficar_curva_roc(modelo, X_test, y_test, ruta_guardado: Optional[str] = None) -> None:
    """
    Grafica la curva ROC del modelo sobre el conjunto de prueba.

    Parámetros
    ----------
    modelo : estimator
        Modelo (o pipeline) entrenado, con método predict_proba.
    X_test : pd.DataFrame
        Variables predictoras del conjunto de prueba.
    y_test : pd.Series
        Variable objetivo del conjunto de prueba.
    ruta_guardado : str, opcional
        Ruta donde guardar la imagen generada.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    RocCurveDisplay.from_estimator(modelo, X_test, y_test, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Modelo aleatorio")
    ax.set_title("Curva ROC")
    ax.legend()

    _guardar_figura(fig, ruta_guardado)
    plt.show()


def graficar_comparacion_metricas(
    tabla_metricas: pd.DataFrame, ruta_guardado: Optional[str] = None
) -> None:
    """
    Grafica una comparación de métricas entre modelos mediante un gráfico de barras.

    Parámetros
    ----------
    tabla_metricas : pd.DataFrame
        Tabla con los modelos como filas y las métricas como columnas
        (por ejemplo, la generada por `crear_tabla_metricas`).
    ruta_guardado : str, opcional
        Ruta donde guardar la imagen generada.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    tabla_metricas.plot(kind="bar", ax=ax)
    ax.set_title("Comparación de métricas entre modelos")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Valor de la métrica")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)

    _guardar_figura(fig, ruta_guardado)
    plt.show()


def graficar_importancia_variables(
    nombres_variables,
    valores_importancia,
    titulo: str = "Importancia de variables",
    top_n: int = 15,
    ruta_guardado: Optional[str] = None,
) -> None:
    """
    Grafica las variables más influyentes según sus valores de importancia
    (coeficientes de regresión logística o importancias de árbol de decisión).

    Parámetros
    ----------
    nombres_variables : array-like
        Nombres de las variables (luego de la transformación/codificación).
    valores_importancia : array-like
        Valores de importancia o coeficientes asociados a cada variable.
    titulo : str, opcional
        Título del gráfico.
    top_n : int, opcional
        Cantidad máxima de variables a mostrar, ordenadas por magnitud.
    ruta_guardado : str, opcional
        Ruta donde guardar la imagen generada.
    """
    df_importancia = pd.DataFrame(
        {"variable": nombres_variables, "importancia": valores_importancia}
    )
    df_importancia["importancia_absoluta"] = df_importancia["importancia"].abs()
    df_importancia = df_importancia.sort_values(
        "importancia_absoluta", ascending=False
    ).head(top_n)

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    sns.barplot(
        data=df_importancia.sort_values("importancia"),
        x="importancia",
        y="variable",
        ax=ax,
        palette="viridis",
    )
    ax.set_title(titulo)
    ax.set_xlabel("Importancia / Coeficiente")
    ax.set_ylabel("Variable")

    _guardar_figura(fig, ruta_guardado)
    plt.show()
