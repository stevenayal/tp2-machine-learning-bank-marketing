"""
Funciones para la preparación de los datos previa al entrenamiento:
transformación de la variable objetivo, separación de variables predictoras
y construcción del preprocesador.
"""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def transformar_variable_objetivo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma la variable objetivo 'y' de valores 'yes'/'no' a valores binarios.

    1 = acepta la campaña (yes)
    0 = no acepta la campaña (no)

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame original con la columna 'y' en formato texto.

    Retorna
    -------
    pd.DataFrame
        Copia del DataFrame con la columna 'y' transformada a valores binarios (0/1).
    """
    df_transformado = df.copy()
    df_transformado["y"] = df_transformado["y"].map({"yes": 1, "no": 0})
    return df_transformado


def separar_variables(
    df: pd.DataFrame, eliminar_duration: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separa el DataFrame en variables predictoras (X) y variable objetivo (y).

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame con la variable objetivo ya transformada a valores binarios.
    eliminar_duration : bool, opcional
        Si es True, elimina la columna 'duration' de las variables predictoras
        para evitar fuga de información (por defecto True).

    Retorna
    -------
    Tuple[pd.DataFrame, pd.Series]
        Variables predictoras (X) y variable objetivo (y).
    """
    columnas_predictoras = [columna for columna in df.columns if columna != "y"]

    if eliminar_duration and "duration" in columnas_predictoras:
        columnas_predictoras.remove("duration")

    X = df[columnas_predictoras].copy()
    y = df["y"].copy()

    return X, y


def crear_preprocesador(X: pd.DataFrame) -> ColumnTransformer:
    """
    Crea un ColumnTransformer que aplica:
    - StandardScaler a las variables numéricas.
    - OneHotEncoder a las variables categóricas.

    La identificación de columnas numéricas y categóricas se realiza
    automáticamente a partir de los tipos de datos de X.

    Parámetros
    ----------
    X : pd.DataFrame
        Variables predictoras.

    Retorna
    -------
    ColumnTransformer
        Preprocesador listo para ser utilizado dentro de un Pipeline.
    """
    columnas_numericas = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    columnas_categoricas = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocesador = ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), columnas_numericas),
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                columnas_categoricas,
            ),
        ]
    )

    return preprocesador
