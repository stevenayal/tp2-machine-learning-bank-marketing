"""
Funciones para la carga y validación inicial del dataset Bank Marketing.
"""

import os
import pandas as pd


def cargar_dataset(ruta_archivo: str, separador: str = ";") -> pd.DataFrame:
    """
    Carga el dataset desde un archivo CSV.

    Parámetros
    ----------
    ruta_archivo : str
        Ruta del archivo CSV a cargar.
    separador : str, opcional
        Separador de columnas utilizado en el archivo (por defecto ";").

    Retorna
    -------
    pd.DataFrame
        DataFrame con los datos cargados.

    Lanza
    -----
    FileNotFoundError
        Si el archivo no existe en la ruta indicada.
    ValueError
        Si el archivo existe pero el DataFrame resultante está vacío.
    """
    if not os.path.exists(ruta_archivo):
        raise FileNotFoundError(
            f"No se encontró el archivo del dataset en la ruta: '{ruta_archivo}'. "
            "Verificá que el archivo exista y que la ruta sea correcta. "
            "Consultá data/README.md para más información."
        )

    df = pd.read_csv(ruta_archivo, sep=separador)

    if df.empty:
        raise ValueError(
            f"El archivo '{ruta_archivo}' se cargó correctamente pero el DataFrame "
            "resultante está vacío."
        )

    return df


def validar_dataset(df: pd.DataFrame, columna_objetivo: str = "y") -> None:
    """
    Valida que el DataFrame cumpla con los requisitos mínimos para el análisis.

    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame a validar.
    columna_objetivo : str, opcional
        Nombre de la columna que representa la variable objetivo (por defecto "y").

    Lanza
    -----
    ValueError
        Si el DataFrame es None, está vacío o no contiene la columna objetivo.
    """
    if df is None:
        raise ValueError("El DataFrame recibido es None. Verificá la carga del dataset.")

    if df.empty:
        raise ValueError("El DataFrame está vacío. Verificá el archivo de origen.")

    if columna_objetivo not in df.columns:
        raise ValueError(
            f"No se encontró la columna objetivo '{columna_objetivo}' en el dataset. "
            f"Columnas disponibles: {list(df.columns)}"
        )
