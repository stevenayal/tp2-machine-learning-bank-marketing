"""
Pruebas unitarias básicas para las funciones del módulo src/carga_datos.py.

Se utilizan archivos temporales de Pytest (fixture `tmp_path`) para no
depender del dataset real del proyecto.
"""

import pandas as pd
import pytest

from src.carga_datos import cargar_dataset, validar_dataset


def _crear_csv_temporal(tmp_path, nombre_archivo="dataset_temporal.csv"):
    """Crea un CSV temporal válido con separador ';' y devuelve su ruta."""
    contenido = (
        "age;job;marital;education;y\n"
        "30;admin.;married;secondary;no\n"
        "45;technician;single;tertiary;yes\n"
        "35;blue-collar;married;primary;no\n"
    )
    ruta_archivo = tmp_path / nombre_archivo
    ruta_archivo.write_text(contenido, encoding="utf-8")
    return str(ruta_archivo)


def test_cargar_dataset_csv_valido(tmp_path):
    """Debe cargar correctamente un CSV temporal válido."""
    ruta_archivo = _crear_csv_temporal(tmp_path)

    df = cargar_dataset(ruta_archivo, separador=";")

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "y" in df.columns
    assert df.shape[0] == 3


def test_cargar_dataset_archivo_inexistente(tmp_path):
    """Debe lanzar FileNotFoundError si el archivo no existe."""
    ruta_inexistente = str(tmp_path / "archivo_que_no_existe.csv")

    with pytest.raises(FileNotFoundError):
        cargar_dataset(ruta_inexistente)


def test_cargar_dataset_dataframe_vacio(tmp_path):
    """Debe lanzar ValueError si el archivo existe pero está vacío (solo encabezado)."""
    ruta_archivo = tmp_path / "dataset_vacio.csv"
    ruta_archivo.write_text("age;job;marital;education;y\n", encoding="utf-8")

    with pytest.raises(ValueError):
        cargar_dataset(str(ruta_archivo), separador=";")


def test_validar_dataset_sin_columna_objetivo():
    """Debe lanzar ValueError si el DataFrame no contiene la columna objetivo."""
    df_sin_objetivo = pd.DataFrame({"age": [30, 45], "job": ["admin.", "technician"]})

    with pytest.raises(ValueError):
        validar_dataset(df_sin_objetivo, columna_objetivo="y")


def test_validar_dataset_dataframe_valido_no_lanza_error():
    """No debe lanzar ninguna excepción si el DataFrame es válido."""
    df_valido = pd.DataFrame({"age": [30, 45], "y": ["no", "yes"]})

    validar_dataset(df_valido, columna_objetivo="y")


def test_cargar_dataset_retorna_dataframe(tmp_path):
    """La función cargar_dataset debe retornar siempre un objeto pd.DataFrame."""
    ruta_archivo = _crear_csv_temporal(tmp_path)

    resultado = cargar_dataset(ruta_archivo, separador=";")

    assert isinstance(resultado, pd.DataFrame)
