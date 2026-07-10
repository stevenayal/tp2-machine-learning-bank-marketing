"""
Funciones para la creación y entrenamiento de los modelos de clasificación:
regresión logística y árbol de decisión.
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


def crear_modelo_regresion_logistica(preprocesador: ColumnTransformer) -> Pipeline:
    """
    Crea un pipeline con el preprocesador y un modelo de regresión logística.

    Parámetros
    ----------
    preprocesador : ColumnTransformer
        Preprocesador ya configurado (escalado + codificación).

    Retorna
    -------
    Pipeline
        Pipeline completo (preprocesamiento + modelo) listo para entrenar.
    """
    modelo = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("modelo", modelo),
        ]
    )

    return pipeline


def crear_modelo_arbol_decision(preprocesador: ColumnTransformer) -> Pipeline:
    """
    Crea un pipeline con el preprocesador y un modelo de árbol de decisión,
    utilizado como comparación opcional frente a la regresión logística.

    Parámetros
    ----------
    preprocesador : ColumnTransformer
        Preprocesador ya configurado (escalado + codificación).

    Retorna
    -------
    Pipeline
        Pipeline completo (preprocesamiento + modelo) listo para entrenar.
    """
    modelo = DecisionTreeClassifier(
        max_depth=4,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("modelo", modelo),
        ]
    )

    return pipeline


def entrenar_modelo(modelo: Pipeline, X_train, y_train) -> Pipeline:
    """
    Entrena el pipeline recibido con los datos de entrenamiento.

    Parámetros
    ----------
    modelo : Pipeline
        Pipeline (preprocesamiento + modelo) a entrenar.
    X_train : pd.DataFrame
        Variables predictoras de entrenamiento.
    y_train : pd.Series
        Variable objetivo de entrenamiento.

    Retorna
    -------
    Pipeline
        Pipeline entrenado.
    """
    modelo.fit(X_train, y_train)
    return modelo
