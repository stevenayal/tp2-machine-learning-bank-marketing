# Trabajo Práctico 2 — Machine Learning: Bank Marketing

## Integrantes

- Ana Duarte
- Steven Ayala
- Juan Ibarra
- Junior Lugo

## Información académica

- **Materia:** Nuevas Tecnologías II
- **Docente:** Andrea Aguilera
- **Universidad:** Universidad Comunera
- **Carrera:** Análisis de Sistemas
- **Fecha de entrega:** 21 de julio de 2026

## Descripción general

Este repositorio contiene el desarrollo del Trabajo Práctico 2 de la materia Nuevas Tecnologías enfocado en Machine Learning. Se trata de un proyecto introductorio de clasificación supervisada, construido con Python, Pandas, Matplotlib, Seaborn y Scikit-learn, sobre el conocido **Bank Marketing Dataset**.

El proyecto está pensado para ser ejecutado principalmente en **Google Colab**, pero también puede ejecutarse localmente mediante un entorno virtual de Python.

## Objetivo del análisis

Construir un modelo de Machine Learning que permita predecir si un cliente aceptará o no una campaña de depósito bancario, a partir de sus datos personales, financieros y de contacto.

## Flujo de Machine Learning aplicado

El proyecto sigue el flujo clásico de un problema de Machine Learning:

1. Comprensión del problema.
2. Obtención del dataset.
3. Exploración de los datos (EDA).
4. Preparación y limpieza.
5. Selección del algoritmo.
6. Entrenamiento.
7. Evaluación.
8. Interpretación de resultados.
9. Conclusiones.

Este flujo permite desarrollar un modelo reproducible siguiendo buenas prácticas en Ciencia de Datos.

## Pregunta de investigación

> ¿Es posible predecir, utilizando datos personales, financieros y de contacto, si un cliente aceptará una campaña de depósito bancario?

## Tipo de problema

**Clasificación supervisada binaria.**

## Dataset utilizado

**Bank Marketing Dataset**, asociado a campañas de marketing telefónico directo de una institución bancaria portuguesa. El dataset **no se incluye** en este repositorio (ver [`data/README.md`](data/README.md) para instrucciones de descarga y colocación manual).

## Variable objetivo

```
y
```

Valores originales: `yes` / `no`.

Se transforma a valores binarios para el modelado:

- `1` = acepta la campaña
- `0` = no acepta la campaña

## Variables predictoras

Entre otras, el dataset incluye variables como:

`age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`.

> **Nota:** la variable `duration` se trata de manera especial por su potencial fuga de información (ver sección correspondiente en el notebook).

## Técnica principal seleccionada

**Regresión Logística**, por su interpretabilidad y por ser un punto de partida adecuado para un trabajo introductorio de clasificación.

Se incluye además una **comparación opcional** con un **Árbol de Decisión** (`DecisionTreeClassifier`, profundidad limitada) a modo de referencia.

## Métricas de evaluación

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Matriz de confusión
- Classification report

## Estructura del repositorio

```text
tp2-machine-learning-bank-marketing/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   ├── README.md
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── notebooks/
│   └── trabajo_practico_ml.ipynb
│
├── src/
│   ├── __init__.py
│   ├── carga_datos.py
│   ├── preparacion_datos.py
│   ├── entrenamiento.py
│   ├── evaluacion.py
│   └── visualizaciones.py
│
├── reports/
│   ├── informe/
│   │   ├── estructura_informe.md
│   │   └── referencias_apa.md
│   └── presentacion/
│       └── estructura_presentacion.md
│
├── images/
│   └── .gitkeep
│
├── models/
│   └── .gitkeep
│
└── tests/
    ├── __init__.py
    └── test_carga_datos.py
```

## Requisitos

- Python 3.10 o superior (recomendado)
- pip
- Acceso a Google Colab (opcional, recomendado) o entorno local con entorno virtual

Las dependencias completas se encuentran en [`requirements.txt`](requirements.txt).

## Instrucciones para ejecutarlo en Google Colab

1. Subir el notebook `notebooks/trabajo_practico_ml.ipynb` a Google Colab, o abrirlo directamente desde GitHub una vez publicado el repositorio.
2. Ejecutar las celdas en orden.
3. Cuando el notebook lo solicite, subir manualmente el archivo `bank-full.csv` mediante el selector de archivos de Colab (`google.colab.files.upload()`).
4. Continuar la ejecución del notebook con normalidad.

## Instrucciones para ejecutarlo localmente

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Ejecutar los tests

```bash
pytest
```

### Abrir Jupyter Notebook

```bash
jupyter notebook
```

## Instrucciones para colocar el dataset

El dataset **no se distribuye** en este repositorio. Debe descargarse desde una fuente confiable (por ejemplo, el repositorio UCI Machine Learning) y colocarse manualmente en:

```text
data/raw/bank-full.csv
```

Ver el detalle completo en [`data/README.md`](data/README.md).

## Flujo general del proyecto

1. Carga del dataset.
2. Exploración inicial de los datos (EDA).
3. Análisis de calidad de datos.
4. Preparación de los datos (transformación de variable objetivo, separación de variables, preprocesamiento).
5. Entrenamiento del modelo de regresión logística.
6. Evaluación del modelo mediante métricas estándar.
7. Comparación opcional con un árbol de decisión.
8. Análisis de importancia de variables.
9. Interpretación práctica de los resultados.
10. Guardado del modelo entrenado.

## Resultados esperados

Se espera obtener un modelo de clasificación capaz de estimar la probabilidad de que un cliente acepte una campaña de depósito bancario, priorizando un escenario realista (sin la variable `duration`) y evaluando su desempeño con métricas orientadas al contexto de negocio, considerando el desbalance de clases propio del dataset.

Los resultados concretos (valores de métricas, gráficos) deben completarse al ejecutar el notebook con el dataset real; **no se incluyen resultados ficticios en este repositorio.**

## Limitaciones

- El dataset es histórico y puede no reflejar el comportamiento actual de los clientes.
- Existe desbalance entre las clases de la variable objetivo.
- Algunas variables categóricas contienen valores `unknown` que representan información no disponible.
- El modelo no permite establecer relaciones causales, solo asociaciones.
- Los resultados pueden variar si se aplican a otras poblaciones o períodos.

## Consideraciones éticas

Este proyecto utiliza datos personales, financieros y de contacto de clientes. Se debe tener en cuenta:

- El uso responsable de datos personales y financieros.
- La necesidad de consentimiento y privacidad en el uso de datos reales.
- El riesgo de sesgos y discriminación por variables como edad, trabajo, educación o situación financiera.
- Que el modelo **no debe reemplazar** la decisión humana, sino apoyarla, y requiere supervisión y revisión periódica.

## Nota sobre el uso de herramientas de inteligencia artificial

Este trabajo fue preparado con ayuda de herramientas de inteligencia artificial para organizar ideas, revisar código y mejorar la redacción. El análisis, la interpretación de resultados y la validación del contenido fueron realizados por los integrantes del grupo.