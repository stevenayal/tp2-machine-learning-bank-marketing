# Datos del proyecto

## Dataset utilizado

Este proyecto utiliza el **Bank Marketing Dataset**, correspondiente a campañas de marketing telefónico directo de una institución bancaria portuguesa.

## Por qué el dataset no está incluido

El archivo del dataset **no se incluye directamente** en este repositorio para evitar problemas de:

- Licencia de uso y redistribución.
- Tamaño del archivo dentro del repositorio.
- Distribución no autorizada de datos de terceros.

El dataset debe descargarse desde una fuente confiable (por ejemplo, el repositorio UCI Machine Learning) y colocarse manualmente siguiendo las instrucciones a continuación.

## Dónde colocar el archivo

El archivo debe ubicarse dentro de:

```text
data/raw/
```

## Nombre recomendado del archivo

```text
bank-full.csv
```

## Separador esperado

```text
;
```

## Codificación sugerida

```text
utf-8
```

## Ejemplo de carga

```python
import pandas as pd

df = pd.read_csv("data/raw/bank-full.csv", sep=";")
```

## Cambiar la ruta del archivo desde el notebook

Si el archivo tiene otro nombre o se encuentra en otra ubicación, se puede modificar la variable `RUTA_DATASET` definida en la sección "Configuración de rutas" del notebook `notebooks/trabajo_practico_ml.ipynb`. Por ejemplo:

```python
RUTA_DATASET = "../data/raw/bank-full.csv"
```

## Carpeta `processed/`

La carpeta `data/processed/` está reservada para guardar, de forma opcional, versiones intermedias o transformadas del dataset generadas durante el análisis. No se versiona su contenido (excepto el archivo `.gitkeep`).
