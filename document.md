# Documentacion de los modelos

Este proyecto contiene dos scripts de Python preparados para ejecutarse tanto en Google Colab como de forma local desde la terminal. Ambos leen una base Excel, limpian el texto de la columna `Objetivo de su solicitud`, entrenan un modelo de clasificacion y muestran reportes para el 15% de prueba y el 85% de entrenamiento.

## Archivos principales

### `colab_model_texto_materia.py`

Este archivo entrena un modelo usando solo el texto de la solicitud para predecir la materia del ticket.

Entrada esperada:

- `ticket`
- La columna de materia, que puede venir como `Materia del ticket` o con un espacio final en el nombre.
- `Objetivo de su solicitud`

Archivo Excel usado localmente en esta maquina:

```python
RUTA_EXCEL_LOCAL = "/Users/Centauro/Downloads/01. Información matería y objetivo (1).xlsx"
```

Proceso principal:

1. Carga el Excel.
2. Renombra las columnas a nombres internos simples: `ticket`, `materia`, `texto`.
3. Elimina filas sin `materia` o sin `texto`.
4. Limpia el texto: minusculas, elimina correos, telefonos, signos y espacios extra.
5. Deja solo materias con al menos 20 casos.
6. Divide la muestra en 85% entrenamiento y 15% prueba.
7. Convierte el texto en variables numericas usando `TfidfVectorizer`.
8. Entrena un clasificador `SGDClassifier`.
9. Imprime `accuracy` y `classification_report` para prueba y entrenamiento.

### `colab_model_texto_submateria_materia.py`

Este archivo entrena un modelo usando el texto de la solicitud y la submateria para predecir la materia del ticket.

Entrada esperada:

- `ticket`
- La columna de materia, que puede venir como `Materia del ticket` o con un espacio final en el nombre.
- `Submateria`
- `Objetivo de su solicitud`

Archivo Excel usado localmente en esta maquina:

```python
RUTA_EXCEL_LOCAL = "/Users/Centauro/Downloads/Información matería, submateria y objetivo.xlsx"
```

Proceso principal:

1. Carga el Excel.
2. Renombra las columnas a nombres internos simples: `ticket`, `materia`, `submateria`, `texto`.
3. Elimina filas sin `materia` o sin `texto`.
4. Rellena submaterias vacias con `SIN_SUBMATERIA`.
5. Limpia el texto: minusculas, elimina correos, telefonos, signos y espacios extra.
6. Deja solo materias con al menos 20 casos.
7. Divide la muestra en 85% entrenamiento y 15% prueba.
8. Convierte el texto con `TfidfVectorizer`.
9. Convierte la submateria con `OneHotEncoder`.
10. Entrena un clasificador `SGDClassifier`.
11. Imprime `accuracy` y `classification_report` para prueba y entrenamiento.

## Como ejecutar localmente

Desde la carpeta del proyecto:

```bash
cd /Users/Centauro/playground
```

Ejecutar el modelo solo con texto:

```bash
.venv-colab-model/bin/python colab_model_texto_materia.py
```

Ejecutar el modelo con texto y submateria:

```bash
.venv-colab-model/bin/python colab_model_texto_submateria_materia.py
```

## Importante sobre la ruta del Excel

La ruta `/Users/Centauro/Downloads/...` funciona en esta maquina porque el usuario local se llama `Centauro` y los archivos estan en la carpeta `Downloads`.

En otra computadora o con otro usuario, esa ruta debe cambiarse. Por ejemplo:

```python
RUTA_EXCEL_LOCAL = "/Users/OtroUsuario/Downloads/nombre_del_archivo.xlsx"
```

En Windows podria verse asi:

```python
RUTA_EXCEL_LOCAL = "C:/Users/OtroUsuario/Downloads/nombre_del_archivo.xlsx"
```

La variable que se debe cambiar en cada script es:

```python
RUTA_EXCEL_LOCAL
```

Esta es la mejor forma de dejar la ruta configurable, porque evita buscar la ruta dentro del codigo y permite que cada persona ajuste solo una linea.

## Como usar en Google Colab

En Colab no es necesario usar la ruta local `RUTA_EXCEL_LOCAL`, porque el codigo intenta primero abrir un selector de archivos con:

```python
files.upload()
```

Pasos:

1. Abrir Google Colab.
2. Crear un notebook nuevo.
3. Copiar el contenido del script que se quiere ejecutar.
4. Presionar Play.
5. Cuando aparezca el boton de carga, adjuntar el Excel correcto.
6. Esperar los resultados.

El bloque `RESULTADOS SOBRE EL 15% DE PRUEBA` corresponde a la muestra de prueba. El bloque `RESULTADOS SOBRE EL 85% DE ENTRENAMIENTO` corresponde a la muestra usada para entrenar el modelo.
