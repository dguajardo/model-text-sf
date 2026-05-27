import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


RUTA_EXCEL_LOCAL = (
    "/Users/Centauro/Downloads/01. Información matería y objetivo (1).xlsx"
)


def limpiar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"\S+@\S+", " ", texto)
    texto = re.sub(r"\+?\d[\d\s\-]{7,}\d", " ", texto)
    texto = re.sub(r"[^a-záéíóúñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def cargar_excel_colab():
    from google.colab import files  # type: ignore

    uploaded = files.upload()
    nombre_archivo = list(uploaded.keys())[0]
    return pd.read_excel(nombre_archivo)


def preparar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={
            "Ticket": "ticket",
            "ticket": "ticket",
            "Materia del ticket ": "materia",
            "Materia del ticket": "materia",
            "Objetivo de su solicitud": "texto",
        }
    )

    df = df[["ticket", "materia", "texto"]]
    df = df.dropna(subset=["materia", "texto"]).copy()
    df["texto_limpio"] = df["texto"].apply(limpiar_texto)

    conteo_materias = df["materia"].value_counts()
    materias_validas = conteo_materias[conteo_materias >= 20].index
    df_modelo = df[df["materia"].isin(materias_validas)].copy()
    return df_modelo


def entrenar_y_reportar(df_modelo: pd.DataFrame) -> None:
    X = df_modelo[["texto_limpio"]]
    y = df_modelo["materia"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    preprocesador = ColumnTransformer(
        transformers=[
            (
                "texto",
                TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2),
                "texto_limpio",
            )
        ]
    )

    modelo = Pipeline(
        [
            ("preprocesador", preprocesador),
            (
                "clasificador",
                SGDClassifier(
                    loss="log_loss",
                    max_iter=1000,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    modelo.fit(X_train, y_train)

    pred_test = modelo.predict(X_test)
    pred_train = modelo.predict(X_train)

    print("====================================")
    print("MODELO: SOLO TEXTO -> MATERIA")
    print("====================================")
    print("\nRESULTADOS SOBRE EL 15% DE PRUEBA")
    print("Accuracy:", round(accuracy_score(y_test, pred_test), 4))
    print("\nReporte de clasificacion:")
    print(classification_report(y_test, pred_test))

    print("\n====================================")
    print("RESULTADOS SOBRE EL 85% DE ENTRENAMIENTO")
    print("====================================")
    print("Accuracy:", round(accuracy_score(y_train, pred_train), 4))
    print("\nReporte de clasificacion:")
    print(classification_report(y_train, pred_train))


if __name__ == "__main__":
    try:
        # Colab path: upload widget.
        df_input = cargar_excel_colab()
    except ModuleNotFoundError:
        # Local path fallback for terminal validation.
        df_input = pd.read_excel(RUTA_EXCEL_LOCAL)

    df_modelo = preparar_dataframe(df_input)
    entrenar_y_reportar(df_modelo)
