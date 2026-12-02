
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
CLASES_ESPERADAS = ["artificial", "oro", "plata"]
NOMBRES_VISIBLES = {"artificial": "Artificial (bisutería)", "oro": "Oro", "plata": "Plata"}

st.set_page_config(page_title="Clasificador de aros", page_icon="💍")
st.title("Clasificador de aros: oro, plata o bisutería")
st.write("Sube una foto de un aro y el modelo (MobileNetV2 del NB04, exportado a ONNX en el NB07) "
         "estimará si es de oro, de plata o artificial.")
st.info("Funciona mejor con fotos tipo catálogo: el aro sobre un fondo blanco o claro.")


@st.cache_resource
def cargar_modelo():
    return ort.InferenceSession(str(BASE_DIR / "modelo_cnn.onnx"), providers=["CPUExecutionProvider"])


@st.cache_data
def cargar_metadatos():
    with open(BASE_DIR / "class_names.json", encoding="utf-8") as archivo:
        clases = json.load(archivo)
    with open(BASE_DIR / "model_contract.json", encoding="utf-8") as archivo:
        contrato = json.load(archivo)
    if clases != CLASES_ESPERADAS or contrato["clases"] != clases:
        raise ValueError("El orden de clases no coincide con el NB04/NB07.")
    if contrato["input_shape"] != [1, 224, 224, 3]:
        raise ValueError("El tamaño de entrada debe ser 224 x 224 RGB.")
    if "parametros_estandarizacion" not in contrato:
        raise ValueError("Faltan los parámetros de la estandarización del NB03 en el contrato.")
    return clases, contrato


try:
    session = cargar_modelo()
    class_names, contrato = cargar_metadatos()
    entrada_info = session.get_inputs()[0]
    salida_info = session.get_outputs()[0]
    if list(entrada_info.shape[1:]) != [224, 224, 3] or salida_info.shape[-1] != 3:
        raise ValueError("La forma del modelo ONNX es incompatible con el contrato.")
except Exception as exc:
    st.error(f"No se pudo cargar el modelo o sus metadatos: {exc}")
    st.stop()

P = contrato["parametros_estandarizacion"]

# ---- Preprocesamiento: copiado de CODIGO_PREPROCESAMIENTO del NB08 (idéntico al NB03 y al NB07) ----

def estandarizar_imagen(img, P):
    """Estandarización del NB03: imagen PIL -> imagen RGB de P["tamano_final"] x P["tamano_final"]."""
    img = img.convert("RGBA")
    fondo = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(fondo, img).convert("RGB")
    arr = np.asarray(img)
    mascara = (arr < P["umbral_fondo"]).any(axis=2)
    if mascara.any():
        filas = np.where(mascara.any(axis=1))[0]
        cols = np.where(mascara.any(axis=0))[0]
        y0, y1, x0, x1 = filas[0], filas[-1] + 1, cols[0], cols[-1] + 1
        m = int(P["margen"] * max(y1 - y0, x1 - x0))
        img = img.crop((max(0, x0 - m), max(0, y0 - m), min(img.width, x1 + m), min(img.height, y1 + m)))
    lado = max(img.size)
    cuadrada = Image.new("RGB", (lado, lado), (255, 255, 255))
    cuadrada.paste(img, ((lado - img.width) // 2, (lado - img.height) // 2))
    cuadrada = cuadrada.resize((P["resolucion_comun"],) * 2, Image.LANCZOS)
    return cuadrada.resize((P["tamano_final"],) * 2, Image.BICUBIC)


def a_tensor(img_estandarizada):
    """Imagen RGB 224 x 224 -> tensor float32 (1, 224, 224, 3) con píxeles 0-255 (NO se divide por 255)."""
    return np.asarray(img_estandarizada.convert("RGB"), dtype=np.float32)[None, ...]

# ---- Fin del preprocesamiento ----


def predecir(imagen):
    preparada = estandarizar_imagen(imagen, P)
    x = a_tensor(preparada)   # píxeles 0-255: el modelo normaliza internamente
    probs = session.run([salida_info.name], {entrada_info.name: x})[0][0]
    indice = int(np.argmax(probs))
    return indice, float(probs[indice]), probs, preparada


archivo = st.file_uploader("Selecciona una imagen PNG o JPG", type=["png", "jpg", "jpeg"])
if archivo is not None:
    try:
        imagen = Image.open(archivo)
        imagen.load()
        imagen = ImageOps.exif_transpose(imagen)   # corrige la orientación de fotos de celular
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("El archivo no es una imagen válida.")
        st.stop()

    st.image(imagen.convert("RGB"), caption="Imagen seleccionada")

    if st.button("Clasificar", type="primary"):
        indice, confianza, probabilidades, preparada = predecir(imagen)
        col1, col2 = st.columns(2)
        with col1:
            st.image(preparada, caption="Así la ve el modelo (estandarizada, 224 x 224)")
        with col2:
            st.subheader("Resultado")
            st.metric("Clase predicha", NOMBRES_VISIBLES[class_names[indice]])
            st.write(f"**Confianza:** {confianza:.2%}")
            if confianza < 0.60:
                st.warning("Confianza inferior al 60 %: interpreta el resultado con cautela.")
        tabla = pd.DataFrame({"Clase": [NOMBRES_VISIBLES[c] for c in class_names],
                              "Probabilidad": probabilidades})
        st.subheader("Probabilidades por clase")
        st.dataframe(tabla.sort_values("Probabilidad", ascending=False), hide_index=True)
        st.bar_chart(tabla.set_index("Clase")["Probabilidad"])
        st.caption("La confianza no garantiza que la predicción sea correcta. Una foto no permite confirmar "
                   "el metal real: el modelo reconoce rasgos visuales (color, acabado, estilo), "
                   "no la composición del aro.")
