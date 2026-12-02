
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
SEGURIDAD_MINIMA_DESCRIPCION = 0.30   # bajo este valor, la app no afirma qué es la imagen: solo sugiere lo más parecido

st.set_page_config(page_title="Clasificador de aros", page_icon="💍")
st.title("Clasificador de aros: oro, plata o bisutería")
st.write("Sube una foto de un aro. Primero se verifica que la foto sea de un aro; luego el modelo "
         "(MobileNetV2 del NB04, exportado a ONNX en el NB07) estima si es de oro, de plata o artificial.")
st.info("Funciona mejor con fotos tipo catálogo: el aro sobre un fondo blanco o claro.")


@st.cache_resource
def cargar_modelos():
    clasificador = ort.InferenceSession(str(BASE_DIR / "modelo_cnn.onnx"), providers=["CPUExecutionProvider"])
    detector = ort.InferenceSession(str(BASE_DIR / "detector_objetos.onnx"), providers=["CPUExecutionProvider"])
    return clasificador, detector


@st.cache_data
def cargar_metadatos():
    with open(BASE_DIR / "class_names.json", encoding="utf-8") as archivo:
        clases = json.load(archivo)
    with open(BASE_DIR / "model_contract.json", encoding="utf-8") as archivo:
        contrato = json.load(archivo)
    with open(BASE_DIR / "detector_contract.json", encoding="utf-8") as archivo:
        contrato_detector = json.load(archivo)
    if clases != CLASES_ESPERADAS or contrato["clases"] != clases:
        raise ValueError("El orden de clases no coincide con el NB04/NB07.")
    if contrato["input_shape"] != [1, 224, 224, 3]:
        raise ValueError("El tamaño de entrada debe ser 224 x 224 RGB.")
    if "parametros_estandarizacion" not in contrato:
        raise ValueError("Faltan los parámetros de la estandarización del NB03 en el contrato.")
    if len(contrato_detector["etiquetas_imagenet"]) != 1000 or not contrato_detector["clases_aro_imagenet"]:
        raise ValueError("La configuración del detector está incompleta.")
    if len(contrato_detector.get("etiquetas_es", contrato_detector["etiquetas_imagenet"])) != 1000:
        raise ValueError("La configuración del detector está incompleta.")
    return clases, contrato, contrato_detector


try:
    session, sesion_detector = cargar_modelos()
    class_names, contrato, contrato_detector = cargar_metadatos()
    entrada_info = session.get_inputs()[0]
    salida_info = session.get_outputs()[0]
    if list(entrada_info.shape[1:]) != [224, 224, 3] or salida_info.shape[-1] != 3:
        raise ValueError("La forma del modelo ONNX es incompatible con el contrato.")
    if sesion_detector.get_outputs()[0].shape[-1] != 1000:
        raise ValueError("El detector debe entregar 1000 probabilidades (ImageNet).")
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

# Grupos aproximados de las 1000 categorías de ImageNet (por rango de índice), para explicar en español qué parece la foto
GRUPOS_IMAGENET = [((0, 6), "pez"), ((7, 24), "ave"), ((25, 32), "anfibio"), ((33, 68), "reptil"),
                   ((69, 79), "arácnido o artrópodo"), ((80, 100), "ave"), ((101, 106), "mamífero"),
                   ((107, 126), "animal marino o invertebrado"), ((127, 146), "ave"), ((147, 150), "mamífero marino"),
                   ((151, 268), "perro"), ((269, 280), "lobo, zorro u otro cánido"), ((281, 285), "gato"),
                   ((286, 293), "felino salvaje"), ((294, 297), "oso"), ((298, 299), "mamífero"),
                   ((300, 326), "insecto"), ((327, 329), "animal marino"), ((330, 388), "mamífero"),
                   ((389, 397), "pez"), ((923, 969), "comida o bebida"), ((970, 980), "paisaje"),
                   ((981, 983), "persona"), ((984, 998), "planta u hongo")]


def grupo_imagenet(indice):
    for (inicio, fin), nombre in GRUPOS_IMAGENET:
        if inicio <= indice <= fin:
            return nombre
    return "objeto"


def preparar_para_detector(img):
    """Foto completa (sin recortar) -> cuadrada con relleno blanco -> 224 x 224 -> tensor float32 0-255."""
    img = img.convert("RGBA")
    fondo = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(fondo, img).convert("RGB")
    lado = max(img.size)
    cuadrada = Image.new("RGB", (lado, lado), (255, 255, 255))
    cuadrada.paste(img, ((lado - img.width) // 2, (lado - img.height) // 2))
    return np.asarray(cuadrada.resize((224, 224), Image.BICUBIC), dtype=np.float32)[None, ...]


def analizar_contenido(probs_imagenet, clases_aro, umbral, etiquetas):
    """A partir de las 1000 probabilidades de ImageNet: (¿es aro?, puntaje, 3 categorías más probables)."""
    puntaje = float(np.asarray(probs_imagenet)[clases_aro].sum())
    mejores = np.argsort(probs_imagenet)[::-1][:3]
    top3 = [(etiquetas[i].replace("_", " "), grupo_imagenet(int(i)), float(probs_imagenet[i]), int(i)) for i in mejores]
    return puntaje >= umbral, puntaje, top3

# ---- Fin del código compartido con el NB08 ----


def predecir(imagen):
    preparada = estandarizar_imagen(imagen, P)
    x = a_tensor(preparada)   # píxeles 0-255: el modelo normaliza internamente
    probs = session.run([salida_info.name], {entrada_info.name: x})[0][0]
    indice = int(np.argmax(probs))
    return indice, float(probs[indice]), probs, preparada


def revisar_contenido(imagen):
    x = preparar_para_detector(imagen)
    probs = sesion_detector.run(None, {sesion_detector.get_inputs()[0].name: x})[0][0]
    return analizar_contenido(probs, contrato_detector["clases_aro_imagenet"],
                              contrato_detector["umbral"],
                              contrato_detector.get("etiquetas_es", contrato_detector["etiquetas_imagenet"]))


def mostrar_clasificacion(imagen):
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
    tabla = pd.DataFrame({"Clase": [NOMBRES_VISIBLES[c] for c in class_names], "Probabilidad": probabilidades})
    st.subheader("Probabilidades por clase")
    st.dataframe(tabla.sort_values("Probabilidad", ascending=False), hide_index=True)
    st.bar_chart(tabla.set_index("Clase")["Probabilidad"])
    st.caption("La confianza no garantiza que la predicción sea correcta. Una foto no permite confirmar "
               "el metal real: el modelo reconoce rasgos visuales (color, acabado, estilo), "
               "no la composición del aro.")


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
    forzar = st.checkbox("Es un aro: clasificar aunque el detector diga que no parece un aro")

    if st.button("Clasificar", type="primary"):
        es_aro, puntaje, top3 = revisar_contenido(imagen)
        nombre, grupo, prob, _ = top3[0]
        if es_aro:
            st.success(f"Se detectó un aro o una joya (puntaje del detector: {puntaje:.0%}).")
            mostrar_clasificacion(imagen)
        else:
            st.error("No parece un aro.")
            if prob >= SEGURIDAD_MINIMA_DESCRIPCION:
                st.write(f"**La imagen parece:** {nombre} ({grupo}), {prob:.0%} de probabilidad.")
            else:
                st.write(f"**No estoy seguro de qué es.** Lo más parecido que conozco es: {nombre} ({grupo}), "
                         f"con solo {prob:.0%} de probabilidad.")
            st.dataframe(pd.DataFrame({"Categoría": [t[0] for t in top3],
                                       "Tipo": [t[1] for t in top3],
                                       "Probabilidad": [f"{t[2]:.1%}" for t in top3],
                                       "Nombre original (ImageNet)": [contrato_detector["etiquetas_imagenet"][t[3]].replace("_", " ")
                                                                      for t in top3]}), hide_index=True)
            st.caption("El detector es un MobileNetV2 general entrenado con ImageNet (1000 categorías). "
                       "Si de verdad es un aro, marca la casilla de arriba y vuelve a pulsar Clasificar.")
            if forzar:
                st.warning("Clasificación forzada: el detector no reconoció un aro; interpreta el resultado con cautela.")
                mostrar_clasificacion(imagen)
