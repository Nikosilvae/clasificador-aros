# Clasificador de aros: oro, plata o bisutería

Aplicación web con **Streamlit** y **ONNX Runtime** que clasifica fotos de aros
en `artificial` (bisutería), `oro` o `plata`.

## Origen del modelo

- **NB03:** limpieza del dataset (600 fotos de catálogo, 200 por clase) y estandarización de imágenes.
- **NB04:** entrenamiento de MobileNetV2 con transfer learning.
- **NB07:** exportación del modelo original a ONNX.
- **NB08:** aplicación y despliegue.

Rendimiento en el conjunto de test (90 imágenes): accuracy 0,867 y F1 macro 0,867.

## Contrato de inferencia

1. Imagen RGB sobre fondo blanco.
2. Estandarización del NB03: recorte del fondo blanco (umbral 235, margen 6 %),
   imagen cuadrada con relleno blanco, reducción a 64 x 64 y ampliación a 224 x 224.
3. Tensor `float32` de forma (1, 224, 224, 3) con píxeles **de 0 a 255** (no se divide por 255:
   el modelo normaliza internamente).

Orden de las salidas: `artificial`, `oro`, `plata`.

## Archivos

- `app.py`: interfaz, estandarización e inferencia.
- `modelo_cnn.onnx`: MobileNetV2 exportado desde el NB07.
- `class_names.json`: categorías y su orden.
- `model_contract.json`: contrato de entrada y parámetros de estandarización.
- `detector_objetos.onnx`: MobileNetV2 general de ImageNet (1000 categorías) que verifica si la foto es de un aro.
- `detector_contract.json`: categorías de ImageNet asociadas a aros, umbral y nombres de las 1000 categorías.
- `requirements.txt`: bibliotecas de ejecución.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue

Subir estos archivos a un repositorio GitHub y seleccionar `app.py`
como archivo principal en Streamlit Community Cloud.

## Detector "¿es un aro?"

Antes de clasificar, la foto pasa por un MobileNetV2 general (ImageNet). Si no se parece a las categorías
que reciben los aros (calibradas con las fotos de entrenamiento), la app responde "No parece un aro"
e indica qué parece la imagen (por ejemplo, un perro).

## Limitaciones

- La confianza softmax no garantiza exactitud.
- El detector "¿es un aro?" puede equivocarse: algún aro real puede ser rechazado (se puede forzar la clasificación) y un objeto parecido a una joya podría pasar.
- Una foto no permite confirmar el metal real: un aro bañado en oro y uno de oro 14K se ven casi iguales.
- El modelo se entrenó con fotos de catálogo (fondo blanco); fotos con fondos variados pueden clasificarse peor.
