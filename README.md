
# Clasificador de pastelería con redes neuronales

Proyecto de Inteligencia Artificial II (UNCuyo). Clasifica la foto de un postre en
tarta, torta, cupcake, dona o macaron, usando 5 clases de Food-101.

## Resultados (test, 1250 imágenes)
| Modelo | Accuracy |
|---|---|
| CNN desde cero | 43,4% |
| MobileNetV2 + fine-tuning | 87,8% |
| Vision Transformer (base congelada, extensión) | 96,7% |

## Contenido
- `informe.md`: informe completo, con la extensión del Vision Transformer.
- `FinalIA2.ipynb`: CNN desde cero, MobileNetV2 y fine-tuning.
- `VisionTransformer.ipynb`: extensión con ViT (se ejecuta en Colab con GPU).
- `app.py`, `modelo_pasteleria.keras`, `clases.json`: aplicación (usa MobileNetV2).

## Cómo ejecutar la aplicación
1. Clonar el repositorio y crear un entorno virtual (probado con Python 3.12).
2. `pip install -r requirements.txt`
3. `python app.py` y abrir http://127.0.0.1:7860

Los pesos del ViT no se incluyen por su tamaño; el notebook los reentrena en pocos minutos.
Los resultados pueden variar levemente al reentrenar.

