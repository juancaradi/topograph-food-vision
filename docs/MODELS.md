# Registro de expertos y activos

Las rutas de esta tabla son los valores predeterminados. Para usar modelos en otros discos sin copiarlos, consulte [CONFIGURATION.md](CONFIGURATION.md).
| Experto | Ruta local relativa | Fuente / identificación |
|---|---|---|
| SAM 3 | models/sam3/sam3.pt | Meta, https://huggingface.co/facebook/sam3 |
| YOLOE | models/yoloe/yoloe-11s-seg.pt | Ultralytics, https://docs.ultralytics.com/models/yoloe/ |
| YOLOE PF (opcional) | models/yoloe/yoloe-11s-seg-pf.pt | Ultralytics, misma familia |
| MobileCLIP | models/yoloe/mobileclip_blt.ts | Activo auxiliar de Ultralytics |
| Mask2Former | models/mask2former/foodseg103/mask2former/ | https://huggingface.co/mericberktas/foodseg-models (confirmar revisión y licencia) |
| SigLIP 2 | models/siglip2/siglip2-base-patch16-224/ | https://huggingface.co/google/siglip2-base-patch16-224 |
| Qwen 4 | Servidor Ollama externo, qwen4:35b-a3b-q4_K_M | Registrar digest de /api/tags, versión y modelo efectivo; no duplicar 36 GB |

Los nombres y fuentes identifican las dependencias utilizadas. El registro no constituye una autorización de redistribución ni verifica que cada archivo local coincida con la revisión publicada. El importador calcula SHA-256 de los archivos de origen y destino. Si se necesitan otros checkpoints, descargarlos conforme a las instrucciones y licencias de sus proveedores. Mantener los permisos y condiciones de uso originales. No usar una licencia única del proyecto para cubrir pesos o datasets de terceros.

Mask2Former conserva el checkpoint alimentario existente (entrenado sobre FoodSeg103), pero el adaptador no usa su catálogo ni el dataset ni asigna categorías. Restaura la agregación original de logits de máscara y clasificación sin clase nula, mapa por ID, campo continuo 1 − score normalizado del ID 0 y componentes conexas. ID 0 se supone fondo, sin afirmar que su significado esté verificado. Se conservan logits y embeddings. El vocabulario textual de SigLIP se conserva como lista independiente de nombres, derivada del catálogo anterior, no como mapeo de IDs. El modelo Qwen 4 se conserva en el directorio de Ollama que ya existe.
