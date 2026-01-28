# NutriScan - ns-api-scanner

API Flask que recibe una imagen y devuelve:

- comida estimada (MobileNet v2 via TensorFlow Hub)
- ingredientes detectados (SegFormer food segmentation)
- nutrición estimada por ingrediente (Edamam Nutrition Data API)
- traducción al español (googletrans) con cache

## Endpoint

### POST /identify

Form-data:

- `image` (archivo)

Ejemplo:

```bash
curl -X POST http://localhost:5000/identify -F "image=@/ruta/imagen.jpg"
```
