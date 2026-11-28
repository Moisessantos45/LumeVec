# 🎵 Music Data Vectorizer (API & Local)

Servicio de alto rendimiento para vectorización semántica de metadatos musicales utilizando **FastAPI**, **Sentence Transformers** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) y **Redis**.

---

## 📌 Arquitectura y Versiones

| Característica | Versión API (`main.py`) | Versión Local (`example.py`) |
| :--- | :--- | :--- |
| **Entorno de uso** | Producción (API) | Procesamiento batch / Offline local |
| **Host / Interfaz** | `127.0.0.1` | No aplica (CLI) |
| **Origen de datos** | Body HTTP (`POST` JSON) | Archivo local `lume.json` |
| **Salida de datos** | Response HTTP JSON en memoria | Archivo local `vectores_export.json` |
| **Acceso a disco** | Cero acceso a disco | Lectura y escritura en disco |
| **Control de tasa** | Token Bucket con Redis + Lua | No aplica |
| **Límite por petición**| Máx. 250 canciones por request | Ilimitado |

---

## 🛡️ Seguridad y Optimización

- **Control de Tasa (Token Bucket con Redis):** Script atómico en Lua para control de ráfagas (`RATE_LIMIT_CAPACITY`) y recarga continua (`RATE_LIMIT_REFILL_RATE`).
- **Restricción de Métodos:** Solo se admite `POST` (y `OPTIONS` para CORS preflight). `GET` habilitado únicamente para `/health`.
- **Cabeceras de Seguridad:** Inyección de cabeceras estrictas (`CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Strict-Transport-Security`, etc.).
- **Optimización CPU:** PyTorch ajustado para 4 vCPUs AMD EPYC (`torch.set_num_threads(4)`).
- **Serialización en Rust:** Respuestas generadas con `orjson` y compresión `GZip`.
- **Validación Estricta:** Esquemas Pydantic con sanitización Unicode NFC y rechazo de campos no autorizados.

---

## 🚀 Instalación y Puesta en Marcha

### 1. Sincronizar dependencias con `uv`
```bash
uv sync
```

### 2. Ejecutar Versión Local:
```bash
uv run python example.py
```

### 3. Iniciar la API:
```bash
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```
O directamente con python:
```bash
uv run python main.py
```

---

## 🔧 Diagnóstico y Resolución de Problemas

Si al iniciar la API obtienes un error del tipo `ModuleNotFoundError` o el servidor no levanta, sigue estas comprobaciones:

### 1. Comprobación rápida de dependencias
Ejecuta el siguiente comando para verificar qué paquetes están instalados en el entorno:
```bash
uv run python -c "
for pkg in ['fastapi', 'uvicorn', 'orjson', 'redis', 'torch', 'sentence_transformers', 'pydantic']:
    try:
        __import__(pkg)
        print(f'✅ {pkg}')
    except Exception as e:
        print(f'❌ {pkg}: {e}')
"
```

### 2. Si faltan `torch` o `sentence_transformers`
En servidores sin GPU dedicada (CPU-only), instala la versión ligera de PyTorch para CPU (pesa ~180 MB frente a los 3 GB de CUDA) y el paquete de Sentence Transformers:
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install sentence-transformers
```

### 3. Si falta `redis` o `orjson`
Instálalos directamente con:
```bash
uv add orjson redis
```

### 4. Verificar importación limpia del módulo
Antes de iniciar con Uvicorn o un gestor de procesos, comprueba que `main.py` cargue sin excepciones:
```bash
uv run python -c "import main; print('✅ Módulo main cargado correctamente')"
```

### 5. Verificar que Redis esté en ejecución
El Rate Limiter requiere Redis para almacenar tokens de forma atómica:
```bash
sudo systemctl status redis
# Si está detenido:
sudo systemctl start redis
```

---

## 📡 Endpoints de la API

### `POST /api/v1/vectors` (o `POST /vectors`)

#### Ejemplo con `curl`:
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/vectors" \
     -H "Content-Type: application/json" \
     -d '[
       {
         "id": "song_01",
         "titulo": "Jorge Quintero",
         "artista": "300 Violin Orchestra",
         "album": "Violin orchestra",
         "genero": "Intro"
       }
     ]'
```

#### Respuesta:
```json
{
  "version": 1,
  "modelo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "dimension": 384,
  "dtype": "float32",
  "byte_order": "little",
  "normalizado": true,
  "total_items": 1,
  "items": [
    {
      "id": "song_01",
      "vector_b64": "vWpMP7+7qL9A/D6/..."
    }
  ]
}
```

### `GET /health`

```bash
curl -X GET "http://127.0.0.1:8000/health"
```
Respuesta:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "redis_connected": true,
  "timestamp": 1795843898
}
```
