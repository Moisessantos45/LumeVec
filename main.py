import base64
import gc
import math
import os
import time
import unicodedata
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

import numpy as np
import orjson
import redis.asyncio as aioredis
import torch
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sentence_transformers import SentenceTransformer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipMiddleware

MODELO_NOMBRE = os.getenv(
    "MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

RATE_LIMIT_CAPACITY = float(os.getenv("RATE_LIMIT_CAPACITY", "10.0"))
RATE_LIMIT_REFILL_RATE = float(os.getenv("RATE_LIMIT_REFILL_RATE", "1.0"))

MAX_REQUEST_SIZE_BYTES = int(os.getenv("MAX_REQUEST_SIZE_BYTES", str(2 * 1024 * 1024)))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "250"))
CORS_ORIGINS = [
    origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()
]

TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))


def fast_json_response(content: Any, status_code: int = 200, headers: Optional[Dict[str, str]] = None) -> Response:
    return Response(
        content=orjson.dumps(content),
        status_code=status_code,
        media_type="application/json",
        headers=headers,
    )


LUA_TOKEN_BUCKET_SCRIPT = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local bucket = redis.call("HMGET", key, "tokens", "last_refill")
local tokens = tonumber(bucket[1])
local last_refill = tonumber(bucket[2])

if not tokens then
    tokens = capacity
    last_refill = now
end

local elapsed = math.max(0, now - last_refill)
local new_tokens = math.min(capacity, tokens + (elapsed * refill_rate))
local allowed = 0

if new_tokens >= requested then
    new_tokens = new_tokens - requested
    allowed = 1
end

redis.call("HMSET", key, "tokens", new_tokens, "last_refill", now)
local ttl = math.ceil(capacity / refill_rate)
redis.call("EXPIRE", key, ttl)

return { allowed, tostring(new_tokens) }
"""


def sanitizar_cadena(valor: Optional[str]) -> str:
    if not valor:
        return ""
    texto = unicodedata.normalize("NFC", str(valor))
    texto = "".join(ch for ch in texto if unicodedata.category(ch)[0] != "C" or ch in ("\n", "\t", "\r"))
    return " ".join(texto.split())


class CancionItem(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=128)
    titulo: Optional[str] = Field(default=None, max_length=500)
    artista: Optional[str] = Field(default=None, max_length=500)
    album: Optional[str] = Field(default=None, max_length=500)
    genero: Optional[str] = Field(default=None, max_length=300)
    compositor: Optional[str] = Field(default=None, max_length=500)

    @field_validator("id", mode="before")
    @classmethod
    def validar_id(cls, v: Any) -> str:
        s = sanitizar_cadena(str(v))
        if not s:
            raise ValueError("El campo 'id' no puede estar vacío.")
        return s

    @field_validator("titulo", "artista", "album", "genero", "compositor", mode="before")
    @classmethod
    def sanitizar_campos(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = sanitizar_cadena(str(v))
        return s if s else None


class CancionesContainer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    canciones: List[CancionItem] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class VectorItemResponse(BaseModel):
    id: str
    vector_b64: str


class VectoresExportResponse(BaseModel):
    version: int = 1
    modelo: str
    dimension: int
    dtype: str = "float32"
    byte_order: str = "little"
    normalizado: bool = True
    total_items: int
    items: List[VectorItemResponse]


class HelmetSecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "0"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "accelerometer=(), autoplay=(), camera=(), encrypted-media=(), fullscreen=(), "
            "geolocation=(), gyroscope=(), magnetometer=(), microphone=(), midi=(), payment=(), "
            "sync-xhr=(), usb=()"
        )
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-site"
        response.headers["Server"] = "MusicVec-API"
        return response


class RestrictHTTPMethodsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        method = request.method

        if method == "OPTIONS":
            return await call_next(request)

        if method == "GET" and path in ("/health", "/healthz"):
            return await call_next(request)

        if method != "POST":
            return fast_json_response(
                content={
                    "error": "Method Not Allowed",
                    "detail": f"El método HTTP '{method}' no está permitido. Solo se admite POST."
                },
                status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
                headers={"Allow": "POST, OPTIONS"}
            )

        return await call_next(request)


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                length = int(content_length)
                if length > MAX_REQUEST_SIZE_BYTES:
                    return fast_json_response(
                        content={
                            "error": "Payload Too Large",
                            "detail": f"El tamaño del cuerpo ({length} bytes) excede el límite permitido de {MAX_REQUEST_SIZE_BYTES // 1024} KB."
                        },
                        status_code=413
                    )
            except ValueError:
                return fast_json_response(
                    content={"error": "Bad Request", "detail": "Cabecera Content-Length inválida."},
                    status_code=status.HTTP_400_BAD_REQUEST
                )

        return await call_next(request)


class TokenBucketRateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" or request.url.path in ("/health", "/healthz"):
            return await call_next(request)

        redis_client: Optional[aioredis.Redis] = getattr(request.app.state, "redis", None)
        lua_sha: Optional[str] = getattr(request.app.state, "rate_limit_sha", None)

        if not redis_client or not lua_sha:
            return await call_next(request)

        client_ip = (
            request.headers.get("x-real-ip")
            or (request.headers.get("x-forwarded-for").split(",")[0].strip() if request.headers.get("x-forwarded-for") else None)
            or (request.client.host if request.client else "127.0.0.1")
        )

        redis_key = f"rate_limit:music_vec:{client_ip}"
        now_ts = time.time()

        try:
            res = await redis_client.evalsha(
                lua_sha,
                1,
                redis_key,
                RATE_LIMIT_CAPACITY,
                RATE_LIMIT_REFILL_RATE,
                now_ts,
                1
            )
            allowed = int(res[0])
            new_tokens = float(res[1])

            if allowed != 1:
                retry_after = max(1, math.ceil((1.0 - new_tokens) / RATE_LIMIT_REFILL_RATE))
                return fast_json_response(
                    content={
                        "error": "Too Many Requests",
                        "detail": "Límite de solicitudes alcanzado. Para procesamientos masivos use el modo local.",
                        "retry_after_seconds": retry_after
                    },
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(int(RATE_LIMIT_CAPACITY)),
                        "X-RateLimit-Remaining": "0"
                    }
                )

            response: Response = await call_next(request)
            response.headers["X-RateLimit-Limit"] = str(int(RATE_LIMIT_CAPACITY))
            response.headers["X-RateLimit-Remaining"] = str(max(0, int(math.floor(new_tokens))))
            return response

        except Exception:
            return await call_next(request)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        torch.set_num_threads(TORCH_THREADS)
    except Exception:
        pass

    try:
        redis_client = aioredis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        await redis_client.ping()
        rate_limit_sha = await redis_client.script_load(LUA_TOKEN_BUCKET_SCRIPT)
        app.state.redis = redis_client
        app.state.rate_limit_sha = rate_limit_sha
    except Exception:
        app.state.redis = None
        app.state.rate_limit_sha = None

    model = SentenceTransformer(MODELO_NOMBRE)
    with torch.inference_mode():
        _ = model.encode(["warm up test"], convert_to_numpy=True, show_progress_bar=False)
    app.state.model = model

    yield

    if getattr(app.state, "redis", None):
        await app.state.redis.aclose()
    app.state.model = None
    gc.collect()


app = FastAPI(
    title="Music Data Vectorizer API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if os.getenv("ENABLE_DOCS", "false").lower() == "true" else None,
    redoc_url=None,
    openapi_url="/openapi.json" if os.getenv("ENABLE_DOCS", "false").lower() == "true" else None,
)

app.add_middleware(HelmetSecurityHeadersMiddleware)
app.add_middleware(RestrictHTTPMethodsMiddleware)
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(TokenBucketRateLimitMiddleware)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS", "GET"],
    allow_headers=["Content-Type", "Authorization", "Accept", "Accept-Encoding"],
    max_age=86400,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    detalles = []
    for error in exc.errors():
        campo = " -> ".join(str(loc) for loc in error.get("loc", []))
        detalles.append({
            "campo": campo,
            "mensaje": error.get("msg", "Dato inválido")
        })
    return fast_json_response(
        content={
            "error": "Validation Error",
            "detail": "El cuerpo de la solicitud no cumple con la estructura requerida.",
            "errores": detalles
        },
        status_code=422
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return fast_json_response(
        content={"error": "Client Error", "detail": exc.detail},
        status_code=exc.status_code
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return fast_json_response(
        content={
            "error": "Internal Server Error",
            "detail": "Ocurrió un error inesperado al procesar la solicitud."
        },
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
    )


CAMPOS_METADATOS = (
    ("titulo", "Título"),
    ("artista", "Artista"),
    ("album", "Álbum"),
    ("genero", "Género"),
    ("compositor", "Compositor"),
)


def construir_texto_canciones(lista_canciones: List[CancionItem]) -> str:
    partes = []
    for campo, etiqueta in CAMPOS_METADATOS:
        valores = dict.fromkeys(
            valor
            for cancion in lista_canciones
            if (valor := getattr(cancion, campo, None))
        )
        if valores:
            partes.append(f"{etiqueta}: {'; '.join(valores)}")

    return " | ".join(partes)


@app.api_route("/health", methods=["GET", "POST"])
@app.api_route("/healthz", methods=["GET", "POST"])
async def health_check(request: Request):
    redis_ok = False
    redis_client = getattr(request.app.state, "redis", None)
    if redis_client:
        try:
            redis_ok = await redis_client.ping()
        except Exception:
            redis_ok = False

    model_ready = getattr(request.app.state, "model", None) is not None

    return fast_json_response({
        "status": "healthy" if (model_ready and redis_ok) else "degraded",
        "model_loaded": model_ready,
        "redis_connected": redis_ok,
        "timestamp": int(time.time()),
    })


PayloadType = Union[List[CancionItem], CancionesContainer]


@app.post("/api/v1/vectors", status_code=status.HTTP_200_OK)
@app.post("/vectors", status_code=status.HTTP_200_OK, include_in_schema=False)
async def generar_vectores(
    payload: PayloadType,
    request: Request
):
    t_start = time.perf_counter()
    if isinstance(payload, CancionesContainer):
        canciones = payload.canciones
    elif isinstance(payload, list):
        canciones = payload
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Formato de body no soportado. Envíe una lista o un objeto {'canciones': [...]}."
        )

    total_recibidas = len(canciones)
    if total_recibidas == 0:
        raise HTTPException(
            status_code=422,
            detail="La lista de canciones no puede estar vacía."
        )

    if total_recibidas > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"El lote de {total_recibidas} canciones supera el máximo permitido de {MAX_BATCH_SIZE} por petición. "
                   "Para lotes masivos utilice el script local (example.py)."
        )

    canciones_por_id: Dict[str, List[CancionItem]] = {}
    for cancion in canciones:
        canciones_por_id.setdefault(cancion.id, []).append(cancion)

    ids: List[str] = []
    textos: List[str] = []

    for c_id, grupo in canciones_por_id.items():
        texto_semantico = construir_texto_canciones(grupo)
        if not texto_semantico:
            raise HTTPException(
                status_code=422,
                detail=f"La canción con ID '{c_id}' no posee metadatos descriptivos válidos (título, artista, álbum, etc.)."
            )
        ids.append(c_id)
        textos.append(texto_semantico)

    model: Optional[SentenceTransformer] = getattr(request.app.state, "model", None)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo de embeddings no está inicializado."
        )

    try:
        with torch.inference_mode():
            raw_embeddings = model.encode(
                textos,
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        embeddings = np.asarray(raw_embeddings, dtype="<f4")

        if not np.isfinite(embeddings).all():
            raise ValueError("Se generaron vectores numéricamente inválidos (NaN o Inf).")

        dimension = int(embeddings.shape[1])

        items = [
            {
                "id": c_id,
                "vector_b64": base64.b64encode(vector.tobytes()).decode("ascii")
            }
            for c_id, vector in zip(ids, embeddings)
        ]

    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error durante la vectorización semántica."
        )

    proc_ms = (time.perf_counter() - t_start) * 1000

    return fast_json_response({
        "version": 1,
        "modelo": MODELO_NOMBRE,
        "dimension": dimension,
        "dtype": "float32",
        "byte_order": "little",
        "normalizado": True,
        "total_items": len(items),
        "items": items
    }, headers={"X-Process-Time": f"{proc_ms:.2f}ms"})


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8001"))
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=False,
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips=os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1")
    )
