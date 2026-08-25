import os
import time
import uuid
import logging

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

load_dotenv()

GEMMA_KEY = os.getenv("GEMMA_API_KEY")
CLIENT_KEY = os.getenv("CLIENT_API_KEY", "my-secret-key")
MODEL = os.getenv("GEMMA_MODEL", "gemma-4-26b-a4b-it")
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "30"))

URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gemma-api")

app = FastAPI(
    title="Gemma REST API",
    version="1.0.0"
)

requests = {}


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20000)
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(100, ge=1, le=4096)
    top_p: float = Field(0.95, gt=0, le=1)


@app.middleware("http")
async def middleware(request: Request, call_next):
    request.state.request_id = str(uuid.uuid4())

    start = time.time()
    response = await call_next(request)

    response.headers["X-Request-ID"] = request.state.request_id

    logger.info(
        "%s %s %s %.2fs",
        request.method,
        request.url.path,
        response.status_code,
        time.time() - start
    )

    return response


def authenticate(key):
    if key != CLIENT_KEY:
        raise HTTPException(401, "Invalid API key")


def rate_limit(request):
    ip = request.client.host
    now = time.time()

    requests[ip] = [
        t for t in requests.get(ip, [])
        if now - t < 60
    ]

    if len(requests[ip]) >= RATE_LIMIT:
        raise HTTPException(429, "Rate limit exceeded")

    requests[ip].append(now)


@app.get("/")
def root():
    return {
        "service": "Gemma REST API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL
    }


@app.get("/api/v1/model")
def model():
    return {
        "provider": "Google",
        "model": MODEL,
        "version": "v1"
    }


@app.post("/api/v1/generate")
async def generate(
    data: GenerateRequest,
    request: Request,
    x_api_key: str | None = Header(None)
):
    authenticate(x_api_key)
    rate_limit(request)

    if not GEMMA_KEY:
        raise HTTPException(500, "GEMMA_API_KEY is not configured")

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": data.prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": data.temperature,
            "maxOutputTokens": data.max_tokens,
            "topP": data.top_p
        }
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                URL,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": GEMMA_KEY
                },
                json=payload
            )

        if response.status_code != 200:
            logger.error(response.text)

            raise HTTPException(
                502,
                detail={
                    "message": "Gemma API request failed",
                    "status": response.status_code,
                    "response": response.json()
                }
            )

        result = response.json()

        text = result["candidates"][0]["content"]["parts"][0]["text"]

        return {
            "text": text,
            "model": MODEL,
            "request_id": request.state.request_id
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Generation error")
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000))
    )
