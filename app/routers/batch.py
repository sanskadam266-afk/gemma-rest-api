"""
Batch processing endpoint – process multiple prompts in one call.
"""
from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, Request

from app.dependencies import (
    get_api_key_record,
    get_gemma,
    get_guardrails_service,
    set_request_state,
)
from app.models.schemas import (
    BatchRequest,
    BatchResponse,
    BatchResult,
    JobStatus,
)
from app.services.auth import APIKeyRecord
from app.services.gemma import GemmaService
from app.services.guardrails import Guardrails

router = APIRouter(prefix="/api/v1", tags=["Batch"])

# In-memory job store
_jobs: dict[str, dict] = {}


@router.post(
    "/batch",
    summary="Process multiple prompts",
    response_model=BatchResponse,
)
async def batch_generate(
    body: BatchRequest,
    request: Request,
    record: APIKeyRecord = Depends(get_api_key_record),
    gemma: GemmaService = Depends(get_gemma),
    guardrails: Guardrails = Depends(get_guardrails_service),
):
    set_request_state(request, record)

    job_id = uuid.uuid4().hex[:12]
    t0 = time.time()

    # Process items with bounded concurrency (max 3 at a time)
    semaphore = asyncio.Semaphore(3)

    async def process_item(item):
        async with semaphore:
            guardrails.check_input(item.prompt)
            try:
                text, usage, _ = await gemma.generate(
                    prompt=item.prompt,
                    params=item.params,
                )
                guardrails.check_output(text)
                return BatchResult(
                    id=item.id,
                    text=text,
                    usage=usage,
                )
            except Exception as exc:
                return BatchResult(
                    id=item.id,
                    error=str(exc),
                )

    tasks = [process_item(item) for item in body.items]
    results = await asyncio.gather(*tasks)

    total_tokens = sum(
        r.usage.total_tokens for r in results if r.usage
    )

    latency_ms = (time.time() - t0) * 1000

    response = BatchResponse(
        job_id=job_id,
        status=JobStatus.completed,
        results=list(results),
        total_tokens=total_tokens,
        latency_ms=round(latency_ms, 2),
    )

    # Store for retrieval
    _jobs[job_id] = response.model_dump()

    return response


@router.get(
    "/batch/{job_id}",
    summary="Get batch job status",
    response_model=BatchResponse,
)
async def get_batch_status(
    job_id: str,
    record: APIKeyRecord = Depends(get_api_key_record),
):
    job = _jobs.get(job_id)
    if not job:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Job not found")
    return BatchResponse(**job)
