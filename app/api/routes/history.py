"""Scan history endpoints.

Opening a scan is a read: GET /history/{id} returns the stored verdict,
scores and (read-only) original subject and body. It never re-runs analysis.
Deleting a scan removes the row and therefore its stored content."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.schemas.common import (
    DeleteResponse,
    HistoryDetailOut,
    HistoryResponse,
    HistoryStatsResponse,
)
from app.services import history_service

router = APIRouter(tags=["history"])


@router.get("/history/stats", response_model=HistoryStatsResponse, summary="Aggregate history statistics")
def history_stats() -> dict:
    return history_service.stats()


@router.get("/history", response_model=HistoryResponse, summary="List previous analyses")
def list_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    classification: str | None = Query(default=None),
    q: str | None = Query(default=None, max_length=120, description="Search stored text"),
) -> dict:
    return history_service.list_analyses(
        limit=limit, offset=offset, classification=classification, query=q
    )


@router.delete("/history", response_model=DeleteResponse, summary="Delete the whole history")
def delete_history() -> dict:
    deleted = history_service.delete_all()
    return {"deleted": True, "deleted_count": deleted}


@router.get(
    "/history/{analysis_id}",
    response_model=HistoryDetailOut,
    summary="Fetch one stored analysis, including its stored subject and body",
)
def get_history_item(analysis_id: str) -> dict:
    record = history_service.get(analysis_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": f"No stored analysis with id '{analysis_id}'."},
        )
    return record.as_dict(include_content=True)


@router.delete("/history/{analysis_id}", response_model=DeleteResponse, summary="Delete one stored analysis")
def delete_history_item(analysis_id: str) -> dict:
    if not history_service.delete(analysis_id):
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": f"No stored analysis with id '{analysis_id}'."},
        )
    return {"deleted": True, "analysis_id": analysis_id}
