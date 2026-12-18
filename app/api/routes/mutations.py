"""Mutation Lab endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_model
from app.ml.model_loader import EmailModel
from app.schemas.mutation import MutationCatalogOut, MutationRequest, MutationRunResponse
from app.services import mutation_service

router = APIRouter(tags=["mutations"])


@router.get(
    "/mutations/catalog",
    response_model=MutationCatalogOut,
    summary="List the mutation groups and the mutations inside them",
)
def list_mutations() -> dict:
    return mutation_service.catalog()


@router.post("/mutations/run", response_model=MutationRunResponse, summary="Run mutations on an email")
def run_mutations(payload: MutationRequest, bundle: EmailModel = Depends(get_model)) -> dict:
    return mutation_service.run(
        bundle=bundle,
        subject=payload.subject,
        body=payload.body,
        mutation_keys=payload.mutations,
    )
