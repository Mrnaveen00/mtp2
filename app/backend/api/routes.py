from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from config.settings import get_settings
from services.affinity_predictor import AffinityPredictor
from services.nvidia_nim_client import NvidiaNimClient
from services.request_builder import (
    build_openfold3_request,
    normalize_protein_sequence,
    normalize_rna_sequence,
)
from services.structure_parser import extract_structure_text
from services.temp_file_manager import safe_remove, save_structure_to_temp


router = APIRouter(tags=["prediction"])

settings = get_settings()
nim_client = NvidiaNimClient(settings)
predictor = AffinityPredictor(settings.model_bundle_path)


@router.post("/predict-affinity", response_model=PredictionResponse)
def predict_affinity(payload: PredictionRequest) -> PredictionResponse:
    protein = normalize_protein_sequence(payload.protein_sequence)
    rna = normalize_rna_sequence(payload.rna_sequence)

    if not protein:
        raise HTTPException(status_code=400, detail="Protein sequence is empty after normalization")
    if not rna:
        raise HTTPException(status_code=400, detail="RNA sequence is empty after normalization")

    job_name = str(payload.metadata.get("job_name", "demo_run_001"))

    request_json = build_openfold3_request(
        protein_sequence=protein,
        rna_sequence=rna,
        job_name=job_name,
    )

    try:
        fold_response = nim_client.submit_and_wait(request_json)
        structure_text = extract_structure_text(fold_response)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Structure generation failed: {exc}") from exc

    temp_path = save_structure_to_temp(settings.temp_dir, structure_text, suffix=".pdb")
    try:
        pred = predictor.predict_from_structure(
            protein_sequence=protein,
            rna_sequence=rna,
            pdb_path=temp_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Model bundle missing: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Affinity prediction failed: {exc}") from exc
    finally:
        safe_remove(temp_path)

    return PredictionResponse(
        status="success",
        affinity_score=pred["affinity_score"],
        predicted_rna_class=pred["predicted_rna_class"],
        model_scope=pred["model_scope"],
        used_features=pred["used_features"],
        structure_source=str(fold_response.get("source", "unknown")),
        job_id=fold_response.get("job_id"),
        details={
            "job_name": job_name,
            "feature_snapshot": pred.get("feature_snapshot", {}),
        },
    )
