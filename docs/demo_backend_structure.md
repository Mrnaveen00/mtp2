# Demo backend structure for protein + RNA affinity prediction

This workspace is currently organized as an ML pipeline project. For the demo you described, the cleanest approach is to keep the existing training code in `scripts/` and add a separate application layer for the user-facing request flow.

## Recommended top-level layout

```text
MTP2/
  app/
    frontend/
      react_app/
    backend/
      main.py
      requirements.txt
      api/
        routes.py
        schemas.py
      services/
        request_builder.py
        nvidia_nim_client.py
        structure_parser.py
        affinity_predictor.py
        temp_file_manager.py
      storage/
        temp/
        results/
      config/
        settings.py
      utils/
        logging.py
        validation.py
  scripts/
    step1_define_experiment.py
    step2_build_master_dataset_from_xls.py
    step3_quality_audit.py
    step4_finalize_class_labels.py
    step5_train_gbrt_loocv.py
    step6_benchmark_models.py
    step7_ablation_studies.py
    step8_feature_selection.py
    step9_train_with_selected_features.py
    step10_tune_gbrt_selected.py
    step11_augment_and_tune.py
    step12_generate_reports.py
  outputs/
    model_artifacts/
      affinity_models_bundle.pkl
      affinity_models_manifest.json
  datasets/
  docs/
```

Frontend choice for this project: React only (no Streamlit).

## Request flow

1. The user enters a protein sequence and an RNA sequence in the frontend.
2. The frontend sends a single JSON payload to the backend.
3. The backend builds the OpenFold3 request with an entities list.
4. The backend sends the request to NVIDIA NIM and polls until the structure is ready.
5. The returned structure content is written to a temporary `.pdb` file.
6. The affinity model reads that file and returns the predicted binding affinity.
7. The frontend shows the final score and any intermediate status messages.

## Backend module responsibilities

- `api/routes.py`: exposes the demo endpoint, for example `/predict-affinity`.
- `api/schemas.py`: defines request and response JSON schemas.
- `services/request_builder.py`: converts protein and RNA inputs into the OpenFold3 entities payload.
- `services/nvidia_nim_client.py`: handles auth, request submission, and polling.
- `services/structure_parser.py`: extracts PDB or CIF content from the API response.
- `services/temp_file_manager.py`: writes and cleans up the temporary structure file.
- `services/affinity_predictor.py`: loads the trained ML model and produces the final score.
- `config/settings.py`: stores API keys, model paths, and temp directory configuration.

## JSON shape for the demo

```json
{
  "protein_sequence": "MKT...",
  "rna_sequence": "AUGCU...",
  "metadata": {
    "job_name": "demo_run_001"
  }
}
```

Internally, the backend converts that into an OpenFold3-style payload with two entities:

```json
{
  "entities": [
    { "type": "protein", "sequence": "MKT..." },
    { "type": "rna", "sequence": "AUGCU..." }
  ],
  "msa": []
}
```

## Practical implementation note

For a research demo, keep the structure generation and affinity prediction as two isolated services. That lets you swap NVIDIA NIM, OpenFold3, or even a local fallback later without changing the frontend contract.

## Create the inference PKL artifact

Your current training scripts produce metrics and prediction CSVs, but they do not serialize a deployable model artifact yet. Use the new script below to export the trained models as PKL:

```text
scripts/step13_export_inference_models_pkl.py
```

It generates:

```text
outputs/model_artifacts/affinity_models_bundle.pkl
outputs/model_artifacts/affinity_models_manifest.json
```

Run backend locally:

```text
cd app/backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
