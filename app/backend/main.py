from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router as prediction_router


app = FastAPI(
    title="MTP2 Protein-RNA Affinity Backend",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
