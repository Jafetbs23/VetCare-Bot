from pydantic import BaseModel, Field
from typing import List, Optional

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=64, description="ID anónimo de sesión")
    message: str = Field(..., min_length=1, max_length=600, description="Consulta del usuario")

class SourceDocument(BaseModel):
    doc_id: str
    chunk_id: str
    categoria: str
    score: float
    extracto: str

class ChatResponse(BaseModel):
    session_id: str
    ruta: str  # "rag" | "emergencia" | "fuera_alcance" | "prompt_injection" | "ambiguedad" | "abstencion"
    respuesta: str
    fuentes: List[SourceDocument] = []
    latencia_ms: float
    es_emergencia: bool = False

class HealthResponse(BaseModel):
    status: str
    modelo_embeddings: str
    total_chunks: int
    proveedor_llm: str