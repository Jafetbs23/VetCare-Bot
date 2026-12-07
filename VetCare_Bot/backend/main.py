import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.schemas import ChatRequest, ChatResponse, SourceDocument, HealthResponse
from backend.database import init_db, registrar_evento, obtener_metricas_resumen
from backend.guardrails import clasificar_seguridad, respuesta_guardrail
from backend.rag_engine import HybridRAGEngine
from backend.llm_provider import LLMProvider

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

rag_engine: HybridRAGEngine | None = None
llm_provider = LLMProvider()
sesiones_memoria: dict[str, list[dict]] = defaultdict(list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine
    init_db()
    rag_engine = HybridRAGEngine()
    yield


app = FastAPI(
    title="VetCare AI API",
    description="Asistente Virtual Inteligente con Arquitectura RAG y Guardrails Clínicos",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        modelo_embeddings=settings.embedding_model,
        total_chunks=len(rag_engine.df_chunks) if rag_engine else 0,
        proveedor_llm=settings.llm_provider,
    )


@app.get("/api/sources")
async def listar_fuentes():
    if not rag_engine:
        return []
    docs = rag_engine.df_docs[["id", "codigo_kb", "categoria", "texto"]].drop_duplicates(subset=["texto"])
    return docs.to_dict(orient="records")


@app.get("/api/metrics")
async def ver_metricas():
    return obtener_metricas_resumen()


@app.post("/api/session/{session_id}/reset")
async def reiniciar_sesion(session_id: str):
    sesiones_memoria.pop(session_id, None)
    return {"status": "sesion_reiniciada", "session_id": session_id}


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    inicio = time.perf_counter()
    consulta = payload.message.strip()
    session_id = payload.session_id

    # 1. Capa de Guardrails Clínicos y Seguridad
    ruta = clasificar_seguridad(consulta)
    if ruta != "informativa":
        respuesta = respuesta_guardrail(ruta)
        latencia = (time.perf_counter() - inicio) * 1000
        registrar_evento(session_id, consulta, ruta, [], latencia)
        return ChatResponse(
            session_id=session_id,
            ruta=ruta,
            respuesta=respuesta,
            fuentes=[],
            latencia_ms=round(latencia, 2),
            es_emergencia=(ruta == "emergencia"),
        )

    # 2. Enriquecimiento contextual multiturno si la pregunta es de seguimiento
    historial = sesiones_memoria[session_id]
    consulta_busqueda = consulta
    if historial and len(consulta.split()) <= 5 and any(
        p in consulta.lower() for p in ["y ", "eso", "ese", "esa", "tambien", "cuanto"]
    ):
        ultimo_turno_usuario = next((m["content"] for m in reversed(historial) if m["role"] == "user"), "")
        consulta_busqueda = f"{ultimo_turno_usuario} {consulta}".strip()

    # 3. Recuperación Híbrida + Re-ranking Semántico
    candidatos = rag_engine.buscar_hibrido(consulta_busqueda, top_k=settings.top_k_retrieval)
    ranking = rag_engine.rerank_semantico(consulta_busqueda, candidatos, top_k=settings.top_k_ranking)

    # 4. Política de Abstención por Evidencia Insuficiente
    if ranking.empty or float(ranking.iloc[0]["score_final"]) < settings.similarity_threshold:
        respuesta_abst = (
            "No encontré evidencia institucional suficiente en la base documental de VetCare para responder con certeza. "
            "Por favor, comuníquese directamente con recepción para recibir asistencia."
        )
        latencia = (time.perf_counter() - inicio) * 1000
        registrar_evento(session_id, consulta, "abstencion", [], latencia)
        return ChatResponse(
            session_id=session_id,
            ruta="abstencion",
            respuesta=respuesta_abst,
            fuentes=[],
            latencia_ms=round(latencia, 2),
        )

    # 5. Selección de Top-N fuentes y Generación Fundamentada
    top_docs = ranking.head(settings.max_docs_context)
    respuesta_rag = await llm_provider.generar_respuesta(consulta, top_docs, historial)

    fuentes_resp = [
        SourceDocument(
            doc_id=row["id"],
            chunk_id=row["chunk_id"],
            categoria=row["categoria"],
            score=round(float(row["score_final"]), 3),
            extracto=row["texto"],
        )
        for _, row in top_docs.iterrows()
    ]

    historial.append({"role": "user", "content": consulta})
    historial.append({"role": "assistant", "content": respuesta_rag})

    latencia = (time.perf_counter() - inicio) * 1000
    registrar_evento(session_id, consulta, "rag", [f.doc_id for f in fuentes_resp], latencia)

    return ChatResponse(
        session_id=session_id,
        ruta="rag",
        respuesta=respuesta_rag,
        fuentes=fuentes_resp,
        latencia_ms=round(latencia, 2),
    )


# Servir frontend estático desde la misma aplicación
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")