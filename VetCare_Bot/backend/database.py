import re
import sqlite3
import json
from datetime import datetime, timezone
from backend.config import settings

def enmascarar_pii(texto: str) -> str:
    """Elimina correos, teléfonos costarricenses y cédulas antes de persistir logs."""
    texto = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL_OMITIDO]", texto)
    texto = re.sub(r"\b(?:\+?506[\s-]?)?[245678]\d{3}[\s-]?\d{4}\b", "[TEL_OMITIDO]", texto)
    texto = re.sub(r"\b\d-\d{4}-\d{4}\b", "[ID_OMITIDO]", texto)
    return texto

def init_db():
    with sqlite3.connect(settings.sqlite_db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interaccion_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                session_id TEXT NOT NULL,
                consulta_anonimizada TEXT NOT NULL,
                ruta TEXT NOT NULL,
                fuentes_json TEXT NOT NULL,
                latencia_ms REAL NOT NULL
            )
        """)
        conn.commit()

def registrar_evento(session_id: str, consulta: str, ruta: str, fuentes: list[str], latencia_ms: float):
    consulta_segura = enmascarar_pii(consulta)
    with sqlite3.connect(settings.sqlite_db_path) as conn:
        conn.execute(
            """
            INSERT INTO interaccion_logs (timestamp, session_id, consulta_anonimizada, ruta, fuentes_json, latencia_ms)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                session_id,
                consulta_segura,
                ruta,
                json.dumps(fuentes, ensure_ascii=False),
                round(latencia_ms, 2),
            ),
        )
        conn.commit()

def obtener_metricas_resumen() -> dict:
    with sqlite3.connect(settings.sqlite_db_path) as conn:
        cursor = conn.cursor()
        total = cursor.execute("SELECT COUNT(*) FROM interaccion_logs").fetchone()[0]
        avg_lat = cursor.execute("SELECT AVG(latencia_ms) FROM interaccion_logs").fetchone()[0] or 0.0
        por_ruta = dict(
            cursor.execute("SELECT ruta, COUNT(*) FROM interaccion_logs GROUP BY ruta").fetchall()
        )
    return {
        "total_consultas": total,
        "latencia_promedio_ms": round(avg_lat, 2),
        "distribucion_rutas": por_ruta,
    }