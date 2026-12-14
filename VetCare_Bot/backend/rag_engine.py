import re
import unicodedata
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.knowledge_base import cargar_dataframe_documentos


def _normalizar_simple(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", texto).strip()


class HybridRAGEngine:
    def __init__(self):
        self.df_docs = cargar_dataframe_documentos()
        self.df_chunks = self._crear_chunks(self.df_docs)
        self.modelo = SentenceTransformer(settings.embedding_model)

        self.embeddings = self.modelo.encode(
            self.df_chunks["texto"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        dim = self.embeddings.shape[1]
        self.index_faiss = faiss.IndexFlatIP(dim)
        self.index_faiss.add(self.embeddings)

        self.vectorizador_tfidf = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        self.matriz_tfidf = self.vectorizador_tfidf.fit_transform(self.df_chunks["texto"])

    def _dividir_en_chunks(self, texto: str, tamano: int = 220, solapamiento: int = 40) -> list[str]:
        if tamano <= 0 or solapamiento < 0 or solapamiento >= tamano:
            raise ValueError("Debe cumplirse tamano > solapamiento >= 0")
        palabras = texto.split()
        chunks = []
        inicio = 0
        while inicio < len(palabras):
            fin = min(inicio + tamano, len(palabras))
            chunks.append(" ".join(palabras[inicio:fin]))
            if fin == len(palabras):
                break
            inicio = fin - solapamiento
        return chunks

    def _crear_chunks(self, df: pd.DataFrame) -> pd.DataFrame:
        registros = []
        for _, fila in df.iterrows():
            for j, chunk in enumerate(self._dividir_en_chunks(fila["texto"])):
                registros.append({
                    "id": fila["id"],
                    "codigo_kb": fila["codigo_kb"],
                    "categoria": fila["categoria"],
                    "chunk_id": f"{fila['id']}-C{j+1}",
                    "texto": chunk,
                })
        return pd.DataFrame(registros)

    @staticmethod
    def _normalizar_scores(scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        minimo, maximo = scores.min(), scores.max()
        if np.isclose(maximo, minimo):
            return np.zeros_like(scores)
        return (scores - minimo) / (maximo - minimo)

    def buscar_hibrido(self, consulta: str, top_k: int = 10, peso_semantico: float = 0.65) -> pd.DataFrame:
        emb_consulta = self.modelo.encode([consulta], normalize_embeddings=True).astype("float32")
        distancias, indices_faiss = self.index_faiss.search(emb_consulta, len(self.df_chunks))

        scores_vec = np.zeros(len(self.df_chunks), dtype=float)
        scores_vec[indices_faiss[0]] = distancias[0]

        vec_tfidf = self.vectorizador_tfidf.transform([consulta])
        scores_lex = cosine_similarity(vec_tfidf, self.matriz_tfidf).flatten()

        vec_norm = self._normalizar_scores(scores_vec)
        lex_norm = self._normalizar_scores(scores_lex)
        combinado = peso_semantico * vec_norm + (1.0 - peso_semantico) * lex_norm

        top_indices = np.argsort(combinado)[::-1][:top_k]
        resultado = self.df_chunks.iloc[top_indices].copy()
        resultado["score_vectorial"] = scores_vec[top_indices]
        resultado["score_lexico"] = scores_lex[top_indices]
        resultado["score_hibrido"] = combinado[top_indices]
        return resultado.reset_index(drop=True)

    def rerank_semantico(self, consulta: str, candidatos: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
        if candidatos.empty:
            return candidatos.copy()

        resultado = candidatos.copy()
        consulta_norm = _normalizar_simple(consulta)
        terminos = [t for t in re.findall(r"\b[a-z0-9]+\b", consulta_norm) if len(t) > 3]

        texto_norm = resultado["texto"].apply(_normalizar_simple)
        coincidencias = texto_norm.apply(lambda txt: sum(re.search(rf"\b{re.escape(t)}", txt) is not None for t in terminos))
        max_coinc = max(int(coincidencias.max()), 1)
        resultado["score_terminos"] = coincidencias / max_coinc

        sv = self._normalizar_scores(resultado["score_vectorial"].values)
        sl = self._normalizar_scores(resultado["score_lexico"].values)
        score_base = 0.50 * sv + 0.30 * sl + 0.20 * resultado["score_terminos"].values

        # Exigir similitud coseno mínima real para evitar categorías no relacionadas (ej. emergencias en preguntas de ayuno)
        umbral_coseno_min = 0.30
        score_ajustado = np.where(
            resultado["score_vectorial"].values < umbral_coseno_min,
            resultado["score_vectorial"].values * 0.4,
            score_base,
        )

        # Penalizar levemente si no hay ninguna coincidencia léxica ni vectorial fuerte
        sin_coincidencia = (coincidencias.values == 0) & (resultado["score_vectorial"].values < 0.42)
        score_ajustado = np.where(sin_coincidencia, score_ajustado * 0.5, score_ajustado)

        resultado["score_ranking"] = score_base
        resultado["score_final"] = score_ajustado

        ordenado = resultado.sort_values("score_final", ascending=False).reset_index(drop=True)

        # Deduplicar fragmentos con contenido idéntico o muy similar para evitar repetición
        vistos_hechos = set()
        filas_unicas = []
        for _, fila in ordenado.iterrows():
            cuerpo = fila["texto"].split("?", 1)[1].strip() if "?" in fila["texto"] else fila["texto"].strip()
            clave = _normalizar_simple(cuerpo)[:120]
            if clave not in vistos_hechos:
                vistos_hechos.add(clave)
                filas_unicas.append(fila)
            if len(filas_unicas) >= top_k:
                break

        return pd.DataFrame(filas_unicas).reset_index(drop=True)
