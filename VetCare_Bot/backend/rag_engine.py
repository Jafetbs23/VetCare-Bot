import re
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.knowledge_base import cargar_dataframe_documentos

class HybridRAGEngine:
    def __init__(self):
        self.df_docs = cargar_dataframe_documentos()
        self.df_chunks = self._crear_chunks(self.df_docs)
        self.modelo = SentenceTransformer(settings.embedding_model)

        # 1. Embeddings densos normalizados + Índice FAISS (Inner Product = Similitud Coseno)
        self.embeddings = self.modelo.encode(
            self.df_chunks["texto"].tolist(),
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")

        dim = self.embeddings.shape[1]
        self.index_faiss = faiss.IndexFlatIP(dim)
        self.index_faiss.add(self.embeddings)

        # 2. Vectorizador Léxico TF-IDF (n-gramas 1 y 2)
        self.vectorizador_tfidf = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        self.matriz_tfidf = self.vectorizador_tfidf.fit_transform(self.df_chunks["texto"])

    def _dividir_en_chunks(self, texto: str, tamano: int = 220, solapamiento: int = 40) -> list[str]:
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
        # Búsqueda vectorial en FAISS sobre todo el corpus para fusionar scores
        emb_consulta = self.modelo.encode([consulta], normalize_embeddings=True).astype("float32")
        distancias, indices_faiss = self.index_faiss.search(emb_consulta, len(self.df_chunks))

        scores_vec = np.zeros(len(self.df_chunks), dtype=float)
        scores_vec[indices_faiss[0]] = distancias[0]

        # Búsqueda léxica TF-IDF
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
        resultado = candidatos.copy()
        terminos = [t for t in re.findall(r"\b\w+\b", consulta.lower()) if len(t) > 3]
        texto_norm = resultado["texto"].str.lower()
        coincidencias = texto_norm.apply(lambda txt: sum(t in txt for t in terminos))
        max_coinc = max(coincidencias.max(), 1)
        resultado["score_terminos"] = coincidencias / max_coinc

        sv = self._normalizar_scores(resultado["score_vectorial"].values)
        sl = self._normalizar_scores(resultado["score_lexico"].values)
        # Ponderación idéntica al notebook: 50% vectorial + 30% léxico + 20% términos clave
        resultado["score_ranking"] = 0.50 * sv + 0.30 * sl + 0.20 * resultado["score_terminos"]
        # Penalización si la similitud vectorial cruda es muy baja (evita falsos positivos por normalización)
        resultado["score_final"] = np.where(
            resultado["score_vectorial"] < 0.25,
            resultado["score_vectorial"] * 0.5,
            resultado["score_ranking"],
        )
        return resultado.sort_values("score_final", ascending=False).head(top_k).reset_index(drop=True)