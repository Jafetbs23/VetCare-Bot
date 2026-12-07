from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "VetCare AI"
    environment: str = "development"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    similarity_threshold: float = 0.22
    top_k_retrieval: int = 10
    top_k_ranking: int = 5
    max_docs_context: int = 3
    llm_provider: str = "local"  # "local" o "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    sqlite_db_path: str = "vetcare_audit.db"

    class Config:
        env_file = ".env"

settings = Settings()