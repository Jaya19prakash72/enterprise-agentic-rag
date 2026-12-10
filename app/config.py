from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    google_api_key: str
    qdrant_path: str = "./qdrant_storage"
    collection_name: str = "enterprise_docs"
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"

    class Config:
        env_file = ".env"

settings = Settings()