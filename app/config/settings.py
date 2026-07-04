import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Application settings validated using Pydantic.
    Automatically grabs values from environment variables or a local .env file.
    """
    # OpenAI configurations
    OPENAI_API_KEY: str = Field(..., description="API Key for OpenAI services")
    LLM_MODEL: str = Field(default="gpt-4o-mini", description="Target LLM model deployment for parsing/generation")
    
    # Neo4j configurations
    NEO4J_URI: str = Field(default="bolt://localhost:7687", description="Neo4j instance connection string")
    NEO4J_USERNAME: str = Field(default="neo4j", description="Username for Neo4j DB")
    NEO4J_PASSWORD: str = Field(default="password123", description="Password for Neo4j DB")
    
    # Vector store configurations
    FAISS_INDEX_PATH: str = Field(default="./data/faiss_index", description="Local path to save/load FAISS index serialization")
    
    # Infrastructure setups
    HOST: str = Field(default="0.0.0.0", description="API binder interface host")
    PORT: int = Field(default=8000, description="API binder execution port")

    # Pydantic configuration configuration
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore"
    )

# Instantiate a singleton across the application space
settings = Settings()