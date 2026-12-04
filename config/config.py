import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Paths
CONFIG_DIR = BASE_DIR / "config"
SOURCES_FILE = CONFIG_DIR / "sources.json"

DATA_DIR = BASE_DIR / "data"
RAW_URLS_DIR = DATA_DIR / "raw" / "urls"
RAW_PDF_DIR = DATA_DIR / "raw" / "pdf"
PROCESSED_DIR = DATA_DIR / "processed"
TRAINING_DATA_PATH = DATA_DIR / "training" / "diabetes_prediction_dataset.csv"

MODELS_DIR = BASE_DIR / "models"
CYPHER_DIR = BASE_DIR / "knowledge_graph" / "cypher"
APP_DB_PATH = DATA_DIR / "app_history.db"

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Gemini API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# Chunking Defaults
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
