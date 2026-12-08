import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

NZZ_JSON_GLOB = os.path.join(BASE_DIR, "data", "raw", "articles_*.json")

CHROMA_PATH       = os.getenv("CHROMA_PATH", os.path.join(BASE_DIR, "data", "chroma"))
CHROMA_COLLECTION = "chunks"

# Historischer Bestand (Zürcher Zeitung 1780–1815, OCR der huGO-Scans) in eigener Collection:
# ein misslungener Import lässt sich löschen, ohne den modernen Bestand anzufassen.
CHROMA_COLLECTION_HISTORICAL = "chunks_historical"
HISTORICAL_OCR_DIR = os.getenv("HISTORICAL_OCR_DIR", os.path.join(
    BASE_DIR, "data", "ocr_full", "tesseract_psm_3_lang_german_print_cols_1_norm"))

# Vergleichsindex für #39: dieselben Seiten mit der alten NZZ-OCR (neben den PDFs), nur für die Evaluation
CHROMA_COLLECTION_HISTORICAL_NZZ = "chunks_historical_nzzocr"
SCANS_DIR = os.getenv("SCANS_DIR", os.path.join(BASE_DIR, "data", "nzz_scans"))

# Korpus -> Collection; jeder Chunk trägt sein Korpus zusätzlich im Metadatenfeld "corpus"
CORPORA = {"modern": CHROMA_COLLECTION, "historical": CHROMA_COLLECTION_HISTORICAL}

# Artikel kürzer als X Zeichen werden beim Preprocessing gefiltert
MIN_TEXT_LENGTH = 100

CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 250

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
USE_RERANKING  = False

USE_RRF = True
RRF_K   = 60  # Dämpfungskonstante, Standard ist 60

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{os.path.join(BASE_DIR, 'mlflow.db')}")
MLFLOW_EXPERIMENT   = "rag-evaluation"

LLM_MODEL       = "llama3.1:8b"
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS  = 1200
LLM_THINK       = False  # Thinking-Modus kostet ~25s pro Anfrage
LLM_KEEP_ALIVE  = -1     # Modell dauerhaft im VRAM halten

EVAL_GROUND_TRUTH      = os.path.join(BASE_DIR, "data", "eval", "ground_truth.jsonl")
EVAL_TOP_K_RETRIEVAL   = 10
EVAL_TOP_K_FINAL       = 5
ENABLE_GENERATION_EVAL = True
USE_FULL_ARTICLE       = False  # True: LLM bekommt den ganzen Artikel statt nur Top-Chunks

# Empirisch kalibriert: relevante Anfragen >0, irrelevante <0
# Bei USE_RERANKING=False wird stattdessen similarity_score >= 0.35 geprüft
MIN_RELEVANCE_SCORE = 0.0
