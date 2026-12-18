"""Parametri del progetto in un unico posto.

Ogni notebook importa da qui, così le scelte sono coerenti e facili da citare nel report.
"""
from pathlib import Path

# Percorsi
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Dataset: scarichiamo solo il file dello split test (~104 MB invece di ~3,7 GB)
DATASET_NAME = "ccdv/arxiv-summarization"
DATASET_TEST_FILE = "document/test-00000-of-00001.parquet"

# Campionamento (riproducibile)
SEED = 42
N_SAMPLE = 500

# Database (MongoDB Atlas): una sola collezione per ogni tipo di dato
DB_NAME = "domainrag"

# Chunking (data_chunking.ipynb): parole, non token (160 parole ≈ 200 token, 320 ≈ 400)
CHUNKING = {"fixed_160_40": (160, 40), "fixed_320_80": (320, 80)}

# Da definire nei passi successivi
# EMBEDDING_MODEL = ...
# TOP_K = ...

# LLM via OpenRouter: tre modelli di famiglie diverse, scelti dopo la mini-prova
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODELLO_DOMANDE = None   # genera le domande (passo 6)
MODELLO_RISPOSTE = None  # risponde con i 3 approcci (passo 8)
MODELLO_GIUDICE = None   # valuta le risposte (passo 9)
TEMPERATURE = 0
MAX_TOKENS = 500
