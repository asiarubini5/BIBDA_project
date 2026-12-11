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

# Da definire nei passi successivi
# EMBEDDING_MODEL = ...
# CHUNKING = ...
# TOP_K = ...
# LLM_MODEL = ...
# JUDGE_MODEL = ...
TEMPERATURE = 0
