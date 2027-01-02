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

# Retrieval (retrieval_evaluation.ipynb): parametri degli esperimenti
K_VALUTAZIONE = (1, 3, 5, 10)   # k per Recall@k (MRR calcolato sui primi 10)
SOGLIA_SOVRAPPOSIZIONE = 0.5    # chunk rilevante se contiene almeno metà dell'evidence (regola morbida)
N_CANDIDATI = 100               # chunk tenuti per domanda (MRR, reranker, filtro per topic)
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # prova D: riordina i primi N_CANDIDATI_RERANK
N_CANDIDATI_RERANK = 30
N_TOPIC_PROVA = (3, 6, 10)      # numeri di topic provati nell'esperimento sull'organizzazione del DB
N_CONTROLLO_MANUALE = 30        # domande controllate a mano (metà trovate, metà perse)

# Configurazione finale scelta con retrieval_evaluation.ipynb (prova D = B + reranker)
CHUNKING_FINALE = "fixed_160_40"   # 160 parole, overlap 40: migliore a parità di parole passate all'LLM
EMBEDDING_MODEL = "bge-small"      # chiave di MODELLI in src/retrieval.py (BAAI/bge-small-en-v1.5)
EMBEDDING_MAX_SEQ = 512            # max_seq_length usato per i chunk (vedi emb_*_metadata.json): uguale per le domande
USA_RERANKER = True                # riordina i primi N_CANDIDATI_RERANK con RERANKER
TOP_K = 5                          # chunk passati all'LLM per domanda

# LLM via OpenRouter: tre modelli di famiglie diverse, scelti dopo la mini-prova
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODELLO_DOMANDE = "qwen/qwen3.7-plus"  # genera le domande: scelto con la mini-prova del 18/12
# (ragionamento da spegnere: reasoning={"enabled": False}, vedi questions_generation.ipynb)
MODELLO_RISPOSTE = "meta-llama/llama-4-scout"  # risponde con i 3 approcci (passo 8): famiglia diversa da
# domande (Qwen) e giudice; piccolo ed economico, così il contributo del retrieval si vede (da confermare col pilota)
PROVIDER_RISPOSTE = {"order": ["deepinfra/fp8"], "allow_fallbacks": False}  # unico fornitore su OpenRouter (22/12):
# fissarlo garantisce stessi pesi e stessa quantizzazione (fp8) in tutte le chiamate
#### MODELLO_GIUDICE = None   # valuta le risposte (passo 9)
MODELLO_GIUDICE = "deepseek/deepseek-v4.1-flash-1214"  # valuta le risposte (passo 9, scelto con judge_evaluation.ipynb)
PROVIDER_GIUDICE = {"order": ["pareto-inference/fp8"], "allow_fallbacks": False}
MAX_TOKENS_GIUDICE = 1000  # coerente con B2: garantisce il riutilizzo della cache su Atlas
GIUDICE_JSON_MODE = True
GIUDICE_REASONING = {"enabled": False}
TEMPERATURE = 0
MAX_TOKENS = 500

# Generazione delle domande (questions_generation.ipynb)
SEED_DOMANDE = 1582          # seed diverso da SEED, usato solo per estrarre passaggi e paper
N_PASSAGGI = 150             # passaggi estratti per ottenere ~120 domande puntuali (un passaggio per paper)
PAROLE_FINESTRA = 150        # lunghezza indicativa del passaggio dato all'LLM (frasi intere)
MAX_FORMULE_FINESTRA = 5     # passaggi con più [formula] di così vengono riestratti
MAX_PAROLE_EVIDENCE = 40     # evidence corta: sta sempre intera in un chunk 160/40 (overlap 40)
N_PAPER_SINTESI = 25         # paper interi per le domande di sintesi (diversi da quelli dei passaggi)
PAROLE_PAPER_SINTESI = (2000, 10000)  # lunghezza ammessa per i paper di sintesi (in parole)
N_PAPER_SENZA_RISPOSTA = 25  # paper per le domande senza risposta (~10-12 tenute: circa metà vengono segnalate)

# Mini-confronto sulla fusion (fusion_pilot.ipynb): domande estratte per tipo, con seed fisso
SEED_PILOTA = 2212
N_PILOTA = {"passage": 14, "paper": 8, "unanswerable": 8}   # 30 domande

# Scelte di fusion (fusion_pilot.ipynb, prompt versione 2, 22/12)
FUSION_ORDINE = "decrescente"  # query-based: chunk dal più rilevante al meno rilevante (QF_dec); l'ordine
#                                inverso non ha dato differenze misurabili su 30 domande
FUSION_UNIONE = "tutte"        # answer-level: l'unione riceve tutte le k risposte parziali, anche i "non c'è"
#                                (AF_tutte: 1 astensione sbagliata invece di 2, più prudente sulle trappole)
