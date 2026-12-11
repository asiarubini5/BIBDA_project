# DomainRAG – RAG su articoli scientifici

Progetto di Business Intelligence (BIBDA): sistema di question answering su un campione di articoli
arXiv salvati in MongoDB. Ogni domanda riceve tre risposte con lo stesso LLM e gli stessi parametri:

1. **Senza retrieval**: l'LLM risponde solo dalla domanda.
2. **RAG – query-based fusion**: domanda + k chunk in un unico prompt.
3. **RAG – answer-level fusion**: una risposta per chunk, poi fusione in una risposta finale.

Il cuore del progetto è la **valutazione** dei tre approcci e delle scelte progettuali
(embedding, chunking, fusion, organizzazione del database).

## Dataset
[`ccdv/arxiv-summarization`](https://huggingface.co/datasets/ccdv/arxiv-summarization), config `document`,
split `test` (6.440 paper, campi `article` e `abstract`). Lavoriamo su un campione di 500 paper.

## Setup

```bash
# 1. Ambiente (Python 3.11–3.13)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Segreti
cp .env.example .env               # poi inserisci OPENROUTER_API_KEY e MONGODB_URI
```

Nei notebook scegli il kernel `.venv` (in alto a destra, "Select Kernel").

## Struttura

```
├── .env.example        # modello per il file .env (segreti, non su GitHub)
├── requirements.txt
├── data/               # file locali: dataset, embedding .npy, export (non su GitHub)
├── notebooks/          # un notebook per passo: 01_esplorazione_dati, 02_pulizia_e_chunking, ...
└── src/
    └── config.py       # seed, dimensione campione, modelli, k, LLM, temperature
```

## Passi

1. Setup ambiente
2. Esplorazione dei dati
3. Campione di 500 paper + pulizia → MongoDB (`papers`)
4. Chunking (2–3 strategie)
5. Embedding (2–3 modelli)
6. Creazione di 100–150 domande con ground truth
7. Valutazione del retrieval (Recall@k) e scelta della configurazione
8. Generazione nei 3 modi
9. Valutazione delle risposte (LLM judge + verifica manuale)
10. Analisi dei risultati
11. Consegne: export MongoDB, codice, report, slide

## Consegne
- Export MongoDB (`mongodump`)
- Codice: retrieval, tre approcci, valutazione
- Report (4–5 pagine)
- Slide (max 10)
