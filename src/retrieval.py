"""Retrieval semantico in numpy: caricamento di chunk ed embedding, ricerca top-k, rilevanza.

Usato da `retrieval_evaluation.ipynb` (scelta della configurazione) e poi dalla generazione
delle risposte (passo 8), così chunk ed embedding si leggono sempre allo stesso modo.

Convenzioni (le stesse di `data_embedding.ipynb`):
- embedding normalizzati L2 → la similarità coseno è un prodotto scalare;
- stesso modello, stessa revisione dei pesi e stesso `max_seq_length` per chunk e domande;
- prefisso di bge SOLO sulle domande, mai sui chunk;
- le posizioni dei chunk (`word_start`, `word_end` esclusa) sono indici di parola in
  `text_clean.split()`, come le posizioni delle evidence delle domande.
"""
import json

import numpy as np
import pandas as pd

from src.config import DATA_DIR

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MODELLI = {
    "minilm": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "prefisso": ""},
    "bge-small": {"repo": "BAAI/bge-small-en-v1.5", "prefisso": BGE_QUERY_PREFIX},
}


def carica_chunk(strategia):
    """Chunk di una strategia, nell'ordine del Parquet (lo stesso delle righe degli embedding)."""
    return pd.read_parquet(DATA_DIR / f"chunks_{strategia}.parquet").reset_index(drop=True)


def carica_embedding(strategia, modello, chunks=None):
    """Matrice degli embedding + metadata. Controlla che l'ordine coincida con i chunk."""
    radice = DATA_DIR / f"emb_{strategia}__{modello}"
    E = np.load(f"{radice}.npy", allow_pickle=False)
    ids = json.loads(open(f"{radice}_chunk_ids.json", encoding="utf-8").read())
    meta = json.loads(open(f"{radice}_metadata.json", encoding="utf-8").read())
    if chunks is not None:
        assert ids == chunks.chunk_id.tolist(), f"ordine dei chunk diverso da emb_{strategia}__{modello}"
    assert E.shape[0] == len(ids)
    return E, meta


def carica_modello(modello, revisione, max_seq_length, device=None):
    """Modello di embedding con la stessa revisione dei pesi e lo stesso limite usati per i chunk."""
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(MODELLI[modello]["repo"], revision=revisione, device=device)
    m.max_seq_length = max_seq_length
    m.eval()
    return m


def embedding_testi(m, testi, prefisso="", batch_size=32):
    """Embedding normalizzati in float32 (il prefisso si usa solo per le domande con bge)."""
    E = m.encode([prefisso + t for t in testi], batch_size=batch_size, convert_to_numpy=True,
                 normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(E, dtype=np.float32)


def cerca(E, Q, n=100, maschera=None):
    """Top-n chunk per ogni domanda: (indici, punteggi), ordinati dal più simile.

    E: matrice dei chunk (n_chunk × d), Q: matrice delle domande (n_domande × d), entrambe normalizzate.
    maschera: opzionale, booleana (n_domande × n_chunk); i chunk a False vengono esclusi.
    """
    S = Q @ E.T
    if maschera is not None:
        S = np.where(maschera, S, -np.inf)
    n = min(n, S.shape[1])
    idx = np.argpartition(-S, n - 1, axis=1)[:, :n]
    ordine = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
    idx = np.take_along_axis(idx, ordine, axis=1)
    return idx, np.take_along_axis(S, idx, axis=1)


def sovrapposizione(inizio, fine, a, b):
    """Parole in comune tra i chunk [inizio, fine) e lo span [a, b) (vettoriale su inizio/fine)."""
    return np.clip(np.minimum(fine, b) - np.maximum(inizio, a), 0, None)


def ranghi_span(top, chunks, paper_id, spans, soglia=0.5):
    """Per ogni span dell'evidence, il rango (da 1) del primo chunk rilevante nella lista `top`.

    Un chunk è rilevante per uno span se è dello stesso paper e:
    - soglia=None → regola rigida: contiene lo span intero;
    - soglia=0.5  → regola morbida: contiene almeno metà delle parole dello span.
    Restituisce np.inf se nessun chunk della lista è rilevante.
    """
    stesso = chunks.paper_id.to_numpy()[top] == paper_id
    inizio = chunks.word_start.to_numpy()[top]
    fine = chunks.word_end.to_numpy()[top]
    ranghi = []
    for a, b in spans:
        if soglia is None:
            ok = stesso & (inizio <= a) & (fine >= b)
        else:
            ok = stesso & (sovrapposizione(inizio, fine, a, b) >= soglia * (b - a))
        pos = np.flatnonzero(ok)
        ranghi.append(pos[0] + 1 if len(pos) else np.inf)
    return ranghi


def rango_paper(top, chunks, paper_id):
    """Rango (da 1) del primo chunk del paper giusto nella lista `top` (np.inf se assente)."""
    pos = np.flatnonzero(chunks.paper_id.to_numpy()[top] == paper_id)
    return pos[0] + 1 if len(pos) else np.inf
