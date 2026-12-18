"""Connessione a MongoDB Atlas, riusabile da tutti i notebook.

Uso:
    from src.db import get_db
    db = get_db()
    db.papers.count_documents({})

La stringa di connessione si legge SOLO dal file .env (variabile MONGODB_URI),
che è nel .gitignore: non va mai scritta nel codice né stampata.
"""
import os

from dotenv import load_dotenv
from pymongo import MongoClient

from src.config import DB_NAME, ROOT

_client = None  # un solo client per sessione: aprirne uno a ogni chiamata è lento


def get_client():
    """Restituisce il client MongoDB, creandolo alla prima chiamata."""
    global _client
    if _client is None:
        load_dotenv(ROOT / ".env")  # percorso esplicito: funziona da qualsiasi cartella
        uri = os.getenv("MONGODB_URI")
        if not uri:
            raise RuntimeError("MONGODB_URI non trovata nel file .env")
        _client = MongoClient(uri, serverSelectionTimeoutMS=8000)
        _client.admin.command("ping")  # errore subito se la connessione non funziona
    return _client


def get_db():
    """Restituisce il database del progetto (domainrag)."""
    return get_client()[DB_NAME]
