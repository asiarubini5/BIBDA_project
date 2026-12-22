"""Tutte le chiamate all'LLM del progetto passano da qui (domande, risposte, giudice).

Cosa fa:
- si collega a OpenRouter con l'SDK `openai` (stesso formato dell'API di OpenAI);
- usa sempre temperature e max_tokens da src/config.py;
- CACHE su MongoDB (collezione `llm_cache`): una richiesta già fatta non si ripaga mai;
- RETRY con attese crescenti sugli errori temporanei, al massimo `max_tentativi` volte;
- salva per ogni chiamata token, costo ed etichetta della fase, per il report.

Uso tipico:
    from src.llm import chiedi, estrai_json, crediti_rimasti, spesa_per_fase
    testo = chiedi("Rispondi solo: ok", modello="...", etichetta="prova")

SICUREZZA: la chiave si legge solo dal .env (OPENROUTER_API_KEY) e non viene mai
stampata né salvata; i messaggi di errore riportano solo tipo e codice dell'errore.
"""
import hashlib
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from src.config import MAX_TOKENS, OPENROUTER_BASE_URL, ROOT, TEMPERATURE
from src.db import get_db

COLLEZIONE_CACHE = "llm_cache"

# Errori per cui ha senso riprovare: troppe richieste, server occupato, rete, timeout
ERRORI_TEMPORANEI = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)

_client = None


def _chiave_api():
    """Legge la chiave dal .env. Non va mai stampata."""
    load_dotenv(ROOT / ".env")
    chiave = os.getenv("OPENROUTER_API_KEY")
    if not chiave:
        raise RuntimeError("OPENROUTER_API_KEY non trovata nel file .env")
    return chiave


def _get_client():
    """Client OpenRouter, creato una sola volta per sessione."""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=_chiave_api(),
            timeout=60,      # secondi massimi per una chiamata
            max_retries=0,   # i tentativi li gestiamo noi, in modo controllato
        )
    return _client


def _chiave_cache(modello, messaggi, temperature, max_tokens, json_mode, reasoning=None, provider=None):
    """Codice univoco della richiesta: richieste identiche → stesso codice → stessa risposta in cache."""
    richiesta = {
        "modello": modello,
        "messaggi": messaggi,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "json_mode": json_mode,
    }
    if reasoning is not None:  # aggiunto solo se usato: le chiavi già in cache restano valide
        richiesta["reasoning"] = reasoning
    if provider is not None:   # idem: le chiamate fatte senza provider fisso restano in cache
        richiesta["provider"] = provider
    testo = json.dumps(richiesta, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def chiedi(
    messaggi,
    modello,
    *,
    etichetta="",
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
    json_mode=False,
    reasoning=None,
    provider=None,
    usa_cache=True,
    max_tentativi=6,         # con attese 2, 4, 8, 16, 32 s: regge i limiti temporanei del provider
):
    """Manda una richiesta all'LLM e restituisce il testo della risposta.

    messaggi   : una stringa (diventa un messaggio "user") oppure una lista di
                 messaggi [{"role": "system"/"user", "content": "..."}]
    modello    : identificativo OpenRouter, es. "mistralai/mistral-small-2603"
    etichetta  : fase del progetto ("domande", "risposte", "giudice", "prova"...),
                 serve solo per sommare la spesa per fase
    json_mode  : chiede al modello una risposta in JSON (non tutti i modelli lo rispettano:
                 leggere sempre il risultato con estrai_json)
    reasoning  : impostazioni di "ragionamento" di OpenRouter, es. {"enabled": False} per
                 spegnerlo. I modelli che ragionano spendono token nascosti (pagati come output)
                 che possono esaurire max_tokens e lasciare la risposta vuota.
    provider   : instradamento di OpenRouter, es. {"order": ["deepinfra/fp8"], "allow_fallbacks": False}
                 per usare sempre lo stesso fornitore (stessi pesi e stessa quantizzazione: riproducibilità)
    usa_cache  : False solo per casi particolari (la risposta viene comunque salvata)
    """
    if not modello:
        raise ValueError("Specificare il modello (es. da src.config: MODELLO_DOMANDE)")
    if isinstance(messaggi, str):
        messaggi = [{"role": "user", "content": messaggi}]

    cache = get_db()[COLLEZIONE_CACHE]
    chiave = _chiave_cache(modello, messaggi, temperature, max_tokens, json_mode, reasoning, provider)

    # 1. Cache: se la richiesta è già stata fatta, nessuna chiamata e nessun costo
    if usa_cache:
        salvato = cache.find_one({"_id": chiave}, {"risposta": 1})
        if salvato is not None:
            return salvato["risposta"]

    # 2. Chiamata a OpenRouter
    parametri = {
        "model": modello,
        "messages": messaggi,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": {"usage": {"include": True}},  # OpenRouter restituisce anche il costo
    }
    if json_mode:
        parametri["response_format"] = {"type": "json_object"}
    if reasoning is not None:
        parametri["extra_body"]["reasoning"] = reasoning
    if provider is not None:
        parametri["extra_body"]["provider"] = provider

    client = _get_client()
    for tentativo in range(1, max_tentativi + 1):
        try:
            risposta = client.chat.completions.create(**parametri)
            break
        except ERRORI_TEMPORANEI as e:
            if tentativo == max_tentativi:
                raise RuntimeError(
                    f"Chiamata fallita dopo {max_tentativi} tentativi ({type(e).__name__})"
                ) from None
            attesa = 2 ** tentativo  # 2, 4, 8... secondi
            print(f"  {type(e).__name__}: riprovo tra {attesa} s (tentativo {tentativo}/{max_tentativi})")
            time.sleep(attesa)
        except APIError as e:
            # Errori non temporanei (modello inesistente, richiesta non valida, crediti finiti...):
            # inutile riprovare. Si riportano solo tipo e codice, mai la richiesta completa.
            codice = getattr(e, "status_code", "")
            raise RuntimeError(f"Errore OpenRouter {codice} ({type(e).__name__})") from None

    # 3. Lettura della risposta
    scelta = risposta.choices[0]
    testo = scelta.message.content or ""
    finish_reason = scelta.finish_reason
    usage = risposta.usage.model_dump() if risposta.usage else {}
    extra = risposta.model_extra or {}

    if finish_reason == "length":
        print(f"  ATTENZIONE: risposta tagliata da max_tokens={max_tokens} ({modello})")
    if not testo.strip():
        print(f"  ATTENZIONE: risposta vuota ({modello}, finish_reason={finish_reason})")

    # 4. Salvataggio in cache, con tutto quello che serve per il report
    cache.replace_one(
        {"_id": chiave},
        {
            "_id": chiave,
            "modello": modello,
            "modello_effettivo": risposta.model,      # versione restituita da OpenRouter
            "provider": extra.get("provider"),         # chi ha fatto girare il modello
            "messaggi": messaggi,
            "parametri": {"temperature": temperature, "max_tokens": max_tokens,
                          "json_mode": json_mode, "reasoning": reasoning, "provider": provider},
            "risposta": testo,
            "finish_reason": finish_reason,
            "token_input": usage.get("prompt_tokens"),
            "token_output": usage.get("completion_tokens"),
            "costo_usd": usage.get("cost"),
            "etichetta": etichetta,
            "creato": datetime.now(timezone.utc),
        },
        upsert=True,
    )
    return testo


def in_cache(lista_messaggi, modello, *, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, json_mode=False,
             reasoning=None, provider=None):
    """Per ogni richiesta della lista (stessi argomenti di chiedi): la risposta già in cache, oppure None.

    Non chiama l'LLM e fa una sola interrogazione ad Atlas: serve a contare in anticipo le chiamate
    nuove (quelle che costano).
    """
    chiavi = [_chiave_cache(modello, [{"role": "user", "content": m}] if isinstance(m, str) else m,
                            temperature, max_tokens, json_mode, reasoning, provider) for m in lista_messaggi]
    trovate = {d["_id"]: d["risposta"]
               for d in get_db()[COLLEZIONE_CACHE].find({"_id": {"$in": chiavi}}, {"risposta": 1})}
    return [trovate.get(c) for c in chiavi]


def estrai_json(testo):
    """Estrae un oggetto (o una lista) JSON dalla risposta del modello.

    Gestisce i casi tipici: JSON dentro un blocco ```json ... ```, frasi prima o dopo il JSON.
    Restituisce None se non trova un JSON valido (la riga va segnata come "da rifare").
    """
    if not testo:
        return None
    testo = re.sub(r"^```(?:json)?\s*|\s*```$", "", testo.strip())  # toglie i recinti ```json
    try:
        return json.loads(testo)
    except json.JSONDecodeError:
        pass
    # Ultimo tentativo: dal primo { (o [) all'ultima } (o ])
    for aperta, chiusa in (("{", "}"), ("[", "]")):
        inizio, fine = testo.find(aperta), testo.rfind(chiusa)
        if inizio != -1 and fine > inizio:
            try:
                return json.loads(testo[inizio : fine + 1])
            except json.JSONDecodeError:
                continue
    return None


def crediti_rimasti():
    """Limite, spesa e credito rimasto della chiave (chiamata gratuita, non consuma crediti)."""
    richiesta = urllib.request.Request(
        f"{OPENROUTER_BASE_URL}/key",
        headers={"Authorization": f"Bearer {_chiave_api()}"},
    )
    with urllib.request.urlopen(richiesta, timeout=15) as r:
        dati = json.load(r).get("data", {})
    return {
        "limite_usd": dati.get("limit"),
        "rimasti_usd": dati.get("limit_remaining"),
        "spesi_usd": dati.get("usage"),
    }


def spesa_per_fase():
    """Tabella con chiamate, token e costo per etichetta, letta da llm_cache (per il report)."""
    gruppi = get_db()[COLLEZIONE_CACHE].aggregate([
        {"$group": {
            "_id": {"etichetta": "$etichetta", "modello": "$modello"},
            "chiamate": {"$sum": 1},
            "token_input": {"$sum": "$token_input"},
            "token_output": {"$sum": "$token_output"},
            "costo_usd": {"$sum": "$costo_usd"},
        }},
    ])
    righe = [{**g["_id"], **{k: v for k, v in g.items() if k != "_id"}} for g in gruppi]
    if not righe:
        return pd.DataFrame(columns=["etichetta", "modello", "chiamate", "token_input", "token_output", "costo_usd"])
    return pd.DataFrame(righe).sort_values(["etichetta", "modello"]).reset_index(drop=True)
