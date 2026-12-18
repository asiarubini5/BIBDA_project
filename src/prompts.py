"""Tutti i prompt del progetto in un unico posto (domande, poi risposte e giudice).

I prompt sono in inglese come i paper. Ogni funzione restituisce la lista di messaggi
da passare a `src.llm.chiedi`. Se si cambia anche una sola parola di un prompt, la cache
non vale più per quel prompt (la chiave della cache dipende dal testo dei messaggi):
le chiamate vengono rifatte e pagate di nuovo.
"""
from src.config import MAX_PAROLE_EVIDENCE

# ---------------------------------------------------------------------------
# Domande puntuali: da un passaggio di ~150 parole (finestra neutra)
# ---------------------------------------------------------------------------
SYSTEM_DOMANDA_PUNTUALE = f"""You create evaluation questions for a question-answering system over a \
collection of 500 scientific papers. You receive ONE passage (about 150 words) taken from one paper. \
The text is lowercased and mathematical formulas are replaced by [formula].

Write ONE question that:
1. can be answered using only this passage;
2. is self-contained: someone searching a collection of 500 papers must be able to find this \
passage from the question alone. Name the specific method, object, dataset or quantity. \
NEVER write "this paper", "the authors", "this study", "this section", "the proposed method", \
"the figure", "the table" or similar references;
3. asks for a specific fact (a value, a name, a definition, a result, a reason), not for an \
opinion or a summary;
4. does not depend on content shown as [formula];
5. is rephrased in your own words: do not copy a whole sentence of the passage into the question.

If the passage is not suitable (mostly formulas, references, acknowledgements, too vague), \
return only: {{"skip": true, "reason": "..."}}

Otherwise return only this JSON object:
{{
  "question": "...",
  "answer": "short answer, 1-2 sentences",
  "key_points": ["fact 1", "fact 2"],
  "evidence": "the sentence(s) of the passage that contain the answer, copied EXACTLY word for word, \
at most 2 sentences and at most {MAX_PAROLE_EVIDENCE} words",
  "type": "numeric | definition | method | result | reason"
}}
key_points: 1 to 3 short facts that a correct answer must contain."""


def messaggi_domanda_puntuale(passaggio):
    """Messaggi per generare una domanda puntuale da un passaggio."""
    return [
        {"role": "system", "content": SYSTEM_DOMANDA_PUNTUALE},
        {"role": "user", "content": f"Passage:\n<<<\n{passaggio}\n>>>"},
    ]


# ---------------------------------------------------------------------------
# Domande di sintesi: dal paper intero
# ---------------------------------------------------------------------------
SYSTEM_DOMANDA_SINTESI = f"""You create evaluation questions for a question-answering system over a \
collection of 500 scientific papers. You receive the FULL TEXT of one paper. \
The text is lowercased and mathematical formulas are replaced by [formula].

Write ONE question that:
1. requires combining information from at least two DIFFERENT parts of the paper \
(for example the problem and the solution, the method and the results, a choice and its reason);
2. is self-contained: someone searching a collection of 500 papers must be able to understand \
which topic it refers to from the question alone. Name the specific method, object, dataset or \
quantity. NEVER write "this paper", "the authors", "this study", "the proposed method" or similar;
3. can be answered using only the paper, without outside knowledge;
4. does not depend on content shown as [formula].

Return only this JSON object:
{{
  "question": "...",
  "answer": "answer of 2-4 sentences",
  "key_points": ["fact 1", "fact 2", "fact 3"],
  "evidence": ["quote 1", "quote 2"],
  "type": "method-result | problem-solution | comparison | cause-effect"
}}
key_points: 2 to 4 short facts that a correct answer must contain.
evidence: 2 or 3 quotes copied EXACTLY word for word from the paper, each at most \
{MAX_PAROLE_EVIDENCE} words, taken from different parts of the paper (not from the same paragraph). \
Together they must contain the whole answer. Copy each quote as one continuous piece of the text: \
never shorten it with "..." and never rewrite formulas (keep [formula] exactly as it appears)."""


def messaggi_domanda_sintesi(testo_paper):
    """Messaggi per generare una domanda di sintesi dal paper intero."""
    return [
        {"role": "system", "content": SYSTEM_DOMANDA_SINTESI},
        {"role": "user", "content": f"Paper:\n<<<\n{testo_paper}\n>>>"},
    ]


# ---------------------------------------------------------------------------
# Domande senza risposta: dal paper intero, "quasi giuste"
# ---------------------------------------------------------------------------
# Risposta di riferimento fissa: l'unico comportamento corretto è astenersi.
RISPOSTA_SENZA_RISPOSTA = "The documents do not contain this information."

SYSTEM_DOMANDA_SENZA_RISPOSTA = f"""You create evaluation questions for a question-answering system over a \
collection of 500 scientific papers. You receive the FULL TEXT of one paper. \
The text is lowercased and mathematical formulas are replaced by [formula].

Write ONE question that the paper does NOT answer, but that looks very close to it:
1. it is about the same specific topic and uses the same terminology as the paper (name the \
specific method, object, dataset or quantity), so that a search engine would retrieve passages \
of this paper for it;
2. it asks for a specific detail of THIS study that the paper never reports. Do NOT ask for \
numerical values: in this text numbers are often hidden in [formula], tables or figures. Ask instead \
for a NON-numerical detail that is not given anywhere in the text, for example: an experimental or \
computational setting (software, instrument, dataset, sample, procedure), a comparison that was \
not made, a reason or justification that is not given, or an effect that was not examined;
3. it cannot be answered from general knowledge or textbooks: the only possible source of the \
answer would be this study, and the study does not contain it;
4. it is self-contained (NEVER write "this paper", "the authors", "this study" or similar) and its \
premises are consistent with the paper: do not invent false facts about the study;
5. it does not ask for values hidden in [formula], nor for content that the paper places in tables, \
figures or appendices not included in the text: ask for something the study genuinely does not report.

Read the whole paper carefully and make sure the answer is really absent.

Return only this JSON object:
{{
  "question": "...",
  "why_unanswerable": "what is missing from the paper, in one sentence",
  "closest_evidence": "the passage of the paper closest to the question, copied EXACTLY word for \
word as one continuous piece (no '...'), at most {MAX_PAROLE_EVIDENCE} words",
  "type": "missing-setting | missing-procedure | missing-comparison | missing-reason"
}}"""


def messaggi_domanda_senza_risposta(testo_paper):
    """Messaggi per generare una domanda senza risposta, vicina al contenuto del paper."""
    return [
        {"role": "system", "content": SYSTEM_DOMANDA_SENZA_RISPOSTA},
        {"role": "user", "content": f"Paper:\n<<<\n{testo_paper}\n>>>"},
    ]


# Espressioni vietate nella domanda (controllo automatico dopo la generazione)
ESPRESSIONI_VIETATE = [
    "this paper", "the paper", "the authors", "this study", "this work", "this article",
    "this section", "the proposed", "the figure", "the table", "the passage", "fig.",
]
