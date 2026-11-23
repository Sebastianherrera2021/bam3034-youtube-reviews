"""Text cleaning, language handling and aspect tagging (Aakash's stage).

clean_text(text)    -> normalised text that keeps emojis as words
tokens(text, lang)  -> lemmatised tokens without stop words, negations kept
aspects(text)       -> list of product aspects mentioned in the comment
preprocess(df)      -> df + clean_text, lang, tokens, aspects

Lemmatisation uses spaCy (en_core_web_sm, es_core_news_sm) for English and
Spanish comments. Comments in other languages (Nepali, Hindi, Pidgin and
code-mixed text) are kept: they are tokenised without lemmatisation, because
the multilingual model and the TF-IDF classifiers can still use them, and
aspect keywords such as "battery" or "camera" often appear inside them.
"""

from __future__ import annotations

import html
import re
from functools import lru_cache

import emoji
import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[\w.\-]+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)

NEGATIONS = {
    "not", "no", "never", "neither", "nor", "n't", "without", "nothing",
    "nunca", "nada", "ni", "tampoco", "sin", "jamás", "jamas",
}

# Stop-list words that carry sentiment or intensity and are therefore kept.
SENTIMENT_KEEP = {
    "well", "very", "really", "enough",
    "bueno", "buena", "buenos", "buenas", "buen", "bien", "mal", "malo", "mala", "mejor",
    "peor", "gran", "muy", "demasiado", "poco",
}

# Bilingual aspect dictionaries (English, Spanish and common local spellings).
ASPECTS: dict[str, list[str]] = {
    "battery": ["battery", "batteries", "backup", "mah", "charging", "charger", "charge",
                "battery life", "drain", "batería", "bateria", "pila", "carga", "cargador",
                "autonomía", "autonomia"],
    "camera": ["camera", "cameras", "photo", "photos", "picture", "pictures", "selfie", "zoom",
               "telephoto", "lens", "video quality", "megapixel", "mp", "cámara", "camara",
               "cámaras", "camaras", "foto", "fotos", "fotografía", "fotografico", "fotográfico",
               "lente"],
    "price": ["price", "prices", "cost", "costly", "expensive", "cheap", "budget", "value for money",
              "worth", "afford", "precio", "precios", "caro", "cara", "barato", "barata",
              "presupuesto", "costo", "vale la pena", "dollars", "dólares", "pesos", "naira",
              "rupees", "rs", "inr", "npr", "k"],
    "performance": ["performance", "processor", "chipset", "snapdragon", "dimensity", "helio",
                    "exynos", "lag", "laggy", "lags", "smooth", "gaming", "game", "games", "fps",
                    "heating", "heat", "overheat", "overheats", "ram", "antutu", "rendimiento",
                    "procesador", "juegos", "calienta", "calentamiento", "se traba", "fluido",
                    "potente", "potencia"],
    "display": ["display", "screen", "amoled", "oled", "lcd", "refresh rate", "hz", "brightness",
                "nits", "pantalla", "brillo", "curved", "curva", "flat"],
    "design": ["design", "build quality", "built", "color", "colour", "premium", "plastic", "glass",
               "weight", "heavy", "thin", "slim", "diseño", "diseno", "acabado", "color", "bonito",
               "bonita", "pesado", "delgado", "aluminio", "titanium", "titanio"],
    "software": ["software", "update", "updates", "android", "os", "ui", "ios", "bloatware", "ads",
                 "bug", "bugs", "hyperos", "miui", "oxygenos", "one ui", "hios", "xos",
                 "actualización", "actualizacion", "actualizaciones", "sistema", "aplicaciones",
                 "apps", "anuncios"],
}
_ASPECT_RE = {
    a: re.compile(r"(?<![\w])(" + "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True))
                  + r")(?![\w])", re.IGNORECASE)
    for a, ws in ASPECTS.items()
}
# "k" and "rs" only count as price when next to a number, e.g. "25k", "rs 30000".
_PRICE_NUM_RE = re.compile(r"\b\d+(\.\d+)?\s?k\b|\b(rs|inr|npr|₹|\$|₦)\s?\d", re.IGNORECASE)


def clean_text(text) -> str:
    """Remove links, mentions, HTML entities and timestamps; emojis become words."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    t = html.unescape(str(text))
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = TIMESTAMP_RE.sub(" ", t)
    t = emoji.demojize(t, delimiters=(" ", " "))
    t = t.replace("_", " ")
    t = t.lower()
    t = REPEAT_RE.sub(r"\1\1", t)  # "muuuuy" -> "muuy", "!!!!" -> "!!"
    return SPACE_RE.sub(" ", t).strip()


@lru_cache(maxsize=2)
def _nlp(lang: str):
    import spacy
    name = {"en": "en_core_web_sm", "es": "es_core_news_sm"}[lang]
    return spacy.load(name, disable=["parser", "ner"])


def _stop_words(lang: str) -> set[str]:
    return set(_nlp(lang).Defaults.stop_words) - NEGATIONS - SENTIMENT_KEEP


def tokens(text: str, lang: str = "other") -> list[str]:
    """Lemmatised tokens for English and Spanish; plain tokens otherwise."""
    if lang in ("en", "es"):
        stop = _stop_words(lang)
        out = []
        for tok in _nlp(lang)(text):
            lemma = tok.lemma_.lower().strip()
            if not TOKEN_RE.fullmatch(lemma):
                continue
            if lemma in NEGATIONS or tok.lower_ in NEGATIONS or lemma not in stop:
                out.append("not" if tok.lower_ == "n't" else lemma)
        return out
    return [w for w in TOKEN_RE.findall(text) if len(w) > 1 or w in NEGATIONS]


def aspects(text: str) -> list[str]:
    t = text or ""
    found = []
    for a, rx in _ASPECT_RE.items():
        hits = [m.group(0).lower() for m in rx.finditer(t)]
        if a == "price":
            hits = [h for h in hits if h not in ("k", "rs", "inr", "npr")]
            if _PRICE_NUM_RE.search(t):
                hits.append("number")
        if hits:
            found.append(a)
    return found


def preprocess(df: pd.DataFrame, lang_col: str = "language_auto") -> pd.DataFrame:
    out = df.copy()
    out["clean_text"] = out["text"].map(clean_text)
    out["lang"] = out[lang_col] if lang_col in out else "other"
    out["tokens"] = [" ".join(tokens(t, l)) for t, l in zip(out["clean_text"], out["lang"])]
    out["aspects"] = out["clean_text"].map(lambda t: ";".join(aspects(t)))
    return out
