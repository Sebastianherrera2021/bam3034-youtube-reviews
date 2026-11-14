"""Project settings shared by every stage of the pipeline.

Edit the values here instead of inside the scripts, so the whole team works
with the same markets, brands and targets.
"""

from pathlib import Path

# --- Folders ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # one .jsonl file per video (resumable)
LOG_DIR = DATA_DIR / "logs"           # API errors and quota use, never mixed with the data
CHANNELS_CSV = ROOT / "channels.csv"  # input: channels chosen per market
CANDIDATES_CSV = DATA_DIR / "videos_candidates.csv"  # output of find_videos.py
VIDEOS_CSV = ROOT / "videos.csv"      # input of collect.py (reviewed by the team)
RAW_COMMENTS_CSV = DATA_DIR / "raw_comments.csv"     # hand-off file for Aakash
DATA_CARD_MD = DATA_DIR / "data_card.md"

# --- Markets ---------------------------------------------------------------
# region = ISO code passed to the API; macro_region = level used in the report.
MARKETS = {
    "india":    {"region": "IN", "macro_region": "South Asia",    "languages": ["en"]},
    "nepal":    {"region": "NP", "macro_region": "South Asia",    "languages": ["en"]},
    "colombia": {"region": "CO", "macro_region": "Latin America", "languages": ["es"]},
    "nigeria":  {"region": "NG", "macro_region": "West Africa",   "languages": ["en"]},
}

# --- Collection targets ----------------------------------------------------
TARGET_PER_MARKET = 2000      # proposal: about 2,000 comments per market
VIDEOS_PER_MARKET = 12        # how many videos find_videos.py pre-selects
MAX_SHARE_PER_VIDEO = 0.25    # no single video may give more than 25% of a market
MIN_COMMENTS_PER_VIDEO = 40   # skip videos with too few comments
MIN_PUBLISHED = "2022-01-01"  # older reviews describe phones no longer sold
UPLOADS_TO_SCAN = 300         # recent uploads checked per channel
INCLUDE_REPLIES = True        # replies are opinions too; flagged with is_reply

# --- Brands ----------------------------------------------------------------
# Canonical brand -> words that identify it in a video title or a comment.
BRANDS = {
    "Samsung":  ["samsung", "galaxy"],
    "Apple":    ["apple", "iphone"],
    "Xiaomi":   ["xiaomi", "redmi", "poco", "mi"],
    "Tecno":    ["tecno", "camon", "pova", "phantom", "spark"],
    "Infinix":  ["infinix", "hot", "zero", "note"],
    "itel":     ["itel"],
    "Oppo":     ["oppo", "reno"],
    "Vivo":     ["vivo", "iqoo"],
    "Realme":   ["realme", "narzo"],
    "OnePlus":  ["oneplus", "nord"],
    "Motorola": ["motorola", "moto"],
    "Google":   ["pixel"],
    "Honor":    ["honor"],
    "Huawei":   ["huawei"],
    "Nothing":  ["nothing phone", "cmf phone"],
    "Nokia":    ["nokia"],
    "ZTE":      ["zte", "nubia", "redmagic"],
}
# Aliases that are also ordinary words. They only decide the brand when no
# strong alias (a real brand or line name) appears, so "note" alone in
# "Redmi Note 15" still gives Xiaomi.
WEAK_ALIASES = {"mi", "hot", "zero", "note", "spark", "moto", "reno", "nord"}

# Words that mark a video as a phone review (English and Spanish).
REVIEW_KEYWORDS = [
    "review", "unboxing", "hands on", "hands-on", "first impression", "camera test",
    "battery test", "vs", "long term", "after", "full", "worth it", "buy or",
    "reseña", "review en español", "análisis", "analisis", "prueba", "unboxing",
    "primeras impresiones", "comparativa", "vale la pena", "lo bueno y lo malo",
]

# --- API quota -------------------------------------------------------------
DAILY_QUOTA = 10_000          # default free quota per Google Cloud project
QUOTA_COST = {"search": 100}  # every other endpoint we call costs 1 unit
