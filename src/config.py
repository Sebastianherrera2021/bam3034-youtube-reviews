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
# region = default country (ISO code); countries = countries whose channels may
# be discovered for the market; macro_region = level used in the report.
# discovery = YouTube searches (100 quota units each) run in every country of
# the market to find more local review channels; empty means channels.csv only.
MARKETS = {
    "india": {"region": "IN", "countries": ["IN"], "macro_region": "South Asia",
              "languages": ["en"], "discovery": []},
    "nepal": {"region": "NP", "countries": ["NP"], "macro_region": "South Asia",
              "languages": ["en"],
              "discovery": ["mobile review nepal", "phone review price in nepal",
                            "smartphone review nepali", "unboxing nepal mobile"]},
    "latin_america": {"region": "CO", "countries": ["CO", "MX", "AR", "CL", "PE"],
                      "macro_region": "Latin America", "languages": ["es"],
                      "discovery": ["reseña celular", "review celular en español",
                                    "análisis smartphone"]},
    "nigeria": {"region": "NG", "countries": ["NG"], "macro_region": "West Africa",
                "languages": ["en"], "discovery": []},
}
DISCOVERED_PER_MARKET = 10    # largest new channels kept per market
MIN_SUBSCRIBERS = 5_000       # discovered channels smaller than this are skipped

# --- Collection targets ----------------------------------------------------
TARGET_PER_MARKET = 2000      # proposal: about 2,000 comments per market
VIDEOS_PER_MARKET = 16        # how many videos find_videos.py pre-selects
MAX_SHARE_PER_VIDEO = 0.25    # no single video may give more than 25% of a market
MAX_SHARE_PER_CHANNEL = 0.35  # no channel may give more than 35% of a market,
                              # unless the market cannot reach its target otherwise
MIN_COMMENTS_PER_VIDEO = 40   # skip videos with too few comments
MIN_PUBLISHED = "2022-01-01"  # older reviews describe phones no longer sold
UPLOADS_TO_SCAN = 300         # recent uploads checked per channel
INCLUDE_REPLIES = True        # replies are opinions too; flagged with is_reply

# --- Brands ----------------------------------------------------------------
# Canonical brand -> words that identify it in a video title or a comment.
BRANDS = {
    "Samsung":  ["samsung", "galaxy"],
    "Apple":    ["apple", "iphone"],
    "Xiaomi":   ["xiaomi", "redmi", "poco"],   # not "mi": it is "my" in Spanish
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
WEAK_ALIASES = {"hot", "zero", "note", "spark", "moto", "reno", "nord"}

# Words that mark a video as NOT a phone review (accessories, other devices,
# services), checked in the title in English and Spanish.
NON_PHONE_KEYWORDS = [
    "buds", "earbuds", "airpods", "headphones", "audífonos", "audifonos", "auriculares",
    "watch", "smartwatch", "reloj", "band ", "tablet", "ipad", "laptop", "macbook", "notebook",
    "ps5", "playstation", "xbox", "nintendo", "consola", "tv", "televisor", "monitor",
    "music", "spotify", "netflix", "charger", "cargador", "power bank", "speaker", "parlante",
]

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
