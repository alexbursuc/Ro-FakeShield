"""
Constante globale pentru pipeline-ul de antrenare.
"""

from pathlib import Path

# Cai
PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
FACTUAL_JSON = PROJECT_ROOT / "src" / "data" / "factual" / "scraped" / "factual_articles.json"
RESULTS_DIR = PROJECT_ROOT / "src" / "training" / "results"

# Modele disponibile (alias -> HuggingFace model ID)
# Comparatie pe doua axe: monolingv (RO) vs multilingv, si base vs large.
# Toate sunt encodere compatibile AutoModelForSequenceClassification.
MODELS = {
    # BASE - monolingv RO
    "ro-bert": "dumitrescustefan/bert-base-romanian-cased-v1",   # 125M, cased
    "ro-bert-2": "readerbench/RoBERT-base",                      # 114M, uncased
    "ro-bert-tweet": "Iulian277/ro-bert-tweet",                  # 125M, domeniu=tweets
    # BASE - multilingv
    "xlm-roberta": "xlm-roberta-base",                           # 270M
    "mdeberta": "microsoft/mdeberta-v3-base",                    # 86M backbone (+250K vocab)
    "mbert": "bert-base-multilingual-cased",                     # 179M, baseline
    # EXTRA - arhitectura ModernBERT, multilingv (cere transformers >= 4.48;
    # nu face parte din scenariile 3v3, ruleaza doar explicit cu --models)
    "mmbert": "jhu-clsp/mmBERT-base",                            # 307M (256K vocab Gemma2)
    # LARGE - monolingv RO
    "ro-bert-large": "readerbench/RoBERT-large",                 # 341M, singurul large general
    "ro-bert-tweet-large": "Iulian277/ro-bert-tweet-large",      # 354M, domeniu=tweets
    "jurbert-large": "readerbench/jurBERT-large",                # 338M, domeniu=juridic
    # LARGE - multilingv
    "xlm-roberta-large": "xlm-roberta-large",                    # 550M
    "infoxlm-large": "microsoft/infoxlm-large",                  # 550M, drop-in XLM-R
    "rembert": "google/rembert",                                 # 559M la fine-tune
}

# Metadate per model - pentru gruparea in analiza (mono vs multi, base vs large)
# si pentru a marca modelele cu domeniu nepotrivit (tweets/juridic) ca limitare.
MODEL_INFO: dict[str, dict] = {
    "ro-bert":              {"group": "mono",  "size": "base",  "domain": "general"},
    "ro-bert-2":            {"group": "mono",  "size": "base",  "domain": "general"},
    "ro-bert-tweet":        {"group": "mono",  "size": "base",  "domain": "tweets"},
    "xlm-roberta":          {"group": "multi", "size": "base",  "domain": "general"},
    "mdeberta":             {"group": "multi", "size": "base",  "domain": "general"},
    "mbert":                {"group": "multi", "size": "base",  "domain": "general"},
    "mmbert":               {"group": "multi", "size": "base",  "domain": "general"},
    "ro-bert-large":        {"group": "mono",  "size": "large", "domain": "general"},
    "ro-bert-tweet-large":  {"group": "mono",  "size": "large", "domain": "tweets"},
    "jurbert-large":        {"group": "mono",  "size": "large", "domain": "legal"},
    "xlm-roberta-large":    {"group": "multi", "size": "large", "domain": "general"},
    "infoxlm-large":        {"group": "multi", "size": "large", "domain": "general"},
    "rembert":              {"group": "multi", "size": "large", "domain": "general"},
}

# Scenarii de comparatie - 3 monolingve vs 3 multilingve, pe fiecare nivel de scala.
SCENARIOS: dict[str, list[str]] = {
    "base":  ["ro-bert", "ro-bert-2", "ro-bert-tweet",
              "xlm-roberta", "mdeberta", "mbert"],
    "large": ["ro-bert-large", "ro-bert-tweet-large", "jurbert-large",
              "xlm-roberta-large", "infoxlm-large", "rembert"],
}

# Etichete - normalizare la 3 clase

# Etichete brute -> clasa normalizata
LABEL_NORMALIZATION: dict[str, str] = {
    # REAL
    "ADEVĂRAT": "REAL",
    "Adevărat": "REAL",
    # PARTIAL
    "PARȚIAL ADEVĂRAT": "PARTIAL",
    "Parțial Adevărat": "PARTIAL",
    "PARȚIAL FALS": "PARTIAL",
    "PARTIAL FALS": "PARTIAL",
    "TRUNCHIAT": "PARTIAL",
    "CONȚINUT PARȚIAL FALS": "PARTIAL",
    "LIPSĂ CONTEXT": "PARTIAL",
    "CONTEXT LIPSĂ": "PARTIAL",
    # FALS
    "FALS": "FALS",
    "FAL.S": "FALS",
    "CONȚINUT FALS": "FALS",
    "CONȚINUT ÎNȘELĂTOR": "FALS",
    "FOTOGRAFIE TRUCATĂ": "FALS",
    "ADEVĂRAT ȘI FALS": "FALS",     # continut mixt -> tratat ca fals
}

# Etichete ambigue sau prea rare - eliminate din dataset
LABELS_TO_DROP: set[str] = {
    "UNKNOWN",
    "IMPOSIBIL DE VERIFICAT",
    "DECIDEȚI VOI",
    "ÎN CURS DE VERIFICARE",
    "(PREZIDENȚIALE) ÎN AFARA MANDATULUI",
    "(PREZIDENȚIALE) NUMAI CU SPRIJIN INSTITUȚIONAL",
    "(PREZIDENȚIALE) ÎN MANDAT",
}

# Mapare clasa -> index numeric (3 clase)
LABEL2ID: dict[str, int] = {"REAL": 0, "PARTIAL": 1, "FALS": 2}
ID2LABEL: dict[int, str] = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS: int = 3

# Etichete - normalizare la 2 clase (REAL vs FAKE)
# Tot ce nu e complet adevarat = FAKE (inclusiv PARTIAL)

LABEL_NORMALIZATION_2CLASS: dict[str, str] = {
    # REAL
    "ADEVĂRAT": "REAL",
    "Adevărat": "REAL",
    # FAKE - tot ce nu e verificat ca adevarat
    "PARȚIAL ADEVĂRAT": "FAKE",
    "Parțial Adevărat": "FAKE",
    "PARȚIAL FALS": "FAKE",
    "PARTIAL FALS": "FAKE",
    "TRUNCHIAT": "FAKE",
    "CONȚINUT PARȚIAL FALS": "FAKE",
    "LIPSĂ CONTEXT": "FAKE",
    "CONTEXT LIPSĂ": "FAKE",
    "FALS": "FAKE",
    "FAL.S": "FAKE",
    "CONȚINUT FALS": "FAKE",
    "CONȚINUT ÎNȘELĂTOR": "FAKE",
    "FOTOGRAFIE TRUCATĂ": "FAKE",
    "ADEVĂRAT ȘI FALS": "FAKE",
}

LABEL2ID_2CLASS: dict[str, int] = {"REAL": 0, "FAKE": 1}
ID2LABEL_2CLASS: dict[int, str] = {v: k for k, v in LABEL2ID_2CLASS.items()}
NUM_LABELS_2CLASS: int = 2


# Functie helper: obtine configuratia pentru N clase

def get_label_config(num_classes: int = 3) -> dict:
    """Returneaza (normalization, label2id, id2label, num_labels) pentru N clase."""
    if num_classes == 2:
        return {
            "normalization": LABEL_NORMALIZATION_2CLASS,
            "label2id": LABEL2ID_2CLASS,
            "id2label": ID2LABEL_2CLASS,
            "num_labels": NUM_LABELS_2CLASS,
        }
    return {
        "normalization": LABEL_NORMALIZATION,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "num_labels": NUM_LABELS,
    }

# Hiperparametri impliciti
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_LENGTH = 512
DEFAULT_LR = 2e-5
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_SEED = 42
DEFAULT_TEXT_FIELD = "full_text"

# Proportii split (suma = 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
