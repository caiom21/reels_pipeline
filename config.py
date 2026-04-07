import os
from dotenv import load_dotenv

load_dotenv()

# ── Bot ───────────────────────────────
BOT_TOKEN = os.getenv("BOT_TOKEN", "")

# ── Usuários autorizados (vazio = aberto) ─
AUTHORIZED_USERS = [6311913020, 7959204271]

# ── Paths ─────────────────────────────
BASE_DIR   = os.path.expanduser("~/reels_pipeline")
MODELS_DIR = os.path.join(BASE_DIR, "models")
TEMP_DIR   = os.path.join(BASE_DIR, "temp")
INPUT_DIR  = os.path.join(TEMP_DIR, "input")
OUTPUT_DIR = os.path.join(TEMP_DIR, "output")
FRAMES_DIR = os.path.join(TEMP_DIR, "frames")
LOGS_DIR   = os.path.join(BASE_DIR, "logs")

for d in [INPUT_DIR, OUTPUT_DIR, FRAMES_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Resolução alvo ─────────────────
# Detecta orientação automaticamente:
#   Video horizontal/normal → 1920x1080
#   Video vertical (reels)  → 1080x1920
FHD_W = 1920
FHD_H = 1080

# ── Upscale IA (imagens) ────────────
TILE_SIZE           = 128
TILE_PAD            = 10
IMAGE_UPSCALE_SCALE = 4

# ── Limites ─────────────────────────
MAX_FILE_SIZE_MB    = 50
MAX_VIDEO_DURATION  = 60   # segundos

# ── FPS alvo ─────────────────────────
FPS_TARGET          = 60

# ── Modelos ONNX ────────────────────
MODELS = {
    4: os.path.join(MODELS_DIR, "realesrgan_x4plus.onnx"),
    2: os.path.join(MODELS_DIR, "realesrgan_x2plus.onnx"),
}
