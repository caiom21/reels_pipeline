# 🎥 RealESRGAN Pipeline — Telegram Bot

Bot de upscale e restauração de vídeos/imagens via Telegram.

## ✨ Features

- **Detecta orientação automática**: vertical → 1080×1920 (Reels), horizontal → 1920×1080
- **Estabilização de câmera**: vídeo estável e cinematográfico (vidstab 2 passes)
- **Interpolação para 60fps**: vídeo suave via minterpolate
- **Correção de cor**: saturação, contraste e brilho equilibrados
- **Nitidez**: unsharp mask em imagem e vídeo
- **Redução de ruído de áudio**: filtro afftdn sem matar a voz
- **Pipeline otimizado para CPU**: funciona em notebook sem GPU

## 📂 Estrutura

```
├── main.py                # Entry point do bot
├── config.py              # Configurações (limites, paths, usuários)
├── iniciar_bot.sh         # Script de inicialização
├── .gitignore
├── pipeline/
│   ├── processor.py       # Pipeline principal (imagem + vídeo)
│   ├── upscaler.py        # RealESRGAN ONNX + correção de cor
│   └── video.py           # Helpers FFmpeg
└── bot/
    └── handlers.py        # Handlers Telegram
```

## ⚙️ Instalação

```bash
# 1. Clone
git clone https://github.com/caiom21/reels_pipeline.git
cd reels_pipeline

# 2. Dependências do sistema
sudo apt install ffmpeg python3-venv

# 3. Virtual env
python3 -m venv venv
source venv/bin/activate
pip install python-telegram-bot python-dotenv pillow numpy onnxruntime

# 4. Modelos ONNX
# Baixe os reais e coloque em ~/reels_pipeline/models/
# - realesrgan-x4plus.onnx
# - realesrgan-x2plus.onnx

# 5. Configuração
cp .env.example .env
# Edite .env com seu BOT_TOKEN
```

## 🚀 Uso

```bash
# Iniciar bot
bash iniciar_bot.sh

# Ou direto
source venv/bin/activate && python main.py
```

Envie uma foto ou vídeo para o bot no Telegram.

## 🔧 Pipeline de Vídeo

| Etapa | O que faz | Motor |
|-------|-----------|-------|
| 1. Detect shake | Analisa tremor frame a frame | vidstabdetect |
| 2. Stabilize + upscale | Estabiliza + 1080p + cor + nitidez | vidstabtransform + lanczos |
| 3. FPS 60 + final | Interpola 60fps + reencode | minterpolate + libx264 (CRF 15) |

Audio: `afftdn` (redução de ruído espectral, -20dB).

## ⚡ Requisítos mínimos

- Python 3.10+
- FFmpeg 5.0+ (com `libx264`, `vidstab`, `afftdn`)
- 2 GB RAM
- CPU moderno (Intel i3+ / Ryzen 3+)
- GPU: **não necessária** (roda em CPU)

## 📝 Licença

MIT
