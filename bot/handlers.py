import os
import logging
import asyncio
from PIL import Image
import numpy as np

from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode

from config import INPUT_DIR, OUTPUT_DIR, MAX_FILE_SIZE_MB, MAX_VIDEO_DURATION
from config import AUTHORIZED_USERS
from pipeline.processor import process_image, process_video, ProcessingError

logger = logging.getLogger(__name__)


def is_authorized(user_id: int) -> bool:
    if not AUTHORIZED_USERS:
        return True
    return user_id in AUTHORIZED_USERS


# ── Comandos ──────────────────────────────────────────────────

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not is_authorized(user.id):
        await update.message.reply_text("❌ Você não está autorizado a usar este bot.")
        return
    await update.message.reply_text(
        "👋 *Bot de Upscale — Full HD*\n\n"
        "Envie foto ou vídeo e receba em qualidade profissional!\n\n"
        "📸 Imagens: upscale + nitidez + cores naturais\n"
        f"🎬 Vídeos: upscale + estabilização + 60fps (máx {MAX_VIDEO_DURATION}s / {MAX_FILE_SIZE_MB}MB)\n\n"
        "✨ O que faço:\n"
        "  • Upscale lanczos de alta qualidade\n"
        "  • Estabilização de câmera (vídeo)\n"
        "  • Interpolação para 60fps\n"
        "  • Cores naturais e contraste melhorado\n"
        "  • Detecta vertical/horizontal automaticamente",
        parse_mode=ParseMode.MARKDOWN
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📖 *Como funciona:*\n\n"
        "📸 *Imagens:*\n"
        "• Pequena → IA 4x → FHD\n"
        "• Média → IA 2x → FHD\n"
        "• Grande → resize → FHD\n\n"
        "🎬 *Vídeos:*\n"
        "• Upscale lancazos + cor + nitidez\n"
        "• Mantém proporção original\n"
        "• Preserva áudio\n\n"
        "💡 Envie como *arquivo* para evitar\n"
        "compressão do Telegram!\n\n"
        "🔄 Detecta vertical/horizontal auto",
        parse_mode=ParseMode.MARKDOWN
    )


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    import onnxruntime as ort
    from config import MODELS

    providers = ort.get_available_providers()
    gpu = "CUDAExecutionProvider" in providers
    models_ok = all(os.path.exists(p) for p in MODELS.values())

    await update.message.reply_text(
        f"📊 *Status:*\n\n"
        f"  🤖 Modelos: {'✅' if models_ok else '❌'}\n"
        f"  🖥️  GPU: {'✅' if gpu else '❌ CPU'}\n"
        f"  🎯 Target: FHD / vertical FHD\n"
        f"  🔧 CPU threads: {os.cpu_count()}",
        parse_mode=ParseMode.MARKDOWN
    )


# ── Helpers ───────────────────────────────────────────────────

def _get_ext_from_document(doc) -> str | None:
    fname = doc.file_name or ""
    ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
    return ext if ext in ("jpg", "jpeg", "png", "webp", "bmp") else None


# ── Handler de FOTO ───────────────────────────────────────────

async def handle_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not is_authorized(user.id):
        return
    logger.info(f"📸 Imagem de {user.id} ({user.first_name})")

    if update.message.photo:
        photo = update.message.photo[-1]
        file_id = photo.file_id
        size    = photo.file_size or 0
        ext     = "jpg"
    elif update.message.document:
        doc     = update.message.document
        file_id = doc.file_id
        size    = doc.file_size or 0
        ext = _get_ext_from_document(doc)
        if not ext:
            await update.message.reply_text("❌ Formato não suportado. Envie jpg/png/webp/bmp.")
            return
    else:
        return

    size_mb = size / 1e6
    if size_mb > MAX_FILE_SIZE_MB:
        await update.message.reply_text(
            f"❌ Grande demais: {size_mb:.1f}MB (máx {MAX_FILE_SIZE_MB}MB)"
        )
        return

    status_msg = await update.message.reply_text(
        "⬇️ Baixando imagem...",
        reply_to_message_id=update.message.message_id
    )

    uid = f"{user.id}_{file_id[-8:]}"
    input_path = os.path.join(INPUT_DIR,  f"{uid}.{ext}")
    out_path   = os.path.join(OUTPUT_DIR, f"{uid}_fhd.png")

    try:
        # Download
        file = await ctx.bot.get_file(file_id)
        await file.download_to_drive(input_path)

        img = Image.open(input_path).convert("RGB")
        w, h = img.size

        await status_msg.edit_text(
            f"🔬 *Processando...*\n\n"
            f"📥 Input: `{w}x{h}`\n"
            f"⏳ Aguarde...",
            parse_mode=ParseMode.MARKDOWN
        )

        loop = asyncio.get_event_loop()

        def run():
            arr, info = process_image(np.array(img))
            Image.fromarray(arr).save(out_path, format="PNG", optimize=False)
            return info

        info = await loop.run_in_executor(None, run)
        logger.info(f"✅ Upscale OK: {info}")

        lb = "com letterbox" if info.get("letterbox") else "sem letterbox"
        caption = (
            "✅ <b>Processado!</b>\n\n"
            f"📥 Input:    <code>{info['input_size']}</code>\n"
            f"🔬 Upscale:  <code>{info['after_upscale']}</code>\n"
            f"📤 Final:    <code>{info['final_size']}</code>\n"
            f"📐 Formato:  {info.get('orientation', '')} ({lb})\n"
            f"🎨 Cor:      {info['color_filter']}\n"
            f"⚙️ Método:   {info['action']}"
        )

        await status_msg.edit_text("📤 Enviando...")

        with open(out_path, "rb") as f:
            await ctx.bot.send_document(
                chat_id=update.effective_chat.id,
                document=f,
                filename="upscale_full_hd.png",
                caption=caption,
                parse_mode=ParseMode.HTML,
            )

        await status_msg.delete()

    except Exception as e:
        logger.exception("Erro no handle_photo")
        try:
            await status_msg.edit_text(f"❌ Erro: {e}")
        except:
            await update.message.reply_text(f"❌ Erro: {e}")
    finally:
        for p in [input_path, out_path]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except:
                    pass


# ── Handler de VÍDEO ─────────────────────────────────────────

async def handle_video(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not is_authorized(user.id):
        return
    logger.info(f"🎬 Vídeo de {user.id} ({user.first_name})")

    if update.message.video:
        file_id = update.message.video.file_id
        size    = update.message.video.file_size or 0
    elif update.message.document:
        mime = (update.message.document.mime_type or "").lower()
        if not mime.startswith("video"):
            return
        file_id = update.message.document.file_id
        size    = update.message.document.file_size or 0
    else:
        return

    size_mb = size / 1e6
    if size_mb > MAX_FILE_SIZE_MB:
        await update.message.reply_text(
            f"❌ Grande demais: {size_mb:.1f}MB (máx {MAX_FILE_SIZE_MB}MB)"
        )
        return

    status_msg = await update.message.reply_text(
        "⬇️ Baixando vídeo...",
        reply_to_message_id=update.message.message_id
    )

    uid = f"{user.id}_{file_id[-8:]}"
    input_path = os.path.join(INPUT_DIR, f"{uid}.mp4")

    try:
        file = await ctx.bot.get_file(file_id)
        await file.download_to_drive(input_path)

        await status_msg.edit_text(
            "🎬 *Processando vídeo...*\n"
            "⚙️ Upscale + Cores + Nitidez\n\n"
            "⏳ Aguarde...",
            parse_mode=ParseMode.MARKDOWN
        )

        loop = asyncio.get_event_loop()

        def run():
            return process_video(input_path, progress_cb=None)

        result = await loop.run_in_executor(None, run)

        await status_msg.edit_text("📤 Enviando...")

        oi = result["output_info"]
        ii = result["input_info"]

        caption = (
            f"✅ *Vídeo processado!*\n\n"
            f"📥 Input:  `{ii['width']}x{ii['height']}` @ {ii['fps']}fps\n"
            f"📤 Output: `{oi['width']}x{oi['height']}` @ {oi['fps']}fps\n"
            f"📐 Formato: `{result.get('orientation', '')}`\n"
            f"⏱ Duração:  `{oi['duration']:.1f}s`"
        )

        with open(result["output_path"], "rb") as f:
            await ctx.bot.send_document(
                chat_id=update.effective_chat.id,
                document=f,
                filename="processado_hd.mp4",
                caption=caption,
                parse_mode=ParseMode.MARKDOWN,
            )

        await status_msg.delete()

    except ProcessingError as e:
        try:
            await status_msg.edit_text(f"❌ {str(e)}")
        except:
            await update.message.reply_text(f"❌ {str(e)}")
    except Exception as e:
        logger.exception("Erro no handle_video")
        try:
            await status_msg.edit_text(f"❌ Erro: {e}")
        except:
            await update.message.reply_text(f"❌ Erro: {e}")
    finally:
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except:
                pass


# ── Handler de DOCUMENTO ─────────────────────────────────────

async def handle_document(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    doc  = update.message.document
    mime = (doc.mime_type or "").lower()

    if mime.startswith("image"):
        await handle_photo(update, ctx)
    elif mime.startswith("video"):
        await handle_video(update, ctx)
    else:
        await update.message.reply_text(
            f"❓ Formato não suportado: `{mime}`",
            parse_mode=ParseMode.MARKDOWN
        )
