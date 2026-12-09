#!/usr/bin/env python3
"""
Bot de Telegram @joseppla_bot
Rep preguntes i les respon amb el RAG de Josep Pla (rag_josep_pla.py).

Ús (al servidor, dins la carpeta ingesta, amb el venv activat):
    export TELEGRAM_TOKEN="123456:ABC..."
    export ALLOWED_USERS="123456789"        # opcional: IDs separats per comes
    python bot_josep_pla.py
"""

import asyncio
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ---------------------------------------------------------------- Config
TOKEN = os.environ.get("TELEGRAM_TOKEN")
ALLOWED_USERS = {
    int(x) for x in os.environ.get("ALLOWED_USERS", "").split(",") if x.strip()
}

BASE_DIR = Path(__file__).resolve().parent
RAG_SCRIPT = BASE_DIR / "rag_josep_pla.py"
PYTHON = sys.executable  # el python del venv activat

DEFAULTS = {"model": "qwen3:8b", "mode": "mixt", "top": 8}

MODELS = [
    "mistral-small3.2:latest",
    "gemma3:12b",
    "qwen3.5:9b",
    "qwen3.5:27b-q3",
    "qwen3:8b",
]
MODES = {
    "estricte": "només respon amb el que diuen els textos",
    "mixt": "textos + coneixement del model",
    "1a_persona": "respon com si fos el mateix Pla",
}
TIMEOUT_S = 600          # temps màxim per pregunta
TG_MAX = 4000            # Telegram talla a 4096 caràcters

# Transcripció de veu (faster-whisper)
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")    # tiny/base/small/medium/large-v3
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")    # "cuda" si hi ha VRAM de sobres
WHISPER_COMPUTE = "int8" if WHISPER_DEVICE == "cpu" else "float16"
_whisper = None

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
log = logging.getLogger("joseppla_bot")

# Una sola consulta alhora: el model ocupa la GPU/CPU sencera
rag_lock = asyncio.Lock()


# ---------------------------------------------------------------- Utilitats
def permes(update: Update) -> bool:
    if not ALLOWED_USERS:
        return True
    return update.effective_user and update.effective_user.id in ALLOWED_USERS


def config(context: ContextTypes.DEFAULT_TYPE) -> dict:
    for k, v in DEFAULTS.items():
        context.chat_data.setdefault(k, v)
    return context.chat_data


def neteja(text: str) -> str:
    # qwen3 pot deixar el raonament entre <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # treu codis de color ANSI si el script n'imprimeix
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return text.strip()


def trosseja(text: str, n: int = TG_MAX):
    while text:
        if len(text) <= n:
            yield text
            return
        tall = text.rfind("\n", 0, n)
        if tall < n // 2:
            tall = n
        yield text[:tall]
        text = text[tall:].lstrip()


async def escrivint(chat, stop: asyncio.Event):
    """Mostra 'escrivint...' fins que acabi la consulta."""
    while not stop.is_set():
        try:
            await chat.send_action(ChatAction.TYPING)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def consulta_rag(pregunta: str, cfg: dict) -> str:
    cmd = [
        PYTHON, str(RAG_SCRIPT), pregunta,
        "--model", cfg["model"],
        "--mode", cfg["mode"],
        "--top", str(cfg["top"]),
    ]
    log.info("Executant: %s", cmd)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=BASE_DIR,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return "⏱️ La consulta ha trigat massa i l'he aturada."

    if proc.returncode != 0:
        log.error("Error RAG: %s", err.decode(errors="replace"))
        return "❌ Error executant el RAG:\n" + err.decode(errors="replace")[-1500:]

    return neteja(out.decode(errors="replace")) or "(Resposta buida)"


def transcriu(path: str) -> str:
    """Transcriu un fitxer d'àudio (ogg/opus de Telegram) al català."""
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        log.info("Carregant Whisper '%s' a %s…", WHISPER_MODEL, WHISPER_DEVICE)
        _whisper = WhisperModel(
            WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE
        )
    segments, _ = _whisper.transcribe(
        path,
        language="ca",
        vad_filter=True,
        initial_prompt="Josep Pla, Palafrugell, Calella, Llofriu, l'Empordà.",
    )
    return " ".join(s.text.strip() for s in segments).strip()


# ---------------------------------------------------------------- Comandes
def text_ajuda(c: dict) -> str:
    models = "\n".join(
        f"  {'✅' if m == c['model'] else '▫️'} {m}" for m in MODELS
    )
    modes = "\n".join(
        f"  {'✅' if m == c['mode'] else '▫️'} {m} – {d}" for m, d in MODES.items()
    )
    return (
        "Hola! Sóc el bot de Josep Pla 📚\n\n"
        "Escriu-me una pregunta o envia'm una nota de veu 🎙️, per exemple:\n"
        "Com descriu Pla Palafrugell?\n\n"
        "⚙️ Comandes\n"
        "/help – aquesta ajuda\n"
        "/config – configuració actual\n"
        "/model – tria el model (botons)\n"
        "/mode – tria el mode (botons)\n"
        "/top <n> – fragments a recuperar (ara: "
        f"{c['top']}, recomanat 5–12)\n"
        "/reset – torna als valors per defecte\n"
        "/elmeuid – el teu ID de Telegram\n\n"
        f"🧠 Models\n{models}\n\n"
        f"🎭 Modes\n{modes}\n\n"
        "També pots escriure-ho directament, p. ex.:\n"
        "/model gemma3:12b\n/mode estricte"
    )


def teclat(opcions, actual, prefix):
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(("✅ " if o == actual else "") + o,
                               callback_data=f"{prefix}:{o}")]
         for o in opcions]
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # fem el bot públic
    #if not permes(update):
    #    return
    await update.message.reply_text(text_ajuda(config(context)))


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    context.chat_data.update(DEFAULTS)
    c = config(context)
    await update.message.reply_text(
        f"🔄 Valors per defecte:\nModel: {c['model']}\nMode: {c['mode']}\nTop: {c['top']}"
    )


async def boto(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not permes(update):
        return await q.answer("Aquest bot és privat.")
    clau, valor = q.data.split(":", 1)
    c = config(context)
    c[clau] = valor
    await q.answer(f"{clau}: {valor}")
    opcions = MODELS if clau == "model" else list(MODES)
    await q.edit_message_text(
        f"{'🧠 Model' if clau == 'model' else '🎭 Mode'}: {valor}",
        reply_markup=teclat(opcions, valor, clau),
    )


async def elmeuid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"El teu ID és: {update.effective_user.id}")


async def mostra_config(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    c = config(context)
    await update.message.reply_text(
        f"Model: {c['model']}\nMode: {c['mode']}\nTop: {c['top']}"
    )


async def set_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    c = config(context)
    if not context.args:
        return await update.message.reply_text(
            "🧠 Tria el model:", reply_markup=teclat(MODELS, c["model"], "model")
        )
    nom = context.args[0]
    if nom not in MODELS:
        return await update.message.reply_text(
            f"No conec «{nom}». Models disponibles:\n" + "\n".join(MODELS)
        )
    c["model"] = nom
    await update.message.reply_text(f"🧠 Model: {nom}")


async def set_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    c = config(context)
    if not context.args:
        return await update.message.reply_text(
            "🎭 Tria el mode:", reply_markup=teclat(list(MODES), c["mode"], "mode")
        )
    nom = context.args[0]
    if nom not in MODES:
        return await update.message.reply_text(
            f"No conec «{nom}». Modes disponibles:\n" + "\n".join(MODES)
        )
    c["mode"] = nom
    await update.message.reply_text(f"🎭 Mode: {nom}")


async def set_top(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    if not context.args or not context.args[0].isdigit():
        return await update.message.reply_text("Ús: /top 8")
    config(context)["top"] = int(context.args[0])
    await update.message.reply_text(f"Top: {context.args[0]}")


async def pregunta(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        await update.message.reply_text("Aquest bot és privat.")
        return
    await respon(update, context, update.message.text.strip())


async def veu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        await update.message.reply_text("Aquest bot és privat.")
        return

    audio = update.message.voice or update.message.audio
    await update.effective_chat.send_action(ChatAction.TYPING)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "veu.ogg")
        f = await audio.get_file()
        await f.download_to_drive(path)
        try:
            text = await asyncio.to_thread(transcriu, path)
        except Exception as e:
            log.exception("Error transcrivint")
            await update.message.reply_text(f"❌ No he pogut transcriure l'àudio: {e}")
            return

    if not text:
        await update.message.reply_text("🤔 No he entès res. Torna-ho a provar?")
        return

    await update.message.reply_text(f"🎙️ He entès: «{text}»")
    await respon(update, context, text)


async def respon(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str):
    cfg = dict(config(context))

    if rag_lock.locked():
        await update.message.reply_text("⏳ Hi ha una altra consulta en curs, et poso a la cua…")

    async with rag_lock:
        stop = asyncio.Event()
        anim = asyncio.create_task(escrivint(update.effective_chat, stop))
        try:
            resposta = await consulta_rag(text, cfg)
        finally:
            stop.set()
            await anim

    for tros in trosseja(resposta):
        await update.message.reply_text(tros)


# ---------------------------------------------------------------- Main
def main():
    if not TOKEN:
        sys.exit("Falta la variable d'entorn TELEGRAM_TOKEN")
    if not RAG_SCRIPT.exists():
        sys.exit(f"No trobo {RAG_SCRIPT}")

    app = Application.builder().token(TOKEN).concurrent_updates(True).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("elmeuid", elmeuid))
    app.add_handler(CommandHandler("config", mostra_config))
    app.add_handler(CommandHandler("model", set_model))
    app.add_handler(CommandHandler("mode", set_mode))
    app.add_handler(CommandHandler("top", set_top))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CallbackQueryHandler(boto, pattern=r"^(model|mode):"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, pregunta))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, veu))

    log.info("Bot @joseppla_bot en marxa")
    app.run_polling()


if __name__ == "__main__":
    main()
