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
from pathlib import Path

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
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
TIMEOUT_S = 600          # temps màxim per pregunta
TG_MAX = 4000            # Telegram talla a 4096 caràcters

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


# ---------------------------------------------------------------- Comandes
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    await update.message.reply_text(
        "Hola! Sóc el bot de Josep Pla 📚\n\n"
        "Escriu-me una pregunta, per exemple:\n"
        "Com descriu Pla Palafrugell?\n\n"
        "Comandes:\n"
        "/config – mostra la configuració\n"
        "/model <nom> – canvia el model (p. ex. qwen3:8b)\n"
        "/mode <mode> – canvia el mode (p. ex. mixt)\n"
        "/top <n> – nombre de fragments a recuperar\n"
        "/elmeuid – el teu ID de Telegram"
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
    if not context.args:
        return await update.message.reply_text("Ús: /model qwen3:8b")
    config(context)["model"] = context.args[0]
    await update.message.reply_text(f"Model: {context.args[0]}")


async def set_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not permes(update):
        return
    if not context.args:
        return await update.message.reply_text("Ús: /mode mixt")
    config(context)["mode"] = context.args[0]
    await update.message.reply_text(f"Mode: {context.args[0]}")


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

    text = update.message.text.strip()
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
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, pregunta))

    log.info("Bot @joseppla_bot en marxa")
    app.run_polling()


if __name__ == "__main__":
    main()
