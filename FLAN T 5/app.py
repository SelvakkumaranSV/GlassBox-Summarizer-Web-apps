import os
from typing import Dict                             
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from decoder_hf import HFSummarizerEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Swap models with an env var, e.g.  MODEL_NAME=google/flan-t5-small
MODEL_NAME = os.environ.get("MODEL_NAME", "google/flan-t5-base")
MAX_LEN = 512

app = FastAPI(title="Glass-Box Flan-T5 Studio")

print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
engine = HFSummarizerEngine(model_name=MODEL_NAME, max_len=MAX_LEN)

chat_sessions: Dict[str, dict] = {}

PRESETS = [
    {"id": "music_shop", "title": "Music Shop (SAMSum)", "tag": "Casual",
     "dialogue": "Robert: Hey give me the address of this music shop you mentioned before\nRobert: I have to buy guitar cable\nFred: Catch it on google maps\nRobert: thx m8\nFred: ur welcome"},
    {"id": "animal_shelter", "title": "Puppy Shelter Plan", "tag": "Multi-turn",
     "dialogue": "Hannah: Hi Tom, are you busy tomorrow afternoon?\nTom: I'm pretty sure I am. What's up?\nHannah: Can you go with me to the animal shelter?\nTom: What do you want to do?\nHannah: I want to get a puppy for my son. We went last Monday and he picked one out.\nTom: Aw that's sweet, I can move my meeting and come at 4."},
    {"id": "clinical_followup", "title": "Lab Results Follow-Up", "tag": "Healthcare",
     "dialogue": "Dr. Srinivasan: Hi Priya, your RNA panel results came back clean this morning.\nPriya: That is such a relief! Do I need to change my current medication?\nDr. Srinivasan: No changes needed. Keep the same dosage for two more weeks.\nPriya: Got it. Should I book a follow-up visit?\nDr. Srinivasan: Yes, let's meet next Friday at 4:30 PM to review your blood pressure log."},
    {"id": "dinner_plan", "title": "Weekend Dinner", "tag": "Group Chat",
     "dialogue": "Maya: Are we still on for dinner tonight?\nArjun: Yes! I booked a table at 8 PM near Velachery.\nSam: I might be 15 minutes late because of traffic.\nMaya: No worries, we will order starters first.\nArjun: Sounds good, see you both there."},
]


class CompareRequest(BaseModel):
    dialogue: str = Field(..., min_length=1)
    beam_width: int = Field(4, ge=2, le=6)
    max_gen_len: int = Field(64, ge=12, le=96)
    min_gen_len: int = Field(4, ge=1, le=20)
    length_penalty: float = Field(0.7, ge=0.1, le=2.0)
    repetition_penalty: float = Field(1.2, ge=1.0, le=2.5)
    no_repeat_ngram_size: int = Field(3, ge=0, le=5)


class ChatTurnRequest(BaseModel):
    session_id: str = "default"
    speaker: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    token_threshold: int = Field(140, ge=60, le=400)
    beam_width: int = Field(4, ge=2, le=6)


class ResetRequest(BaseModel):
    session_id: str = "default"


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/api/info")
def get_info():
    return {
        "device": str(engine.device),
        "params": engine.num_params,
        "vocab_size": engine.tok.vocab_size,
        "max_len": engine.max_len,
        "model_name": MODEL_NAME,
        "tokenizer": f"{engine.tok.vocab_size // 1000}k SentencePiece",
    }


@app.get("/api/presets")
def get_presets():
    return {"presets": PRESETS}


@app.post("/api/compare")
def compare_decoding(req: CompareRequest):
    text = req.dialogue.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Dialogue cannot be empty.")
    greedy = engine.summarize(dialogue=text, strategy="greedy", max_gen_len=req.max_gen_len,
                              repetition_penalty=1.0, no_repeat_ngram_size=0, include_glassbox=True)
    beam = engine.summarize(dialogue=text, strategy="beam", beam_width=req.beam_width,
                            max_gen_len=req.max_gen_len, min_gen_len=req.min_gen_len,
                            length_penalty=req.length_penalty, repetition_penalty=req.repetition_penalty,
                            no_repeat_ngram_size=req.no_repeat_ngram_size, include_glassbox=True)
    return {"greedy": greedy, "beam": beam}


@app.post("/api/chat/add")
def add_chat_turn(req: ChatTurnRequest):
    session = chat_sessions.setdefault(req.session_id, {"memory": "", "turns": [], "compressions": 0})
    session["turns"].append(f"{req.speaker.strip()}: {req.message.strip()}")

    new_mem, recent_turns, context_text, compressed = engine.compress_chat_memory(
        turns=session["turns"], existing_memory=session["memory"],
        token_threshold=req.token_threshold, keep_recent=2,
    )
    if compressed:
        session["compressions"] += 1
    session["memory"] = new_mem
    session["turns"] = recent_turns

    live_summary = engine.summarize(dialogue=context_text, strategy="beam",
                                    beam_width=req.beam_width, include_glassbox=True)
    return {
        "memory": session["memory"],
        "turns": session["turns"],
        "context_text": context_text,
        "compressed_this_turn": compressed,
        "total_compressions": session["compressions"],
        "context_tokens": len(engine.tok.encode(context_text)),
        "token_threshold": req.token_threshold,
        "max_len": engine.max_len,
        "summary_result": live_summary,
    }


@app.post("/api/chat/reset")
def reset_chat(req: ResetRequest):
    chat_sessions.pop(req.session_id, None)
    return {"status": "reset"}
