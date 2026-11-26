# Glass-Box Transformer Summarizer

A dialogue summarizer built to understand how LLMs work: a transformer written from scratch in PyTorch (9.48M parameters), plus the same web app running pretrained Flan-T5 for comparison.

The web app lets you:
- compare **greedy vs beam search** side by side
- change beam width, length penalty, repetition penalty and no-repeat n-gram size
- hover a summary token to see the **cross-attention** it used (last decoder layer, 4 heads averaged)
- try a **rolling-memory chat** that compresses old turns

## Repo layout

```
SUMMARIZER/            from-scratch model
  tokenizer.py         trains the 8k byte-level BPE tokenizer
  model.py             encoder-decoder transformer
  pretrain.py          denoising pre-training on TinyStories
  finetune.py          fine-tuning on SAMSum
  decoder.py           greedy / beam search engine
  app.py               FastAPI server
  static/index.html    web UI
flan_t5/               same app with pretrained Flan-T5 (no training)
  app.py  decoder_hf.py  index.html  requirements.txt
```

## Setup (both versions)

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate
pip install torch transformers sentencepiece fastapi uvicorn pydantic datasets tokenizers rouge-score tqdm
```

## A. Run the Flan-T5 version (no training needed)

```bash
cd flan_t5
python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000. The first run downloads the model from Hugging Face (needs internet once).

Smaller and faster model:

```bash
# macOS/Linux
MODEL_NAME=google/flan-t5-small python -m uvicorn app:app --port 8000
# Windows PowerShell
$env:MODEL_NAME="google/flan-t5-small"; python -m uvicorn app:app --port 8000
```

## B. Run the from-scratch model

This needs the trained files in the `SUMMARIZER` folder: `bpe_tokenizer.json` and `summarizer_v2_stage2.pt`.

```bash
cd SUMMARIZER
python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000.

### Train it yourself (optional)

Run these in order from inside `SUMMARIZER`:

```bash
python tokenizer.py   # trains bpe_tokenizer.json (8k byte-level BPE)
python pretrain.py    # saves pretrained_v2.pt
python finetune.py    # saves the fine-tuned checkpoint
```

Training stages:

| Stage | Data | Epochs | LR | Label smoothing |
|---|---|---|---|---|
| Pre-train | TinyStories, 20% tokens masked | 5 | 5e-4 | none |
| Fine-tune 1 | SAMSum | 12 | 1.5e-4 | 0.10 |
| Fine-tune 2 (resumed) | SAMSum | 15 | 3e-4 | 0.05 |

To reproduce stage 1, set `PRETRAIN_PATH="pretrained_v2.pt"` and `SAVE_PATH="summarizer_v2.pt"` in `finetune.py`. To run stage 2, point `PRETRAIN_PATH` at the stage 1 checkpoint and save to `summarizer_v2_stage2.pt`.

## Results (100 SAMSum validation samples)

| Model | Decoding | ROUGE-1 | ROUGE-2 | ROUGE-L | UNKs |
|---|---|---|---|---|---|
| v1 word-level baseline | Beam k=4 | 0.312 | 0.088 | 0.260 | >0 |
| v2 stage 1 | Greedy | 0.275 | 0.069 | 0.229 | 0 |
| v2 stage 1 | Beam k=4 | 0.302 | 0.088 | 0.253 | 0 |
| v2 stage 2 | Greedy | 0.336 | 0.107 | 0.272 | 0 |
| **v2 stage 2 (deployed)** | **Beam k=4** | **0.368** | **0.121** | **0.291** | **0** |

Flan-T5 was run as-is and was not scored with ROUGE here.

## Troubleshooting

- `uvicorn` not recognized: use `python -m uvicorn ...` with the virtual environment activated.
- Folder names with spaces need quotes in PowerShell, for example `cd "FLAN T 5"`.
- Button does nothing in the browser: check the terminal running uvicorn for the error.
