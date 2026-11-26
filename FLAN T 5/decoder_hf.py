"""
Drop-in replacement for decoder.SummarizerEngine that uses a pretrained
Hugging Face seq2seq model (Flan-T5, BART, ...). Same summarize() output
schema, so app.py and index.html (Decoding Studio, Cross-Attention Inspector,
Rolling Memory Chat) work unchanged.

pip install transformers sentencepiece torch
"""
import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def _clean(piece):
    # SentencePiece marks word starts with "▁"; BART's BPE uses "Ġ"/"Ċ"
    return piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\\n")


class _TokWrapper:
    """Gives app.py the two things it uses: .vocab_size and .encode()."""

    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = len(tok)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False).input_ids


class HFSummarizerEngine:
    def __init__(self, model_name="google/flan-t5-base", prefix="summarize: ", max_len=512, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.prefix = prefix
        self.hf_tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, attn_implementation="eager"
        ).to(self.device).eval()
        self.tok = _TokWrapper(self.hf_tok)
        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.special = set(self.hf_tok.all_special_ids)

    @torch.no_grad()
    def summarize(
        self,
        dialogue,
        strategy="beam",
        beam_width=4,
        max_gen_len=64,
        min_gen_len=4,
        length_penalty=0.7,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        include_glassbox=True,
    ):
        t0 = time.perf_counter()
        enc = self.hf_tok(
            self.prefix + dialogue, return_tensors="pt", truncation=True, max_length=self.max_len
        ).to(self.device)

        kw = dict(
            max_new_tokens=max_gen_len,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            do_sample=False,
        )
        if strategy == "greedy":
            kw["num_beams"] = 1
        else:
            kw.update(num_beams=beam_width, min_new_tokens=min_gen_len,
                      length_penalty=length_penalty, early_stopping=True)

        gen = self.model.generate(**enc, **kw)[0].tolist()  # starts with decoder_start token
        pred = [t for t in gen[1:] if t not in self.special]
        summary = self.hf_tok.decode(pred, skip_special_tokens=True).strip()

        result = {
            "strategy": strategy,
            "summary": summary,
            "src_token_count": int(enc.input_ids.shape[1]) - 1,
            "tgt_token_count": len(pred),
            "truncated": len(self.tok.encode(self.prefix + dialogue)) > self.max_len - 1,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

        if include_glassbox:
            src_tokens, tgt_tokens, attn, probs = self._glassbox(enc, pred)
            result.update(
                src_tokens=src_tokens,
                tgt_tokens=tgt_tokens,
                attention_matrix=attn,
                token_probs=probs,
                avg_confidence=round(sum(probs) / max(1, len(probs)), 4),
            )
        return result

    @torch.no_grad()
    def _glassbox(self, enc, pred):
        """One teacher-forced pass on the winning summary -> cross-attention + token confidences."""
        src_ids = enc.input_ids[0].tolist()
        n = len(src_ids) - 1  # drop trailing </s>
        src_tokens = [_clean(t) for t in self.hf_tok.convert_ids_to_tokens(src_ids[:n])]
        if not pred:
            return src_tokens, [], [], []

        start = self.model.config.decoder_start_token_id
        dec_in = torch.tensor([[start] + pred[:-1]], device=self.device)
        out = self.model(**enc, decoder_input_ids=dec_in, output_attentions=True)

        probs = torch.softmax(out.logits[0], dim=-1)
        token_probs = [round(probs[i, t].item(), 4) for i, t in enumerate(pred)]

        # last decoder layer, averaged over heads: (T, S)
        attn = out.cross_attentions[-1][0].mean(dim=0)[:, :n]
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        attn_matrix = [[round(v, 4) for v in row] for row in attn.cpu().tolist()]

        tgt_tokens = [_clean(t) for t in self.hf_tok.convert_ids_to_tokens(pred)]
        return src_tokens, tgt_tokens, attn_matrix, token_probs

    def compress_chat_memory(self, turns, existing_memory="", token_threshold=180, keep_recent=2):
        def build_context(mem, turn_list):
            prefix = f"Previous context: {mem}\n" if mem else ""
            return prefix + "\n".join(turn_list)

        full_text = build_context(existing_memory, turns)
        if len(self.tok.encode(full_text)) <= token_threshold or len(turns) <= keep_recent:
            return existing_memory, turns, full_text, False

        older, recent = turns[:-keep_recent], turns[-keep_recent:]
        compressed = self.summarize(build_context(existing_memory, older), strategy="beam", include_glassbox=False)
        new_memory = compressed["summary"]
        return new_memory, recent, build_context(new_memory, recent), True
