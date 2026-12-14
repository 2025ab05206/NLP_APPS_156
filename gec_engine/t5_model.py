"""
Wrapper around the pretrained T5 grammar correction model.

Model : vennify/t5-base-grammar-correction (Hugging Face)
        T5-base (220M params) fine-tuned by its authors on the JFLEG corpus.
        We only use it for INFERENCE - no training / fine-tuning is done here.
Input : "grammar: <sentence>"
Output: corrected sentence
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "vennify/t5-base-grammar-correction"
PREFIX = "grammar: "


class T5Corrector:

    def __init__(self, model_name=MODEL_NAME, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name
        print(f"[T5] loading {model_name} on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        # NOTE: T5 is unstable in fp16 (overflows), so we keep fp32
        self.model.to(device)
        self.model.eval()

    def gpu_name(self):
        if self.device.startswith("cuda"):
            return torch.cuda.get_device_name(0)
        return "CPU"

    @torch.no_grad()
    def correct(self, sentences, num_beams=5, batch_size=16, max_len=128):
        """Generate a correction for every sentence (beam search)."""
        outputs = []
        for i in range(0, len(sentences), batch_size):
            batch = [PREFIX + s for s in sentences[i:i + batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_len).to(self.device)
            gen = self.model.generate(**enc, num_beams=num_beams,
                                      max_new_tokens=max_len, early_stopping=True)
            outputs.extend(self.tokenizer.batch_decode(gen, skip_special_tokens=True))
        return [o.strip() for o in outputs]

    @torch.no_grad()
    def avg_log_prob(self, sources, targets, batch_size=16, max_len=128):
        """
        Average log-probability per token of `target` given `source`.
        Used to compare how much the model prefers the corrected sentence
        over simply copying the original one (confidence of the edit).
        """
        scores = []
        for i in range(0, len(sources), batch_size):
            src = [PREFIX + s for s in sources[i:i + batch_size]]
            tgt = targets[i:i + batch_size]
            enc = self.tokenizer(src, return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_len).to(self.device)
            labels = self.tokenizer(tgt, return_tensors="pt", padding=True,
                                    truncation=True, max_length=max_len).input_ids.to(self.device)
            labels[labels == self.tokenizer.pad_token_id] = -100

            logits = self.model(**enc, labels=labels).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            mask = labels != -100
            token_lp = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            seq_lp = (token_lp * mask).sum(1) / mask.sum(1)
            scores.extend(seq_lp.tolist())
        return scores
