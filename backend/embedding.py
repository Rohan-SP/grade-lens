# This is the code where it compares a question answer against a rubric
from transformers import AutoTokenizer, AutoModel
import torch
from torch.nn.functional import cosine_similarity
import joblib
import time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load Phi model once globally (saves RAM)
phi_tok = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
phi_model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    torch_dtype=torch.float16,
    device_map="auto"
)

class GradeLens: 
    def __init__(self, 
                 embed_model="intfloat/e5-small-v2",
                 regressor_path="gradelens_regressor_rf.joblib"):
        
        # Load embedding model
        self.tokenizer = AutoTokenizer.from_pretrained(embed_model)
        self.model = AutoModel.from_pretrained(embed_model)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Load regressor model
        self.regressor = joblib.load(regressor_path)

        # Caches
        self.library = {}
        self.timers = {}

    def embed(self, text):
        """Embed a single text using E5 with masked mean pooling."""
        if text in self.library:
            return self.library[text]

        inputs = self.tokenizer(
            "query: " + text,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"]
            emb = (outputs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

        emb = emb.cpu().numpy().flatten()
        self.library[text] = emb
        return emb

    def batch_embed(self, texts):
        for t in texts:
            self.embed(t)

    def predict_raw(self, text):
        emb = self.embed(text)
        pred = self.regressor.predict([emb])[0]
        return float(pred)

    def predict_score(self, text):
        raw = self.predict_raw(text)
        final = int(round(raw))
        final = max(1, min(6, final))
        return {"raw_score": raw, "final_score": final}

    def warmup(self):
        for t in ["warmup one", "warmup two"]:
            _ = self.embed(t)

    def timer_start(self, timer_name):
        self.timers[timer_name] = time.time()

    def timer_stop(self, timer_name):
        end_time = time.time()
        if timer_name not in self.timers:
            return "Timer name given does not exist"
        elapsed = end_time - self.timers[timer_name]
        del self.timers[timer_name]
        return elapsed

    def ask_phi(self, prompt):
        """Generate suggestions/feedback using Phi-3-mini."""
        inputs = phi_tok(prompt, return_tensors="pt").to(phi_model.device)
        out = phi_model.generate(**inputs, max_new_tokens=256)
        return phi_tok.decode(out[0], skip_special_tokens=True)

    def grade_and_suggest(self, essay_text):
        score_info = self.predict_score(essay_text)
        suggestion = self.ask_phi(
            f"Student score: {score_info['final_score']}\nEssay: {essay_text}\nProvide feedback:"
        )
        return { "score": score_info, "suggestions": suggestion }
