"""Núcleo do sistema: configuração, dados, Tier 1, Tier 2 (LLM local) e cascata."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# =============================================================================
# Configuração
# =============================================================================
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

LABELS = ["negative", "neutral", "positive"]

# Tier 1: classificador pequeno e rápido (XLM-R multilingue, 3 classes)
TIER1_REPO = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
TIER1_DIR = MODELS_DIR / "tier1_xlmr_sentiment"

# Tier 2: LLM local quantizado (GGUF) via llama.cpp
LLM_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
LLM_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
LLM_PATH = MODELS_DIR / LLM_FILE
LLM_N_CTX = 2048
LLM_N_GPU_LAYERS = -1  # -1 = tudo na GPU, 0 = só CPU
LLM_MAX_TOKENS = 170
# Se True, o LLM recebe a previsão do Tier 1 como pista e atua como revisor
LLM_USE_HINT = False

# Abaixo deste limiar de confiança do Tier 1, o texto escala para o LLM
THETA = 0.80


def go_offline() -> None:
    """Força o modo offline das bibliotecas HF (nenhum pedido de rede)."""
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"


# =============================================================================
# Dados
# =============================================================================
def normalize_tweet(text: str) -> str:
    """Normalização esperada pelos modelos Twitter (@user, http)."""
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"https?://\S+", "http", text)
    return text.strip()


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} não existe. Datasets públicos: python run.py download. "
            "Dataset próprio: python run.py annotate (ou copia data/custom_pt_pt.sample.jsonl)."
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_data(path, n=None, seed=42) -> list:
    """Lê um jsonl e, se pedido, devolve uma amostra aleatória reprodutível de n linhas.

    Sentimento: {"text", "sentiment"}. Ironia: {"text", "irony"}.
    Dataset próprio: {"text", "sentiment", "irony"}.
    """
    rows = read_jsonl(path)
    return rows if n is None or n >= len(rows) else random.Random(seed).sample(rows, n)


# =============================================================================
# Tier 1: XLM-R de sentimento
# =============================================================================
class Tier1:
    def __init__(self, path=TIER1_DIR, device=None, batch_size=32, max_length=128):
        go_offline()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
            .to(self.device)
            .eval()
        )
        id2label = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        names = [id2label[i] for i in sorted(id2label)]
        # Reordena as colunas para a ordem de LABELS (negative, neutral, positive)
        self._order = [names.index(l) for l in LABELS] if set(names) == set(LABELS) else [0, 1, 2]

    def predict_proba(self, texts) -> np.ndarray:
        """Devolve array (n, 3) com colunas na ordem de LABELS."""
        texts = [normalize_tweet(t) for t in texts]
        if not texts:
            return np.zeros((0, len(LABELS)))
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(
                texts[i : i + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits
            out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out)[:, self._order]


# =============================================================================
# Tier 2: LLM local (llama.cpp) com JSON schema
# =============================================================================
SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "irony": {"type": "boolean"},
        "aspects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "aspect": {"type": "string"},
                    "polarity": {"type": "string", "enum": LABELS},
                },
                "required": ["aspect", "polarity"],
            },
        },
        "overall": {"type": "string", "enum": LABELS},
    },
    "required": ["analysis", "irony", "aspects", "overall"],
}

SYSTEM = (
    "És um analista de linguagem especializado em português europeu e brasileiro. "
    "Recebes um texto curto (tweet, comentário, notícia) e devolves apenas JSON válido com os campos: "
    "analysis (uma frase curta, máx. 15 palavras, a explicar o tom real do autor), "
    "irony (true APENAS se houver contradição clara entre o sentido literal e o pretendido, "
    "como um elogio sarcástico a algo negativo. Queixas, tom negativo, exagero ou humor sem essa "
    "contradição NÃO são ironia. Na dúvida, false), "
    "aspects (até 2 alvos concretos da opinião, cada um com a sua polaridade), "
    "overall (sentimento pretendido pelo autor: negative, neutral ou positive). "
    "Se houver ironia, overall reflete o sentido pretendido e não o literal. "
    "Usa neutral para texto informativo, perguntas, notícias ou sem opinião ou emoção clara, "
    "e também quando a polaridade for fraca ou ambígua."
)

# Modo revisor: o LLM vê a previsão do Tier 1 e confirma ou corrige
HINT_TEMPLATE = (
    "{text}\n[Classificador automático: {label}, confiança {conf:.2f}. "
    "Confirma ou corrige com base no texto.]"
)

# (texto, pista do Tier 1 usada só no modo revisor, resposta esperada)
FEWSHOT = [
    (
        "Que maravilha, mais uma greve de comboios logo hoje que tenho de ir trabalhar.",
        ("positive", 0.71),
        {
            "analysis": "Elogio sarcástico para criticar a greve.",
            "irony": True,
            "aspects": [{"aspect": "greve de comboios", "polarity": "negative"}],
            "overall": "negative",
        },
    ),
    (
        "Acabei de ver o jogo, a equipa esteve fantástica!",
        ("positive", 0.93),
        {
            "analysis": "Elogio sincero ao desempenho da equipa.",
            "irony": False,
            "aspects": [{"aspect": "equipa", "polarity": "positive"}],
            "overall": "positive",
        },
    ),
    (
        "O Governo anunciou hoje novas medidas para a habitação.",
        ("neutral", 0.64),
        {
            "analysis": "Frase informativa, sem opinião do autor.",
            "irony": False,
            "aspects": [{"aspect": "medidas para a habitação", "polarity": "neutral"}],
            "overall": "neutral",
        },
    ),
    (
        "A aplicação do banco voltou a falhar e ninguém atende o telefone.",
        ("negative", 0.88),
        {
            "analysis": "Queixa direta, sem contradição entre o literal e o pretendido.",
            "irony": False,
            "aspects": [{"aspect": "aplicação do banco", "polarity": "negative"}],
            "overall": "negative",
        },
    ),
    (
        "Alguém sabe a que horas abre a loja do cidadão amanhã?",
        ("neutral", 0.58),
        {
            "analysis": "Pergunta prática, sem opinião.",
            "irony": False,
            "aspects": [],
            "overall": "neutral",
        },
    ),
]

# Muda sempre que mudares o modelo, o prompt, os exemplos ou o schema.
# Serve para invalidar automaticamente a cache de saídas do LLM.
LLM_FINGERPRINT = hashlib.sha1(
    json.dumps([LLM_FILE, SYSTEM, HINT_TEMPLATE, FEWSHOT, SCHEMA],
               ensure_ascii=False, sort_keys=True).encode()
).hexdigest()[:8]

_FALLBACK = {"analysis": "", "irony": False, "aspects": [], "overall": "neutral", "error": True}


class Tier2:
    def __init__(self, path=LLM_PATH):
        from llama_cpp import Llama

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} não existe. Corre: python run.py download")
        self.llm = Llama(
            model_path=str(path),
            n_ctx=LLM_N_CTX,
            n_gpu_layers=LLM_N_GPU_LAYERS,
            verbose=False,
        )

    @staticmethod
    def _user(text: str, hint) -> str:
        text = text[:1200]
        if hint is None:
            return text
        label, conf = hint
        return HINT_TEMPLATE.format(text=text, label=label, conf=float(conf))

    def _messages(self, text: str, hint) -> list:
        msgs = [{"role": "system", "content": SYSTEM}]
        for ex_text, ex_hint, obj in FEWSHOT:
            msgs.append({"role": "user", "content": self._user(ex_text, ex_hint if hint else None)})
            msgs.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)})
        msgs.append({"role": "user", "content": self._user(text, hint)})
        return msgs

    def analyze(self, text: str, hint=None) -> dict:
        """hint = (label, confiança) do Tier 1 para o modo revisor, ou None (LLM independente)."""
        try:
            out = self.llm.create_chat_completion(
                messages=self._messages(text, hint),
                response_format={"type": "json_object", "schema": SCHEMA},
                temperature=0.0,
                max_tokens=LLM_MAX_TOKENS,
            )
            res = json.loads(out["choices"][0]["message"]["content"])
        except Exception:
            return dict(_FALLBACK)
        if res.get("overall") not in LABELS:
            res["overall"] = "neutral"
        res["irony"] = bool(res.get("irony", False))
        res.setdefault("aspects", [])
        res.setdefault("analysis", "")
        return res


# =============================================================================
# Cascata: Tier 1 decide se confiante, senão escala para o LLM
# =============================================================================
@dataclass
class Result:
    label: str
    confidence: float  # confiança do Tier 1
    tier: int  # 1 = decidido pelo classificador, 2 = escalado para o LLM
    tier1_probs: dict
    llm: dict | None
    latency_ms: float


class Cascade:
    def __init__(self, theta: float = THETA, hint: bool = LLM_USE_HINT):
        self.theta = theta
        self.hint = hint
        self.tier1 = Tier1()
        self._tier2 = None  # carregado só quando é preciso

    @property
    def tier2(self) -> Tier2:
        if self._tier2 is None:
            self._tier2 = Tier2()
        return self._tier2

    def predict(self, text: str, theta: float | None = None, hint: bool | None = None) -> Result:
        theta = self.theta if theta is None else theta
        use_hint = self.hint if hint is None else hint
        t0 = time.perf_counter()
        probs = self.tier1.predict_proba([text])[0]
        conf = float(probs.max())
        t1 = {lab: float(p) for lab, p in zip(LABELS, probs)}

        if conf >= theta:
            return Result(LABELS[int(probs.argmax())], conf, 1, t1, None,
                          (time.perf_counter() - t0) * 1000)

        pista = (LABELS[int(probs.argmax())], conf) if use_hint else None
        llm = self.tier2.analyze(text, pista)
        return Result(llm["overall"], conf, 2, t1, llm, (time.perf_counter() - t0) * 1000)