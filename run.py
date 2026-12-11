"""CLI do projeto.

  python run.py download                         # passo online, uma só vez
  python run.py sentiment --dataset pt --n 300   # ablação + varrimento de θ
  python run.py sentiment --dataset custom --path data/custom_pt_pt.jsonl
  python run.py sentiment --dataset pt --n 300 --hint   # LLM como revisor do Tier 1
  python run.py irony --n 300                    # ironia (tweet_eval, EN)
  python run.py analyze --tag pt_tweets_hint     # IC bootstrap, McNemar e complementaridade
  python run.py annotate                         # anota o teu dataset PT-PT, às cegas
  python run.py figures                          # gráficos do relatório, a partir de results/
  python run.py serve                            # interface web local (web/index.html), 100% offline
  python run.py annotate --source textos.txt --path data\\real_pt_pt.jsonl  # anota textos de um .txt
  python run.py predict "texto a analisar"       # cascata num texto

As saídas do LLM ficam em cache (results/llm_cache_<hash>.jsonl), por isso se o
Colab desligar basta repetir o comando. A cache invalida-se sozinha se mudares
o modelo ou o prompt.
"""
import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, precision_score, recall_score,
)
from tqdm import tqdm

from core import (
    DATA_DIR, LABELS, LLM_FILE, LLM_FINGERPRINT, LLM_REPO, MODELS_DIR, RESULTS_DIR,
    LLM_USE_HINT, ROOT, THETA, TIER1_DIR, TIER1_REPO, Cascade, Tier1, Tier2, load_data, read_jsonl,
    write_jsonl,
)

# (repo HF, config, prefixo do ficheiro local, conversão de linha)
DATASETS = [
    ("cardiffnlp/tweet_sentiment_multilingual", "portuguese", "tweets_pt",
     lambda r: {"text": r["text"], "sentiment": LABELS[r["label"]]}),  # 0 neg, 1 neu, 2 pos
    ("cardiffnlp/tweet_eval", "irony", "irony",
     lambda r: {"text": r["text"], "irony": bool(r["label"])}),
]


# -----------------------------------------------------------------------------
# download (único passo online)
# -----------------------------------------------------------------------------
def _splits_from_parquet(repo, cfg, splits):
    """Lê diretamente os ficheiros parquet da revisão refs/convert/parquet.

    `datasets` >= 4 recusa datasets com script. O HF mantém uma cópia em parquet
    (ex.: portuguese/test/0000.parquet) que se lê com pandas, sem script.
    """
    from huggingface_hub import HfApi, hf_hub_download

    rev = "refs/convert/parquet"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
             if f.endswith(".parquet")]
    out = {}
    for split in splits:
        match = sorted(
            f for f in files
            if cfg in f.split("/") and (split in f.split("/") or f.split("/")[-1].startswith(split))
        )
        if not match:
            raise RuntimeError(f"sem parquet para '{cfg}/{split}'. Ficheiros no repo: {files[:30]}")
        frames = [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev))
                  for f in match]
        out[split] = pd.concat(frames).to_dict("records")
    return out


def download(_args):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download

    MODELS_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    print("Tier 1:", TIER1_REPO)
    snapshot_download(
        TIER1_REPO,
        local_dir=str(TIER1_DIR),
        ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite"],
    )
    print("Tier 2:", LLM_REPO, LLM_FILE)
    hf_hub_download(LLM_REPO, LLM_FILE, local_dir=str(MODELS_DIR))

    splits = ("validation", "test")
    for repo, cfg, stem, convert in DATASETS:
        print("Dataset:", repo, cfg)
        try:
            ds = load_dataset(repo, cfg)
            data = {s: list(ds[s]) for s in splits}
        except Exception as e:
            print(f"  Falhou ({e}).\n  A tentar os ficheiros parquet...")
            try:
                data = _splits_from_parquet(repo, cfg, splits)
            except Exception as e2:
                print(f"  FALHOU também: {e2}")
                continue
        for split in splits:
            path = DATA_DIR / f"{stem}_{split}.jsonl"
            write_jsonl([convert(r) for r in data[split]], path)
            print(f"  -> {path.name} ({len(data[split])} linhas)")
    print("\nConcluído. A partir daqui não é preciso Internet.")


# -----------------------------------------------------------------------------
# utilitários de avaliação
# -----------------------------------------------------------------------------
def llm_batch(texts, tier2, hints=None):
    """Corre o LLM nos textos, com cache em disco. Devolve lista de {res, ms}.

    hints: lista opcional de (label, confiança) do Tier 1 (modo revisor).
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"llm_cache_{LLM_FINGERPRINT}.jsonl"
    cache = {r["k"]: r for r in read_jsonl(path)} if path.exists() else {}
    out = []
    with open(path, "a", encoding="utf-8") as f:
        for i, t in enumerate(tqdm(texts, desc="LLM")):
            h = hints[i] if hints else None
            raw = t if h is None else f"{t}|{h[0]}|{float(h[1]):.2f}"
            k = hashlib.sha1(raw.encode("utf-8")).hexdigest()
            if k not in cache:
                t0 = time.perf_counter()
                res = tier2.analyze(t, h)
                entry = {"k": k, "res": res, "ms": (time.perf_counter() - t0) * 1000}
                if res.get("error"):  # falhas não são guardadas em cache
                    out.append(entry)
                    continue
                cache[k] = entry
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
            out.append(cache[k])
    return out


def _present(y):
    """Classes que existem nas etiquetas reais (o F1 macro faz-se só sobre estas)."""
    return [l for l in LABELS if l in set(y)]


def _metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=_present(y), zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def _save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / name, dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# sentimento: ablação por tier + varrimento de θ
# -----------------------------------------------------------------------------
def eval_sentiment(a):
    if a.dataset == "pt":
        path, tag = DATA_DIR / f"tweets_pt_{a.split}.jsonl", "pt_tweets"
    else:
        path = Path(a.path)
        # "custom" para o dataset por omissão, o nome do ficheiro para outros (não sobrepõe resultados)
        tag = "custom" if path.stem == "custom_pt_pt" else path.stem
    if a.dataset == "pt" and a.split != "test":
        tag += f"_{a.split}"  # evita sobrepor os resultados do split de teste
    if a.hint:
        tag += "_hint"
    rows = load_data(path, a.n, a.seed)
    texts = [r["text"] for r in rows]
    y = np.array([r["sentiment"] for r in rows])
    print(f"{len(texts)} exemplos ({tag})")
    RESULTS_DIR.mkdir(exist_ok=True)

    # Tier 1 em todos
    tier1 = Tier1()
    t0 = time.perf_counter()
    probs = tier1.predict_proba(texts)
    t1_ms = (time.perf_counter() - t0) * 1000 / len(texts)
    t1_pred = np.array(LABELS)[probs.argmax(1)]
    conf = probs.max(1)

    # LLM em todos, para depois simular a cascata com qualquer θ sem voltar a correr nada
    hints = list(zip(t1_pred, conf)) if a.hint else None
    llm_out = llm_batch(texts, Tier2(), hints)
    llm_pred = np.array([o["res"]["overall"] for o in llm_out])
    llm_ms = np.array([o["ms"] for o in llm_out])
    llm_irony = np.array([o["res"]["irony"] for o in llm_out])

    def run_cascade(theta):
        keep = conf >= theta
        return keep, np.where(keep, t1_pred, llm_pred)

    sweep = []
    for th in np.round(np.arange(0.40, 1.0001, 0.05), 2):
        keep, pred = run_cascade(th)
        sweep.append({
            "theta": float(th),
            **_metrics(y, pred),
            "escalation_rate": float((~keep).mean()),
            "latency_ms": float((t1_ms + (~keep) * llm_ms).mean()),
        })
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(RESULTS_DIR / f"sweep_{tag}.csv", index=False)

    keep, casc_pred = run_cascade(THETA)
    summary = {
        "n": len(texts),
        "dataset": tag,
        "llm_mode": "reviser" if a.hint else "independent",
        "tier1_only": {**_metrics(y, t1_pred), "latency_ms": float(t1_ms)},
        "llm_only": {**_metrics(y, llm_pred), "latency_ms": float(llm_ms.mean())},
        "cascade_default": {"theta": THETA, **_metrics(y, casc_pred),
                            "escalation_rate": float((~keep).mean())},
        "irony_flag_rate_all": float(llm_irony.mean()),
        "irony_flag_rate_escalated": float(llm_irony[~keep].mean()) if (~keep).any() else 0.0,
        "report_cascade_default": classification_report(
            y, casc_pred, labels=LABELS, zero_division=0),
    }
    (RESULTS_DIR / f"metrics_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Previsões completas + subconjunto de erros (para a análise qualitativa)
    preds = pd.DataFrame({
        "text": texts, "gold": y,
        "tier1": t1_pred, "tier1_conf": conf.round(6),
        "llm": llm_pred, "llm_irony": llm_irony,
        "cascade": casc_pred, "escalated": ~keep,
        "llm_analysis": [o["res"].get("analysis", "") for o in llm_out],
    })
    if "irony" in rows[0]:
        preds["gold_irony"] = [bool(r["irony"]) for r in rows]
    preds.to_csv(RESULTS_DIR / f"predictions_{tag}.csv", index=False, encoding="utf-8")
    preds[preds["gold"] != preds["cascade"]].to_csv(
        RESULTS_DIR / f"errors_{tag}.csv", index=False, encoding="utf-8")

    # Gráficos
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sweep_df["theta"], sweep_df["macro_f1"], marker="o", label="Cascata")
    ax.axhline(summary["tier1_only"]["macro_f1"], ls="--", color="gray", label="Só Tier 1")
    ax.axhline(summary["llm_only"]["macro_f1"], ls=":", color="black", label="Só LLM")
    ax.set(xlabel="Limiar θ", ylabel="F1 macro")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_fig(fig, f"f1_vs_theta_{tag}.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sweep_df["theta"], sweep_df["escalation_rate"] * 100, marker="o", color="tab:red")
    ax.set_xlabel("Limiar θ")
    ax.set_ylabel("Escalados para o LLM (%)", color="tab:red")
    ax2 = ax.twinx()
    ax2.plot(sweep_df["theta"], sweep_df["latency_ms"], marker="s", color="tab:blue")
    ax2.set_ylabel("Latência média (ms)", color="tab:blue")
    ax.grid(alpha=0.3)
    _save_fig(fig, f"cost_vs_theta_{tag}.png")

    print(json.dumps({k: v for k, v in summary.items() if k != "report_cascade_default"}, indent=2))
    print(summary["report_cascade_default"])
    print(sweep_df.round(3).to_string(index=False))


# -----------------------------------------------------------------------------
# ironia (só LLM)
# -----------------------------------------------------------------------------
def eval_irony(a):
    rows = load_data(DATA_DIR / f"irony_{a.split}.jsonl", a.n, a.seed)
    texts = [r["text"] for r in rows]
    y = np.array([bool(r["irony"]) for r in rows])
    RESULTS_DIR.mkdir(exist_ok=True)
    llm_out = llm_batch(texts, Tier2())
    pred = np.array([o["res"]["irony"] for o in llm_out])
    m = {
        "n": len(texts),
        "gold_irony_rate": float(y.mean()),
        "pred_irony_rate": float(pred.mean()),
        "precision_irony": float(precision_score(y, pred, pos_label=True, zero_division=0)),
        "recall_irony": float(recall_score(y, pred, pos_label=True, zero_division=0)),
        "f1_irony_class": float(f1_score(y, pred, pos_label=True)),
        "f1_baseline_flag_all": float(f1_score(y, np.ones_like(y), pos_label=True, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "latency_ms": float(np.mean([o["ms"] for o in llm_out])),
        "note": "tweet_eval irony é em inglês: mede a capacidade do LLM, não o PT.",
    }
    (RESULTS_DIR / "irony_metrics.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False, indent=2))


# -----------------------------------------------------------------------------
# analyze: significância e complementaridade (usa results/predictions_<tag>.csv)
# -----------------------------------------------------------------------------
def _mf1(y, p):
    return f1_score(y, p, average="macro", labels=_present(y), zero_division=0)


def _ci(vals):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _mcnemar_exact(b, c):
    """p-value exato (bilateral) do teste de McNemar a partir dos pares discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n))


def analyze(a):
    path = RESULTS_DIR / f"predictions_{a.tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Corre primeiro: python run.py sentiment ...")
    df = pd.read_csv(path)
    y, t1, llm = (df[c].to_numpy() for c in ("gold", "tier1", "llm"))
    conf = df["tier1_conf"].to_numpy()
    casc = df["cascade"].to_numpy() if a.theta == THETA else np.where(conf >= a.theta, t1, llm)
    systems = {"tier1": t1, "llm": llm, "cascade": casc}
    n = len(y)

    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, n, size=(a.boot, n))
    boots = {k: np.array([_mf1(y[i], p[i]) for i in idx]) for k, p in systems.items()}

    res = {"tag": a.tag, "n": n, "theta": a.theta, "bootstrap_resamples": a.boot}
    res["macro_f1"] = {
        k: {"value": float(_mf1(y, p)), "ci95": _ci(boots[k])} for k, p in systems.items()
    }
    delta = boots["cascade"] - boots["tier1"]
    res["cascade_minus_tier1"] = {
        "delta": float(_mf1(y, casc) - _mf1(y, t1)),
        "ci95": _ci(delta),
        "note": "se o IC inclui 0, a diferença não é distinguível de ruído",
    }

    ok = {k: p == y for k, p in systems.items()}
    b = int((ok["tier1"] & ~ok["cascade"]).sum())  # só o Tier 1 acerta
    c = int((~ok["tier1"] & ok["cascade"]).sum())  # só a cascata acerta
    res["mcnemar_tier1_vs_cascade"] = {
        "only_tier1_right": b, "only_cascade_right": c, "p_value": _mcnemar_exact(b, c),
    }
    res["complementarity_tier1_vs_llm"] = {
        "both_right": int((ok["tier1"] & ok["llm"]).sum()),
        "llm_fixes_tier1_error": int((~ok["tier1"] & ok["llm"]).sum()),
        "llm_breaks_tier1_hit": int((ok["tier1"] & ~ok["llm"]).sum()),
        "both_wrong": int((~ok["tier1"] & ~ok["llm"]).sum()),
        "oracle_accuracy": float((ok["tier1"] | ok["llm"]).mean()),
    }
    res["recall_per_class"] = {
        k: dict(zip(LABELS, map(float, recall_score(y, p, labels=LABELS, average=None, zero_division=0))))
        for k, p in systems.items()
    }
    if "llm_irony" in df:
        flag = df["llm_irony"].astype(bool).to_numpy()

        def acc(mask, k):
            return float(ok[k][mask].mean()) if mask.any() else None

        res["by_llm_irony_flag"] = {
            "flagged": int(flag.sum()),
            "tier1_acc_flagged": acc(flag, "tier1"), "llm_acc_flagged": acc(flag, "llm"),
            "tier1_acc_unflagged": acc(~flag, "tier1"), "llm_acc_unflagged": acc(~flag, "llm"),
        }

    if "gold_irony" in df:
        g = df["gold_irony"].astype(bool).to_numpy()
        res["by_gold_irony"] = {
            name: {"n": int(m.sum()), **{f"acc_{k}": float(ok[k][m].mean()) for k in systems}}
            for name, m in (("ironic", g), ("non_ironic", ~g)) if m.any()
        }

    (RESULTS_DIR / f"analysis_{a.tag}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


# -----------------------------------------------------------------------------
# annotate: anotação interativa às cegas (não mostra nenhuma previsão do sistema)
# -----------------------------------------------------------------------------
def annotate(a):
    path = Path(a.path)
    path.parent.mkdir(exist_ok=True)
    rows = read_jsonl(path) if path.exists() else []
    done = {r["text"] for r in rows}
    keys = {"-": "negative", "0": "neutral", "+": "positive"}
    print(f"{len(rows)} exemplos em {path}")
    queue = None
    if a.source:  # um texto por linha, por anotar: só tens de responder às etiquetas
        lines = [l.strip() for l in Path(a.source).read_text(encoding="utf-8").splitlines() if l.strip()]
        todo = [l for l in lines if l not in done]
        queue = iter(todo)
        print(f"{len(todo)} textos por anotar em {a.source}. Sentimento: - negativo, 0 neutro, + positivo, q sair.")
    else:
        print("Cola um texto numa só linha (Enter vazio termina). Sentimento: - negativo, 0 neutro, + positivo, q sair.")
    while True:
        if queue is not None:
            text = next(queue, "")
            if text:
                print(f"\nTexto: {text}")
        else:
            text = input("\nTexto: ").strip()
        if not text:
            break
        if text in done:
            print("  já anotado, a saltar")
            continue
        s = ""
        while s not in keys and s != "q":
            s = input("  Sentimento [- / 0 / + / q]: ").strip().lower()
        if s == "q":
            break
        irony = input("  Irónico? [s/N]: ").strip().lower() == "s"
        row = {"text": text, "sentiment": keys[s], "irony": irony}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        done.add(text)
    counts = pd.Series([r["sentiment"] for r in rows]).value_counts().to_dict()
    print(f"\nTotal: {len(rows)} | por classe: {counts} | irónicos: {sum(r['irony'] for r in rows)}")


# -----------------------------------------------------------------------------
# figures: gráficos do relatório, lidos de results/ (os números nunca ficam desatualizados)
# -----------------------------------------------------------------------------
def _read_sweep(tag):
    p = RESULTS_DIR / f"sweep_{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def _read_json(name):
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pt(x):
    return f"{x:.2f}".replace(".", ",")


def figures(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ext = a.format
    sw = {t: _read_sweep(t) for t in ("pt_tweets_hint", "pt_tweets", "custom_hint", "custom")}
    m_tw = _read_json("metrics_pt_tweets_hint.json") or _read_json("metrics_pt_tweets.json")
    m_cu_hint = _read_json("metrics_custom_hint.json")
    m_cu = m_cu_hint or _read_json("metrics_custom.json")
    marks = ["o", "s"]
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # vírgula decimal, como no texto

    def style(ax):
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.tick_params(labelsize=8)

    def save(fig, name):
        fig.tight_layout()
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print("  ->", path)

    # Figura 1: F1 macro em função de θ
    panels = []
    if sw["pt_tweets_hint"] is not None or sw["pt_tweets"] is not None:
        panels.append(("(a) Tweets PT", m_tw, False,
                       [("Cascata (revisor)", sw["pt_tweets_hint"]),
                        ("Cascata (independente)", sw["pt_tweets"])]))
    if sw["custom_hint"] is not None or sw["custom"] is not None:
        panels.append(("(b) PT-PT sintético", m_cu, True,
                       [("Cascata (revisor)", sw["custom_hint"]),
                        ("Cascata (independente)", sw["custom"])]))
    if not panels:
        raise SystemExit("Sem resultados em results/. Corre primeiro: python run.py sentiment ...")
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 2.7), sharey=True, squeeze=False)
    for i, (ax, (title, m, show_llm, lines)) in enumerate(zip(axes[0], panels)):
        for j, (label, df) in enumerate([l for l in lines if l[1] is not None]):
            ax.plot(df["theta"], df["macro_f1"], marker=marks[j % 2], ms=3, label=label)
        if m:
            ax.axhline(m["tier1_only"]["macro_f1"], ls="--", color="gray", label="Só Tier 1")
        if show_llm and m_cu_hint:
            ax.axhline(m_cu_hint["llm_only"]["macro_f1"], ls=":", color="black", label="Só LLM (revisor)")
        ax.set_title(f"{title} (n={m['n']})" if m else title, fontsize=9)
        ax.set_xlabel(r"Limiar $\theta$")
        ax.grid(alpha=0.3)
        style(ax)
        ax.legend(fontsize=7.5, loc="lower left" if i == 0 else "lower right")
    axes[0][0].set_ylabel("F1 macro")
    save(fig, "fig_theta")

    # Figura 2: F1 macro em função da latência média (custo-qualidade)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, (label, df) in enumerate([("Tweets PT (revisor)", sw["pt_tweets_hint"]),
                                     ("PT-PT sintético (revisor)", sw["custom_hint"])]):
        if df is not None:
            ax.plot(df["latency_ms"] / 1000, df["macro_f1"], marker=marks[j % 2], ms=3, label=label)
    ax.set_xlabel("Latência média por texto (s, CPU)")
    ax.set_ylabel("F1 macro")
    ax.grid(alpha=0.3)
    style(ax)
    ax.legend(fontsize=7.5)
    save(fig, "fig_custo")

    # Figura 2b: F1 macro em função da % de textos escalados (comparável entre conjuntos,
    # ao contrário da latência, que depende da velocidade do LLM em cada corrida)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for j, (label, df) in enumerate([("Tweets PT (revisor)", sw["pt_tweets_hint"]),
                                     ("PT-PT sintético (revisor)", sw["custom_hint"])]):
        if df is not None:
            ax.plot(df["escalation_rate"] * 100, df["macro_f1"], marker=marks[j % 2], ms=3, label=label)
    ax.set_xlabel("Textos escalados para o LLM (%)")
    ax.set_ylabel("F1 macro")
    ax.grid(alpha=0.3)
    style(ax)
    ax.legend(fontsize=7.5)
    save(fig, "fig_escalados")

    # Figura 3 (opcional): exatidão por ironia real, precisa de `analyze --tag custom_hint`
    an = _read_json("analysis_custom_hint.json")
    if an and "by_gold_irony" in an:
        groups = [(g, n) for g, n in (("ironic", "Irónicos"), ("non_ironic", "Não irónicos"))
                  if g in an["by_gold_irony"]]
        systems = [("acc_tier1", "Tier 1", "gray"), ("acc_llm", "LLM (revisor)", "black"),
                   ("acc_cascade", "Cascata", "C0")]
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        width = 0.25
        for j, (k, lab, color) in enumerate(systems):
            vals = [an["by_gold_irony"][g][k] for g, _ in groups]
            xs = [i + (j - 1) * width for i in range(len(vals))]
            ax.bar(xs, vals, width, label=lab, color=color)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.015, _pt(v), ha="center", fontsize=6.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{n}\n(n={an['by_gold_irony'][g]['n']})" for g, n in groups], fontsize=8)
        ax.set_ylabel("Exatidão")
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.yaxis.set_major_formatter(comma)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, ncol=3, loc="upper center")
        save(fig, "fig_ironia")
    else:
        print("  (fig_ironia ignorada: corre `python run.py analyze --tag custom_hint` primeiro)")


# -----------------------------------------------------------------------------
# serve: interface web local (HTML + JS sem dependências externas, só biblioteca padrão)
# -----------------------------------------------------------------------------
def _results_payload():
    datasets = []
    for mpath in sorted(RESULTS_DIR.glob("metrics_*.json")):
        tag = mpath.stem.replace("metrics_", "")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        sw = _read_sweep(tag)
        item = {
            "tag": tag, "n": m.get("n"), "mode": m.get("llm_mode", "independent"),
            "tier1": m["tier1_only"], "llm": m["llm_only"], "cascade": m["cascade_default"],
            "sweep": sw.to_dict("records") if sw is not None else [],
        }
        an = _read_json(f"analysis_{tag}.json")
        if an:
            item["analysis"] = {k: an.get(k) for k in (
                "cascade_minus_tier1", "mcnemar_tier1_vs_cascade",
                "complementarity_tier1_vs_llm", "by_gold_irony")}
        datasets.append(item)
    return {"datasets": datasets, "irony": _read_json("irony_metrics.json")}


def serve(a):
    import threading
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    page = ROOT / "web" / "index.html"
    if not page.exists():
        raise SystemExit(f"{page} não existe.")
    casc = Cascade(theta=THETA)
    lock = threading.Lock()  # o llama.cpp não é thread-safe: um pedido de cada vez
    if a.warmup:
        print("A carregar o LLM (demora um pouco)...")
        casc.tier2

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload, ctype="application/json; charset=utf-8"):
            body = payload if isinstance(payload, bytes) else json.dumps(
                payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _status(self):
            return {"llm_loaded": casc._tier2 is not None, "theta": THETA, "hint_default": casc.hint}

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send(200, self._status())
            elif path == "/api/results":
                self._send(200, _results_payload())
            else:
                self._send(404, {"error": "não encontrado"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/warmup":
                    with lock:
                        casc.tier2
                    return self._send(200, self._status())
                if self.path != "/api/analyze":
                    return self._send(404, {"error": "não encontrado"})
                text = str(data.get("text", "")).strip()[:2000]
                if not text:
                    return self._send(400, {"error": "Texto vazio."})
                theta = min(1.0, max(0.0, float(data.get("theta", THETA))))
                with lock:
                    r = casc.predict(text, theta=theta, hint=bool(data.get("hint", False)))
                self._send(200, asdict(r))
            except Exception as e:  # erro legível na interface em vez de ligação cortada
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}"
    print(f"Interface em {url}  (Ctrl+C para terminar)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nTerminado.")
    finally:
        srv.server_close()


# -----------------------------------------------------------------------------
# predict (um texto)
# -----------------------------------------------------------------------------
def predict(a):
    r = Cascade(theta=a.theta, hint=a.hint or LLM_USE_HINT).predict(" ".join(a.text))
    print(json.dumps(asdict(r), ensure_ascii=False, indent=2))


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--split", default="test")
    common.add_argument("--n", type=int, default=300)
    common.add_argument("--seed", type=int, default=42)

    sub.add_parser("download", help="descarrega modelos e datasets").set_defaults(fn=download)

    s = sub.add_parser("sentiment", parents=[common], help="ablação e varrimento de θ")
    s.add_argument("--dataset", choices=["pt", "custom"], default="pt")
    s.add_argument("--path", default=str(DATA_DIR / "custom_pt_pt.jsonl"))
    s.add_argument("--hint", action="store_true",
                   help="LLM em modo revisor (recebe a previsão do Tier 1)")
    s.set_defaults(fn=eval_sentiment)

    sub.add_parser("irony", parents=[common], help="deteção de ironia").set_defaults(fn=eval_irony)

    fg = sub.add_parser("figures", help="gráficos do relatório, a partir de results/")
    fg.add_argument("--out", default="figures")
    fg.add_argument("--format", choices=["pdf", "png"], default="pdf")
    fg.set_defaults(fn=figures)

    sv = sub.add_parser("serve", help="interface web local (offline)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--warmup", action="store_true", help="carrega o LLM ao arrancar")
    sv.add_argument("--no-browser", action="store_true", help="não abre o navegador")
    sv.set_defaults(fn=serve)

    ann = sub.add_parser("annotate", help="anota o dataset próprio, às cegas")
    ann.add_argument("--path", default=str(DATA_DIR / "custom_pt_pt.jsonl"))
    ann.add_argument("--source", help="ficheiro .txt com um texto por linha para anotar")
    ann.set_defaults(fn=annotate)

    an = sub.add_parser("analyze", help="IC bootstrap, McNemar e complementaridade")
    an.add_argument("--tag", default="pt_tweets_hint")
    an.add_argument("--theta", type=float, default=THETA)
    an.add_argument("--boot", type=int, default=1000)
    an.add_argument("--seed", type=int, default=42)
    an.set_defaults(fn=analyze)

    p = sub.add_parser("predict", help="cascata num texto")
    p.add_argument("text", nargs="+")
    p.add_argument("--theta", type=float, default=THETA)
    p.add_argument("--hint", action="store_true", help="LLM em modo revisor")
    p.set_defaults(fn=predict)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()