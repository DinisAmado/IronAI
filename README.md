# Cascata local de sentimento (PT) com ABSA e ironia

Trabalho Final de CLN. Sistema 100% offline em operação: um classificador pequeno
(Tier 1, XLM-R) decide os casos fáceis e um LLM local quantizado (Tier 2, llama.cpp)
trata os ambíguos, devolvendo sentimento por aspeto, deteção de ironia e uma
justificação curta em JSON restrito por gramática.

## Estrutura

| Ficheiro | Conteúdo |
|---|---|
| `core.py` | configuração, leitura de dados, Tier 1, Tier 2 (prompt + schema JSON) e cascata |
| `run.py` | CLI: `download`, `sentiment`, `irony`, `predict` (avaliação, gráficos, erros) |
| `web/index.html` | interface web local (HTML, CSS e JS sem dependências externas), servida por `python run.py serve` |
| `app.py` | demo alternativa em Streamlit |
| `data/custom_pt_pt.sample.jsonl` | formato do dataset próprio |

Tudo o que se ajusta (modelos, θ, prompt, exemplos few-shot) está em `core.py`.
`models/`, `data/*.jsonl` e `results/` são criados em execução.

## Execução no Colab (GPU T4)

```python
# 1. Instalar (a roda pré-compilada evita ~10 min de compilação)
!pip install -q llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
!pip install -q transformers datasets huggingface_hub scikit-learn matplotlib tqdm streamlit

# 2. Descarregar tudo (online, uma só vez)
%cd cln_sentiment
!python run.py download

# 3. Avaliar (offline a partir daqui)
!python run.py sentiment --dataset pt --n 300
!python run.py sentiment --dataset pt --n 300 --hint   # LLM como revisor do Tier 1
!python run.py irony --n 300

# 4. Significância (usa as previsões guardadas, não chama o LLM)
!python run.py analyze --tag pt_tweets_hint

# 5. Gráficos do relatório (fig_theta, fig_custo, fig_ironia em figures/)
!python run.py figures

# 6. Teste rápido numa frase
!python run.py predict "Que maravilha, o comboio atrasou outra vez."
```

Se a roda cu124 falhar, compila de raiz (demora):
`CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python`.
Sem GPU, põe `LLM_N_GPU_LAYERS = 0` em `core.py` (funciona, mas é lento).

### Windows, erro `0xc000001d` ao carregar o LLM

As rodas recentes do `llama-cpp-python` usam instruções AVX512. Em CPUs sem elas (ex.: i5-1240P)
dá "instrução ilegal", e compilar exige o Visual Studio. A versão 0.3.2 funciona sem compilador,
e o `requirements.txt` já a fixa (`pip install -r requirements.txt`). Instalação manual:

```
pip install llama-cpp-python==0.3.2 --force-reinstall --no-cache-dir --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## Dataset próprio PT-PT (recomendado)

Cria `data/custom_pt_pt.jsonl` com 100 a 150 comentários anotados por ti, às cegas (sem ver as
previsões do sistema). Podes anotar no terminal com `python run.py annotate` (acrescenta ao ficheiro)
ou editar o jsonl à mão (formato em `data/custom_pt_pt.sample.jsonl`). Depois corre:

```
python run.py sentiment --dataset custom --path data/custom_pt_pt.jsonl --n 150
```

### Dataset PT-PT incluído (sintético)

`data/custom_pt_pt.jsonl` tem 151 exemplos (53 negativos, 54 positivos, 44 neutros, 43 irónicos)
gerados por um LLM, **não** anotados por humanos nem recolhidos de utilizadores reais. As etiquetas são
as pretendidas na escrita. A proporção de ironia (28%) é artificialmente alta. Declara isto no relatório,
revê as etiquetas de que discordares e, se possível, junta exemplos reais com `python run.py annotate`.

## O que sai em `results/`

| Ficheiro | Para quê |
|---|---|
| `metrics_<tag>.json` | ablação (só Tier 1, só LLM, cascata) e relatório por classe |
| `sweep_<tag>.csv` | F1, escalonamento e latência para cada θ |
| `f1_vs_theta_<tag>.png`, `cost_vs_theta_<tag>.png` | gráficos para o relatório |
| `errors_<tag>.csv`, `predictions_<tag>.csv` | análise qualitativa de erros |
| `irony_metrics.json` | deteção de ironia (precisão, recall, baseline) |
| `figures/*.pdf` | gráficos do relatório (`python run.py figures`, lê `results/`) |
| `analysis_<tag>.json` | IC bootstrap, McNemar, complementaridade Tier 1 vs LLM, recall por classe |
| `llm_cache_<hash>.jsonl` | cache do LLM, invalida-se sozinha se mudares modelo ou prompt |

## Demo offline

Interface web (recomendada), sem nenhum recurso externo:

```
python run.py serve --warmup
```

Abre `http://127.0.0.1:8000`, carrega o LLM ao arrancar (evita a espera na primeira escalada) e
só aceita ligações deste computador. Opções: `--port`, `--no-browser`. Mostra a análise de um texto
(com θ e modo independente ou revisor à escolha) e os resultados guardados em `results/`.

Alternativa em Streamlit:


`streamlit run app.py` (local) ou, no Colab, `run.py predict` e os gráficos de `results/`.
Para provar o modo offline, desliga a rede, corre `run.py predict` e mostra que continua
a funcionar (os modelos estão em `models/`).

## Entrega

O zip final leva apenas código, README, `requirements.txt`, `results/*.png|csv|json`
e o relatório PDF. Apaga `models/` e `results/llm_cache_*.jsonl` antes de zipar
(limite de 10 MB no Moodle).

## Dois modos para o LLM

- **Independente** (por omissão): o LLM classifica sem ver o Tier 1.
- **Revisor** (`--hint`): o LLM recebe a previsão e a confiança do Tier 1 e confirma ou corrige.
  Os resultados ficam em ficheiros com sufixo `_hint`. Para a demo e o `predict` usarem este modo,
  põe `LLM_USE_HINT = True` em `core.py` (ou usa `predict --hint`).

## Notas

- O `tweet_eval` de ironia é em inglês: mede a capacidade do LLM e não o PT.
  A ironia em PT avalia-se no dataset próprio.
- O Tier 1 foi pré-treinado em tweets multilingues, por isso o PT-tweets é o caso
  mais favorável a ele. O dataset próprio PT-PT é onde a cascata deve brilhar.