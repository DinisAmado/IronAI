# IronAI — Cascata local de sentimento (PT) com ABSA e ironia

Trabalho Final de CLN (UBI 2025/26). Sistema 100% *offline* em operação: um classificador pequeno (Tier 1, XLM-R) decide os casos fáceis e um LLM local quantizado (Tier 2, `llama.cpp`) trata os ambíguos, devolvendo sentimento por aspeto (ABSA), deteção de ironia e uma justificação curta em JSON restrito por gramática.

## Estrutura do projeto

| Ficheiro | Conteúdo |
|---|---|
| `core.py` | Configuração, leitura de dados, Tier 1, Tier 2 (*prompt* + *schema* JSON) e cascata |
| `run.py` | CLI: `download`, `sentiment`, `irony`, `analyze`, `figures`, `predict`, `annotate`, `serve` |
| `web/index.html` | Interface web local (HTML, CSS e JS sem dependências externas), servida por `python run.py serve` |
| `app.py` | Demo alternativa em Streamlit |
| `data/custom_pt_pt.sample.jsonl` | Exemplo do formato do dataset próprio |
| `data/custom_pt_pt.jsonl` | Dataset sintético PT-PT (151 exemplos) usado na avaliação |

Tudo o que se ajusta (modelos, limiar $\theta$, *prompt*, exemplos *few-shot*) está centralizado em `core.py`. As pastas `models/`, `data/*.jsonl` (externos) e `results/` são criadas em execução.

## Execução no Google Colab (GPU T4)

```python
# 1. Instalar dependências (a roda pré-compilada evita ~10 min de compilação)
!pip install -q llama-cpp-python --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cu124](https://abetlen.github.io/llama-cpp-python/whl/cu124)
!pip install -q transformers datasets huggingface_hub scikit-learn matplotlib tqdm streamlit

# 2. Entrar no diretório e descarregar os modelos (online, uma só vez)
%cd IronAI
!python run.py download

# 3. Avaliar (100% offline a partir daqui)
!python run.py sentiment --dataset pt --n 300
!python run.py sentiment --dataset pt --n 300 --hint   # LLM como revisor do Tier 1
!python run.py irony --n 200
!python run.py sentiment --dataset custom --n 151
!python run.py sentiment --dataset custom --n 151 --hint

# 4. Análise estatística (usa as previsões guardadas, não chama o LLM)
!python run.py analyze --tag pt_tweets_hint
!python run.py analyze --tag pt_tweets
!python run.py analyze --tag custom_hint
!python run.py analyze --tag custom

# 5. Gerar gráficos do relatório (fig_theta, fig_escalados, fig_ironia em results/figures/)
!python run.py figures

# 6. Teste rápido numa frase
!python run.py predict "Que maravilha, o comboio atrasou outra vez."
```

Se a roda `cu124` falhar, compila de raiz (demora alguns minutos):
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python
```
Sem GPU, define `LLM_N_GPU_LAYERS = 0` em `core.py` (funciona em CPU, mas com maior latência).

### Windows — Erro `0xc000001d` ao carregar o LLM

As rodas recentes do `llama-cpp-python` usam instruções AVX512. Em CPUs sem suporte AVX512 (ex.: Intel Core i5-1240P) ocorre erro de "instrução ilegal", e compilar de raiz exige o Visual Studio. A versão `0.3.2` funciona sem compilador e já está fixada no `requirements.txt` (`pip install -r requirements.txt`). Instalação manual:

```bash
pip install llama-cpp-python==0.3.2 --force-reinstall --no-cache-dir --only-binary=:all: --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cpu](https://abetlen.github.io/llama-cpp-python/whl/cpu)
```

## Dataset PT-PT

### Dataset PT-PT incluído (sintético)

O ficheiro `data/custom_pt_pt.jsonl` contém 151 exemplos (53 negativos, 54 positivos, 44 neutros; 43 irónicos) gerados por um LLM (Claude, Anthropic), **não** anotados por humanos nem recolhidos de utilizadores reais. Conforme documentado no relatório, as etiquetas refletem a intenção de escrita e a proporção de ironia (28%) é artificialmente superior à de texto natural.

### Anotar novos exemplos próprios

É possível acrescentar ou criar um conjunto próprio anotado manualmente no terminal com:

```bash
python run.py annotate
```

Ou editar o ficheiro `.jsonl` diretamente seguindo o esquema de `data/custom_pt_pt.sample.jsonl` e avaliar com:

```bash
python run.py sentiment --dataset custom --path data/custom_pt_pt.jsonl --n 150
```

## Resultados gerados em `results/`

| Ficheiro | Descrição |
|---|---|
| `metrics_<tag>.json` | Ablação (só Tier 1, só LLM, cascata) e relatório por classe |
| `sweep_<tag>.csv` | F1 macro, taxa de escalonamento e latência para cada $\theta$ |
| `f1_vs_theta_<tag>.png`, `cost_vs_theta_<tag>.png` | Gráficos exploratórios por execução |
| `errors_<tag>.csv`, `predictions_<tag>.csv` | Análise qualitativa de erros e previsões detalhadas |
| `irony_metrics.json` | Métricas de deteção de ironia (precisão, *recall*, *baseline*) |
| `figures/*.pdf` | Gráficos finais do relatório (`python run.py figures`, lê `results/`) |
| `analysis_<tag>.json` | IC *bootstrap* (95%), teste de McNemar, complementaridade Tier 1 vs LLM e *recall* por classe |
| `llm_cache_<hash>.jsonl` | Cache local do LLM (invalida-se automaticamente se o modelo ou *prompt* mudar) |

## Demo offline

### Interface web local (recomendada)

Servida localmente sem qualquer dependência ou recurso externo:

```bash
python run.py serve --warmup
```

Abre `http://127.0.0.1:8000`, pré-carrega o LLM no arranque (evitando espera na primeira escalada) e aceita apenas ligações locais (`127.0.0.1`). Opções disponíveis: `--port`, `--no-browser`. Permite testar frases em tempo real (ajustando $\theta$ e alternando entre modo independente e revisor) e consultar os resultados guardados em `results/`.

### Alternativa em Streamlit

```bash
streamlit run app.py
```

Para validar o funcionamento 100% *offline*, basta desligar o acesso à rede e executar `python run.py predict` ou a interface web (os modelos carregam exclusivamente a partir de `models/`).

## Dois modos de operação do LLM

- **Independente** (por omissão): o LLM classifica o texto sem ver a previsão do Tier 1.
- **Revisor** (`--hint`): o LLM recebe a previsão e a confiança do Tier 1 e confirma ou corrige. Os resultados são guardados com o sufixo `_hint`. Para usar este modo por omissão na demo e no `predict`, define `LLM_USE_HINT = True` em `core.py` (ou passa `--hint` no CLI).

## Empacotamento para entrega (Moodle)

O arquivo `.zip` de submissão deve conter apenas o relatório em PDF (`IronAI_Relatorio_CLN.pdf`), o código-fonte, `README.md`, `requirements.txt` e os resultados leves (`results/*.png`, `*.csv`, `*.json`), respeitando o limite máximo de **10 MB**. Antes de gerar o `.zip`, remove:
- `models/` (pesos dos modelos descarregados)
- `results/llm_cache_*.jsonl` (ficheiros de cache)
- `__pycache__/` e ficheiros auxiliares de compilação LaTeX (`.aux`, `.log`, `.out`, `.bbl`, `.blg`)

## Notas

- O subconjunto `irony` do `tweet_eval` é em inglês: serve para avaliar a capacidade base do LLM na deteção de ironia, enquanto a ironia em português é avaliada no dataset PT-PT.
- O Tier 1 foi pré-treinado em tweets multilingues, pelo que o conjunto `PT-tweets` representa o cenário dentro do domínio; o conjunto PT-PT testa a capacidade da cascata fora de domínio e perante ironia frequente.
