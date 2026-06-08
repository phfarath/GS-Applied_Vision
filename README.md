# GS Applied Computer Vision — Detecção de Detritos Espaciais (SpotGEO)

**Integrantes:** Pedro Farath — RM98608 · Lucca Vilaça — RM551538 · João Victor — RM550453 · Juliana Maita — RM99224 · Luana Cabezaolias — RM99320

Classificação binária de frames de telescópio (`limpo` vs. `objeto presente`) com **duas CNNs
implementadas do zero** em `tensorflow.keras`, no contexto do desafio **SpotGEO/ESA** de *Space
Situational Awareness*.

**Demo no ar:** https://gs-acv-4esr.streamlit.app (clique em "Gerar exemplo COM objeto" para ver a CNN classificando).

**Por que importa.** A órbita da Terra tem **+100.000 objetos rastreados** (satélites mortos, estágios
de foguete, fragmentos) a ~28.000 km/h; cada colisão gera centenas de novos detritos — a *síndrome de
Kessler*, que pode inutilizar faixas orbitais por décadas. Gerir esse risco começa por **detectar onde
os objetos estão**: esta é a porta de entrada do pipeline (detecção → previsão de risco → resposta) e o
elo da Indústria Espacial com os **ODS 9** (infraestrutura orbital) e **13** (monitoramento climático
por satélite depende de uma órbita segura).

> **Relatório completo:** veja [`RELATORIO.md`](RELATORIO.md) (contexto, método, resultados,
> diagnóstico metodológico, limitações e conclusão).

## Resultados (resumo)

| Métrica | CNN-A (baseline) | CNN-B (melhorada) |
|---|---|---|
| Acurácia teste (in-distribution) | **0.995** | **0.997** |
| Generalização (OOD moderado) | 0.640 | **0.778** |

- Ambas superam o limiar de 88% do edital com folga e **saturam** a tarefa in-distribution (~0.99,
  classes sintéticas separáveis) — não é overfit (treino ≈ validação ≈ teste). Um experimento de
  calibração confirma que a diferença A vs B não existe nesse regime.
- A CNN-B (BatchNorm + Dropout + L2 + GlobalMaxPooling) **generaliza melhor sob deslocamento de
  distribuição** (0.778 vs 0.640, gap +0.138) — é onde a regularização se prova.
- **Validação no real (`spotgeo_real/`):** o modelo sintético cai para ~0.50 nos frames reais
  (*domain shift*, SNR~1) — documentado como limitação física, não bug.

## Estrutura

```
acv_debris_detection_keras.ipynb   # notebook principal (2 CNNs do zero, avaliação) — executado
RELATORIO.md                       # relatório completo
app.py                             # demo Streamlit (carrega cnn_b_debris.keras)
cnn_b_debris.keras                 # CNN-B treinada (sintético) — pronta para a demo
architecture.txt                   # arquitetura (model.summary) das duas CNNs
meta.txt                           # normalização da demo: MEAN,STD,SIZE
requirements.txt                   # tensorflow-cpu, streamlit, pillow, numpy
script.py                          # utilitário que gerou spotgeo_real/ a partir de train/
spotgeo_real/                      # 24 frames reais (sonda de domain shift, §5.1)
demo_samples/                      # frames sintéticos prontos para testar a demo
```

## Como rodar

1. **Notebook** (Google Colab recomendado, `Runtime → T4 GPU → Run all`):
   ```
   acv_debris_detection_keras.ipynb
   ```
   As seções 1–13 geram o dado sintético, treinam CNN-A e CNN-B, avaliam (acurácia, matriz de
   confusão, OOD), fazem a sonda de domain shift e salvam `cnn_b_debris.keras` + `meta.txt`. A
   primeira célula (setup) baixa `spotgeo_real/` do GitHub se o runtime do Colab não o tiver.

2. **Demo** (`cnn_b_debris.keras` + `meta.txt` já incluídos no repo):
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
   A demo tem botões **"Gerar exemplo COM objeto / LIMPO"** que criam um frame **sintético** ao vivo
   (o domínio do modelo) e mostram a classificação — é a forma de ver o modelo acertando. Também aceita
   upload de frames próprios. **Importante:** frames **reais** do SpotGEO (ex.: `spotgeo_real/`) tendem a
   `limpo` por *domain shift* (objeto real tem SNR~1, quase invisível num frame único — ver §5.1 do
   RELATORIO); isso é esperado, não é falha. Amostras sintéticas prontas em `demo_samples/`.

## Dados

O treino usa frames **sintéticos** gerados pelo próprio notebook (não requer download). Para a sonda
de domain shift, o subconjunto `spotgeo_real/` (24 frames reais do desafio
[SpotGEO/ESA](https://kelvins.esa.int/spot-the-geo-satellites/)) já está versionado no repositório.
