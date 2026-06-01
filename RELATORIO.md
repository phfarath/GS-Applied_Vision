# Detecção de Detritos Espaciais como Classificação de Imagens
### ACV — Applied Computer Vision · Global Solution 2026/1 (Indústria Espacial)

> **Integrantes:** Pedro Farath — RM98608 · Lucca Vilaça — RM551538 · João Victor — RM550453 · Juliana Maita — RM99224 · Luana Cabezaolias — RM99320
> **Repositório:** https://github.com/phfarath/GS-Applied_Vision
> **Demo (Streamlit Cloud):** https://gs-acv-4esr.streamlit.app
> **Vídeo (≤3 min):** [PREENCHER: link do YouTube]

---

## 1. Contexto e problema

**O problema de fundo.** A órbita da Terra abriga **mais de 6.000 satélites ativos** e **mais de
100.000 objetos rastreados** (satélites mortos, estágios de foguete, fragmentos de colisões), todos a
~28.000 km/h. Cada colisão gera centenas de novos fragmentos — a *síndrome de Kessler*, uma reação em
cadeia que pode inutilizar faixas orbitais por décadas. Gerir esse risco exige, antes de tudo, **saber
onde os objetos estão**: é o domínio do *Space Situational Awareness* (SSA). Detectar objetos a partir
de imagens de telescópio é a **porta de entrada** desse pipeline — sem detecção não há rastreio, sem
rastreio não há previsão de risco nem resposta.

A órbita geoestacionária (GEO, ~36.000 km) está cada vez mais povoada de satélites ativos e
**detritos** (estágios de foguete, satélites inertes, fragmentos de colisões). Detectá-los a
partir de imagens de telescópio terrestre é um problema real de SSA —
é exatamente o cenário do desafio **SpotGEO/ESA**.

Neste trabalho tratamos a tarefa como **classificação binária de imagens** (o que o edital pede —
pág. 10: *classificação de imagens*, *CNN do zero*, *≥2 arquiteturas*, *acurácia ≥88%*):

- **`limpo` (classe 0):** o frame contém apenas estrelas e ruído de céu.
- **`objeto presente` (classe 1):** há ao menos um detrito/satélite no campo.

Não é detecção com caixas delimitadoras — é uma decisão por frame.

**Conexão com os ODS:** o monitoramento de detritos é infraestrutura crítica para a sustentabilidade
do espaço — alinha-se ao **ODS 9** (indústria, inovação e infraestrutura: proteger a infraestrutura
orbital de satélites) e ao **ODS 13** (ação climática: a constelação de satélites de observação da
Terra, essencial ao monitoramento climático, depende de uma órbita segura e livre de colisões).

**Física do SpotGEO (motiva o desenho do dado):** a câmera fixa expõe por ~40 s. Nesse intervalo,
as **estrelas** se movem no referencial inercial e aparecem como **rastros** (linhas); um **objeto
GEO**, que acompanha a rotação da Terra, aparece como um **ponto**. Logo, em princípio, **a forma**
(ponto compacto vs. rastro alongado) é o que separa as classes — não o brilho.

---

## 2. Dataset

### 2.1 Sintético (treino/validação/teste — base do edital)
Geramos os frames proceduralmente (`make_frame`), o que dá controle total de volume e balanço:

- **Estrelas:** rastros (linhas de gaussianas) com mesma direção e comprimento no frame.
- **Objeto:** uma fonte pontual (gaussiana ~PSF) em 50% dos frames.
- **Fundo:** gradiente leve de céu (~0.24) + ruído gaussiano, calibrado ao real.
- Volumes: **2500 treino / 600 validação / 600 teste**, 64×64, 1 canal, balanço 50/50, seeds
  distintas por split (sem vazamento).

### 2.2 Real (SpotGEO/ESA — validação e bônus)
- `spotgeo_real/`: 24 frames reais (12 `obj` + 12 `clean`) extraídos do dataset oficial, usados na
  **sonda de domain shift**.
- `train/` (1280 sequências × 5 frames = **6400 frames**) + `train_anno.json` (anotações oficiais):
  usados na **seção bônus**, treinando um classificador diretamente no dado real
  (`label = num_objects > 0`).

---

## 3. Método

Duas CNNs **implementadas do zero** (sem pesos pré-treinados), em `tensorflow.keras`:

| | **CNN-A (baseline)** | **CNN-B (melhorada)** |
|---|---|---|
| Blocos convolucionais | 3 (1 conv cada) | 4 (2 convs cada) |
| BatchNorm | não | sim |
| Dropout | não | sim (0.05→0.30) |
| Regularização L2 | não | sim (1e-4) |
| Cabeça | Flatten + Dense(128) | **GlobalMaxPooling** |
| Saída | Dense(2), logits | Dense(2), logits |

- **Normalização:** padronização por média/desvio do conjunto de treino.
- **Augmentation** (válida para frames de céu): flips horizontais/verticais e rotações de 90°.
- **Treino:** Adam (lr 1e-3), `SparseCategoricalCrossentropy(from_logits=True)`, até 20 épocas com
  `EarlyStopping` (paciência 6, `restore_best_weights`).

**Decisão técnica — por que GlobalMaxPooling na CNN-B (e não Average):** o alvo é um objeto
**pequeno e localizado**. O *average*-pooling global dilui o pico do objeto pelo número de posições
espaciais e, na prática, faz o treino **colapsar** para "prever sempre limpo". O *max*-pooling
global preserva a resposta de pico no local do objeto, tornando o treino **estável**. Esta escolha
foi validada empiricamente (ver §6).

---

## 4. Resultados

> Valores medidos na execução do notebook (Colab T4, `Run all`). As células de treino têm
> `EarlyStopping` com `restore_best_weights`; variação típica de ±0.02–0.05 por seed.

### 4.1 Acurácia no teste (in-distribution)

| Modelo | Acurácia (teste sintético) | Atende edital (≥88%)? |
|---|---|---|
| CNN-A | **0.995** | ✅ |
| CNN-B | **0.997** | ✅ |

Ambas superam o limiar de 88% com folga.

### 4.2 Matriz de confusão (CNN-B)
Conjunto de teste: 600 frames (300 `limpo` + 300 `objeto`).

|  | Predito: limpo | Predito: objeto |
|---|---|---|
| **Real: limpo** | 298 (TN) | 2 (FP) |
| **Real: objeto** | 0 (FN) | 300 (TP) |

`classification_report` (CNN-B):

| Classe | Precision | Recall | F1 | Suporte |
|---|---|---|---|---|
| `limpo` | 1.000 | 0.993 | 0.997 | 300 |
| `objeto` | 0.993 | 1.000 | 0.997 | 300 |
| **accuracy** | | | **0.997** | 600 |

(Referência CNN-A: acurácia 0.995; `limpo` P=0.997 R=0.993, `objeto` P=0.993 R=0.997.)

### 4.3 Robustez sob deslocamento de distribuição (OOD) — **onde a CNN-B vence**
Avaliamos os modelos num conjunto OOD mais difícil (mais rastros, objeto mais fraco/menor, mais
ruído — célula 12b), 1000 frames:

| Modelo | OOD moderado |
|---|---|
| CNN-A | **0.688** |
| CNN-B | **0.902** |

**Interpretação:** in-distribution as duas redes saturam (0.995–0.997), pois a tarefa é bem-posta —
ambas cumprem o edital, mas não há diferença prática ali. A vantagem real da CNN-B aparece **sob
shift**: a regularização (BatchNorm + Dropout + L2 + augmentation) faz a CNN-B **generalizar muito
melhor** (0.902) que a CNN-A (0.688), que sem regularização decora a distribuição de treino e cai —
um gap de **+0.214** a favor da CNN-B. No detalhe do OOD, a CNN-A despenca no **recall de `objeto`**
(0.382: deixa de detectar 62% dos objetos mais fracos), enquanto a CNN-B mantém recall 0.828.

### 4.4 Análise de erro
A CNN-B erra **apenas 2 dos 600 frames de teste**, e ambos são **falsos positivos** (frames `limpo`
classificados como `objeto`); ela não perde nenhum objeto real (recall `objeto` = 1.000). Padrão
coerente com a natureza do problema: o erro residual é "ver objeto onde não há" — flutuações de
ruído ou picos de estrela que se parecem com uma fonte pontual compacta — e não o contrário.

---

## 5. Validação em dado real e o limite físico

### 5.1 Sonda de domain shift (modelo sintético → real)
Aplicar a CNN-B (treinada no sintético) aos frames reais do SpotGEO dá acurácia **baixa (~0.50)**.
**Isto não é bug** — é *domain shift*: o sintético tem objetos salientes, mas o objeto real tem
**SNR ~1** num frame único (medimos: pico ≈ 1–2 desvios acima do fundo), quase indistinguível de
uma flutuação de ruído.

### 5.2 Bônus — treinar NO dado real (sem domain shift)
A forma correta de "fazer funcionar no real" é **treinar no real**. Montamos um classificador de
frame a partir de `train/` + `train_anno.json` (`label = num_objects>0`), com **split por
sequência** (928 sequências treino / 233 teste — frames da mesma sequência são quase idênticos, split
por frame vazaria), balanceado em 50/50 (1625 `limpo` + 1625 `objeto`):

- **Acurácia = 0.698** no teste (656 frames), contra baseline aleatório balanceado = 0.50.

`classification_report` (treino no real):

| Classe | Precision | Recall | F1 | Suporte |
|---|---|---|---|---|
| `limpo` | 0.649 | 0.831 | 0.729 | 320 |
| `objeto` | 0.780 | 0.571 | 0.660 | 336 |
| **accuracy** | | | **0.698** | 656 |

Matriz de confusão `[[266, 54], [144, 192]]` (linhas=verdade, colunas=predito). O modelo **extrai
sinal real** (0.698 > 0.50), mas fica **longe dos 88%** — e isso é **esperado**: num frame único o
objeto tem SNR~1. Note o **recall baixo de `objeto` (0.571)**: a rede deixa passar ~43% dos objetos
fracos, exatamente o sintoma do limite single-frame discutido em §7.

---

## 6. Diagnóstico metodológico (a parte que vale crédito)

Durante o desenvolvimento, o modelo travava em **~0.49 mesmo no teste sintético** (acaso puro). A
investigação revelou que **não era domain shift**, e sim duas causas combinadas:

1. **Gerador com classes não-separáveis:** o frame era saturado por 40–90 rastros, deixando objeto
   e fundo estatisticamente idênticos (confirmado: até um RandomForest com features de forma ficava
   em ~0.52). Cada tentativa anterior de aproximar o sintético do real **apagava o sinal aprendível**.
2. **Colapso de treino pelo GlobalAveragePooling:** mesmo com classes separáveis, o GAP diluía o
   objeto pequeno e o treino colapsava para a classe majoritária em ~1/3 das inicializações
   (sintoma: recall ~3,7% para "objeto").

**Correções aplicadas e verificadas:**
- Recalibração do gerador (poucos rastros, objeto compacto e destacado) → classes separáveis.
- Troca **GlobalAveragePooling → GlobalMaxPooling** na CNN-B → treino estável (verificado em
  múltiplas sementes: GAP variava 0.66–1.00, GMP ficava 0.998–1.000).

Esse caminho — sintoma → causa raiz → correção verificada — é o núcleo experimental do trabalho.

---

## 7. Limitações

- **Classificação single-frame no real satura em ~0.70.** O objeto real tem SNR~1; num frame
  isolado é quase indistinguível do ruído. O mesmo limite aparece no teste OOD-extremo do sintético
  (objeto ≈ ruído ⇒ ambas as redes caem para ~0.50). É uma **fronteira física**, não de implementação.
- **O sinal discriminante do SpotGEO é temporal.** O objeto é um ponto que se **desloca em linha
  reta** ao longo dos 5 frames da sequência. Abordagens de alta acurácia no SpotGEO usam a sequência
  inteira (diferença entre frames, *stacking*, detecção de trilha) — informação que um classificador
  de frame único descarta.
- **O sintético é uma idealização.** Embora calibrado (fundo, ruído, morfologia), não reproduz todos
  os fenômenos do sensor real (vinhetagem, hot pixels, gradientes de céu, distribuição real de SNR).

**Trabalho futuro:** classificador temporal (entrada = 5 frames empilhados ou diferença entre
frames consecutivos) para capturar o movimento, que é onde está o sinal real.

---

## 8. Conclusão

Duas CNNs implementadas do zero classificam frames de telescópio entre `limpo` e `objeto presente`,
**superando o limiar de 88% do edital com folga** no conjunto de teste (CNN-A = 0.995, CNN-B = 0.997).
A CNN-B, com BatchNorm, Dropout, L2 e GlobalMaxPooling, **não supera a CNN-A in-distribution** (ambas
saturam numa tarefa bem-posta), mas **generaliza muito melhor sob deslocamento de distribuição** —
demonstrando o valor da regularização.

Além do exigido, validamos o pipeline em dado **real do SpotGEO/ESA**: o modelo sintético não
transfere (domain shift), e um classificador treinado no real atinge **0.698** single-frame. Mostramos,
com medição, que esse teto é uma **limitação física** (SNR~1) cujo sinal discriminante é **temporal**.
O diagnóstico que separou "tarefa mal-posta + colapso de treino" de "domain shift real" é, em si, o
principal aprendizado de engenharia experimental do trabalho.

---

## 9. Reprodutibilidade e instruções

**Notebook:** `acv_debris_detection_keras.ipynb`
1. (Colab) `Runtime → Change runtime type → T4 GPU`, depois `Runtime → Run all`.
2. Células 1–11: gera dado sintético, treina CNN-A e CNN-B, avalia (acurácia, matriz de confusão,
   análise de erro).
3. Célula 12: sonda de domain shift nos frames reais de `spotgeo_real/`.
4. Célula 12b: teste OOD (robustez A vs B).
5. Célula 13: salva `cnn_b_debris.keras` + `meta.txt`.
6. **Seção 17 (bônus):** treina no real — requer `train/` e `train_anno.json` no runtime.

**Demo:** `app.py` (Streamlit) carrega `cnn_b_debris.keras` e classifica um frame enviado.
```
pip install -r requirements.txt   # tensorflow, streamlit, pillow, numpy
streamlit run app.py
```

**Estrutura de entrega (checklist edital, pág. 11–12):**
- [x] `acv_debris_detection_keras.ipynb` (notebook executado)
- [x] `cnn_b_debris.keras` + `meta.txt` (pesos do melhor modelo)
- [x] `app.py` + `requirements.txt` (demo Streamlit — verificada)
- [x] `README.md` / este relatório (com nomes + RM dos integrantes)
- [x] GitHub público: https://github.com/phfarath/GS-Applied_Vision
- [ ] Vídeo ≤3 min (YouTube) — **pendente** (gravar e colar o link na linha 6)
