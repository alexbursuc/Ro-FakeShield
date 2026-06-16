# Ro-FakeShield

Evaluare comparativă a encoderelor neuronale de tip Transformer pentru detectarea automată a știrilor false în limba română. Studiul confruntă encodere monolingve, antrenate exclusiv pe limba română, cu encodere multilingve, pe sarcina de clasificare a verdictului editorial în trei clase (REAL, PARȚIAL, FALS). Comparația acoperă douăsprezece encodere, la două scări (base și large) și sub două configurații de antrenare, plus două extensii: un encoder cu arhitectură ModernBERT și un model lingvistic generativ de mari dimensiuni, adaptat prin QLoRA.

Lucrare de disertație, 2026. Autor: Alex-George Bursuc.

## Context

Corpusul este construit din verificările jurnalistice publicate de platforma Factual.ro. Din textul fiecărui articol au fost filtrate propozițiile care enunță explicit verdictul (de pildă formulări de tipul „afirmația este falsă"), astfel încât modelele să fie evaluate pe capacitatea de a discrimina pe baza conținutului factual, nu pe baza unui tipar de redactare care divulgă eticheta.

Setul conține 2834 de articole cu text de minimum 500 de caractere, repartizate stratificat în proporție de 70/15/15: 1983 de exemple de antrenare, 425 de validare și 426 de test. Verdictele editoriale originale sunt normalizate în trei clase:

| Clasă | Verdicte originale (exemple) | Articole |
|---|---|---|
| FALS | FALS, CONȚINUT FALS, FOTOGRAFIE TRUCATĂ | 1614 |
| PARȚIAL | PARȚIAL ADEVĂRAT, TRUNCHIAT, LIPSĂ CONTEXT | 787 |
| REAL | ADEVĂRAT | 433 |

Instantaneul corpusului pe care s-au antrenat toate modelele este inclus în depozit, în `src/data/factual/scraped/factual_articles.json`. O re-colectare ulterioară ar produce un corpus diferit, fiindcă platforma-sursă publică în continuare articole. Textele aparțin Factual.ro și sunt incluse strict pentru reproducerea experimentelor, în scop de cercetare; ele nu intră sub licența MIT a codului.

## Reproducerea mediului

Mediile sunt gestionate cu [uv](https://docs.astral.sh/uv/). Sunt necesare două, întrucât PyTorch 2.2.2 nu este compatibil cu Python 3.13:

```bash
uv sync                                               # preprocesare (.venv, Python 3.13)
UV_PROJECT_ENVIRONMENT=.venv_ml uv sync --project ml  # antrenare (.venv_ml, Python 3.11)
```

Versiunile sunt fixate în `uv.lock` și `ml/uv.lock`; determinante sunt `torch==2.2.2`, `transformers==4.47.0` și `numpy<2`. Extensia mmBERT necesită `transformers>=4.48` (notebook-ul corespunzător fixează versiunea 4.51.3). Lista completă a modelelor comparate, cu aliasul și identificatorul HuggingFace, este definită în `src/training/config.py`.

Antrenarea folosește un seed unic (42), care fixează atât partiționarea datelor, cât și inițializarea ponderilor. Fiecare scenariu antrenează cele șase encodere ale unei scări, trei monolingve și trei multilingve, sub următoarele configurații:

| Scenariu | Rata de învățare | Epoci |
|---|---|---|
| base, configurația 1 | 2e-5 | 5 |
| base, configurația 2 | 1e-5 | 15 |
| large, configurația 1 | 2e-5 | 5 |
| large, configurația 2 | 1e-5 | 15 |

Procedura completă, inclusiv ajustările per model și gestiunea memoriei pe GPU, se află în notebook-urile din `notebooks/` (rulate pe Kaggle, pe două plăci T4). Echivalentul local, ilustrat pe câte un scenariu de fiecare scară:

```bash
source .venv_ml/bin/activate

python src/training/run_comparison.py --scenario base --lr 2e-5 --epochs 5 \
    --batch-size 16 --seed 42 --output-dir src/training/results/base_config1

python src/training/run_comparison.py --scenario large --lr 1e-5 --epochs 15 \
    --batch-size 16 --grad-accum 2 --gradient-checkpointing --seed 42 \
    --output-dir src/training/results/large_config2
```

Antrenarea unui singur model se face cu `python src/training/run_training.py --model ro-bert-large`.

## Rezultate

Toate metricile, per model și scenariu, se află în `src/training/results/` (fișiere `metrics.json`), iar sinteza detaliată în `src/training/results/REZULTATE.md`. Tabelul de mai jos prezintă scenariul large, configurația 2, care conține cel mai bun rezultat al studiului; metricile sunt calculate pe setul de test (426 de articole), pentru sarcina cu trei clase.

| Model | Grup | Acuratețe | Macro F1 | F1 REAL | F1 PARȚIAL | F1 FALS |
|---|---|---|---|---|---|---|
| readerbench/RoBERT-large | monolingv | 0,6549 | 0,5868 | 0,4196 | 0,5434 | 0,7973 |
| microsoft/infoxlm-large | multilingv | 0,6127 | 0,5665 | 0,4458 | 0,5056 | 0,7482 |
| google/rembert | multilingv | 0,6479 | 0,5585 | 0,3564 | 0,5398 | 0,7792 |
| Iulian277/ro-bert-tweet-large | monolingv | 0,6103 | 0,5502 | 0,4234 | 0,4762 | 0,7511 |
| readerbench/jurBERT-large | monolingv | 0,6103 | 0,5218 | 0,3307 | 0,4656 | 0,7689 |
| xlm-roberta-large | multilingv | 0,6127 | 0,5112 | 0,3385 | 0,4267 | 0,7686 |

Cel mai bun model al fiecărui scenariu, după Macro F1:

| Scenariu | Cel mai bun model | Macro F1 |
|---|---|---|
| base, configurația 1 | xlm-roberta-base (multilingv) | 0,5605 |
| base, configurația 2 | xlm-roberta-base (multilingv) | 0,5749 |
| large, configurația 1 | microsoft/infoxlm-large (multilingv) | 0,5725 |
| large, configurația 2 | readerbench/RoBERT-large (monolingv) | 0,5868 |

Observații principale (rezultate obținute pe un singur seed):

- Cel mai bun scor al studiului aparține modelului monolingv RoBERT-large, sub configurația 2, cu Macro F1 de 0,5868.
- Ierarhia monolingv vs multilingv nu este stabilă. La scara base, media grupului multilingv o depășește pe cea monolingvă în ambele configurații, în vreme ce la scara large, configurația 2, raportul se inversează.
- Sub configurația 1 la scara large, două modele (ro-bert-tweet-large și RemBERT) colapsează, prezicând aproape exclusiv clasa majoritară FALS; sub configurația 2, cu mai multe epoci și o rată de învățare mai mică, fenomenul dispare.
- Clasa FALS este recunoscută constant bine (F1 în jur de 0,77 - 0,80), pe când clasele REAL și PARȚIAL rămân dificile (F1 sub 0,55). În absența verdictului editorial din text, distincția dintre adevărul parțial și cel total devine partea cea mai dificilă a sarcinii.
- Evaluarea folosește un singur seed; varianța dintre seed-uri și testele de semnificație statistică nu sunt raportate.

## Licență

Codul este distribuit sub licența MIT (`LICENSE`). Textele articolelor aparțin Factual.ro și sunt incluse exclusiv pentru reproducerea experimentelor.
