# Rezultate

Metrici pe setul de test (426 articole), seed 42, sarcina cu trei clase (REAL / PARTIAL / FALS). Fiecare scenariu cuprinde cele șase encodere ale unei scări (trei monolingve plus trei multilingve); mmBERT este un punct de comparație suplimentar, iar RoLlama un model generativ adaptat cu QLoRA. Valorile complete, per model, sunt în fișierele `metrics.json` din directoarele corespunzătoare.

## Base, configurația 1 (5 epoci, LR 2e-5)

| Model | Grup | Acuratețe | Macro F1 | F1 REAL | F1 PARTIAL | F1 FALS |
|---|---|---|---|---|---|---|
| xlm-roberta-base | multi | 0,6127 | 0,5605 | 0,4686 | 0,4472 | 0,7657 |
| jhu-clsp/mmBERT-base | multi | 0,6338 | 0,5520 | 0,4000 | 0,4810 | 0,7750 |
| microsoft/mdeberta-v3-base | multi | 0,6033 | 0,5515 | 0,4286 | 0,4677 | 0,7583 |
| readerbench/RoBERT-base | mono | 0,6174 | 0,5505 | 0,4321 | 0,4417 | 0,7778 |
| bert-base-multilingual-cased | multi | 0,6103 | 0,5472 | 0,4494 | 0,4138 | 0,7783 |
| Iulian277/ro-bert-tweet | mono | 0,5939 | 0,5180 | 0,4378 | 0,3383 | 0,7778 |
| dumitrescustefan/bert-base-romanian-cased-v1 | mono | 0,5775 | 0,5043 | 0,3810 | 0,3713 | 0,7606 |

Medii de grup (Macro F1): mono 0,5243; multi 0,5531.

## Base, configurația 2 (15 epoci, LR 1e-5)

| Model | Grup | Acuratețe | Macro F1 | F1 REAL | F1 PARTIAL | F1 FALS |
|---|---|---|---|---|---|---|
| xlm-roberta-base | multi | 0,6362 | 0,5749 | 0,4654 | 0,4754 | 0,7840 |
| microsoft/mdeberta-v3-base | multi | 0,6127 | 0,5583 | 0,4719 | 0,4245 | 0,7786 |
| jhu-clsp/mmBERT-base | multi | 0,6338 | 0,5508 | 0,4122 | 0,4583 | 0,7817 |
| bert-base-multilingual-cased | multi | 0,6127 | 0,5467 | 0,3919 | 0,4812 | 0,7671 |
| readerbench/RoBERT-base | mono | 0,5962 | 0,5133 | 0,3676 | 0,4198 | 0,7526 |
| Iulian277/ro-bert-tweet | mono | 0,5610 | 0,5057 | 0,3908 | 0,3846 | 0,7416 |
| dumitrescustefan/bert-base-romanian-cased-v1 | mono | 0,6009 | 0,5006 | 0,3699 | 0,3602 | 0,7717 |

Medii de grup (Macro F1): mono 0,5065; multi 0,5600.

## Large, configurația 1 (5 epoci, LR 2e-5)

| Model | Grup | Acuratețe | Macro F1 | F1 REAL | F1 PARTIAL | F1 FALS |
|---|---|---|---|---|---|---|
| microsoft/infoxlm-large | multi | 0,6291 | 0,5725 | 0,4578 | 0,4781 | 0,7816 |
| xlm-roberta-large | multi | 0,6338 | 0,5699 | 0,4493 | 0,4903 | 0,7702 |
| readerbench/jurBERT-large | mono | 0,6385 | 0,5496 | 0,3393 | 0,5338 | 0,7756 |
| readerbench/RoBERT-large | mono | 0,6197 | 0,5470 | 0,4000 | 0,4508 | 0,7902 |
| google/rembert | multi | 0,5704 | 0,2422 | 0,0000 | 0,0000 | 0,7265 |
| Iulian277/ro-bert-tweet-large | mono | 0,5681 | 0,2419 | 0,0000 | 0,0000 | 0,7256 |

Medii de grup (Macro F1): mono 0,4462; multi 0,4615. Două modele colapsează sub această configurație (vezi mai jos).

## Large, configurația 2 (15 epoci, LR 1e-5)

| Model | Grup | Acuratețe | Macro F1 | F1 REAL | F1 PARTIAL | F1 FALS |
|---|---|---|---|---|---|---|
| readerbench/RoBERT-large | mono | 0,6549 | 0,5868 | 0,4196 | 0,5434 | 0,7973 |
| microsoft/infoxlm-large | multi | 0,6127 | 0,5665 | 0,4458 | 0,5056 | 0,7482 |
| google/rembert | multi | 0,6479 | 0,5585 | 0,3564 | 0,5398 | 0,7792 |
| Iulian277/ro-bert-tweet-large | mono | 0,6103 | 0,5502 | 0,4234 | 0,4762 | 0,7511 |
| readerbench/jurBERT-large | mono | 0,6103 | 0,5218 | 0,3307 | 0,4656 | 0,7689 |
| xlm-roberta-large | multi | 0,6127 | 0,5112 | 0,3385 | 0,4267 | 0,7686 |

Medii de grup (Macro F1): mono 0,5529; multi 0,5454.

## Constatări principale (un singur seed)

- Cel mai bun scor al studiului este RoBERT-large (monolingv) la configurația 2, cu Macro F1 0,5868.
- Ierarhia monolingv vs multilingv nu este stabilă. La base, media multilingvă o depășește pe cea monolingvă în ambele configurații, cu XLM-RoBERTa-base în frunte. La large configurația 2, media monolingvă (0,5529) o depășește ușor pe cea multilingvă (0,5454).
- Sub configurația 1 la large, două modele colapsează, prezicând aproape exclusiv clasa FALS: ro-bert-tweet-large și RemBERT, ambele cu Macro F1 în jur de 0,24. Sub configurația 2, cu mai multe epoci și rată de învățare mai mică, niciun model nu mai colapsează. Colapsurile sunt instabilitate de antrenare și sunt raportate ca atare.
- Pe clase, F1 pentru FALS rămâne ridicat (0,75 - 0,80), iar F1 pentru REAL și PARTIAL sunt sensibil mai mici (0,34 - 0,54). Fără verdictul editorial în text, separarea REAL/PARTIAL este partea cu adevărat dificilă a sarcinii.
- Evaluarea folosește un singur seed (42); varianța între seed-uri nu este măsurată, iar testele de semnificație statistică nu sunt raportate.
