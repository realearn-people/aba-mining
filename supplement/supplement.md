# Supplementary material

*Reasoning over Many Voices: Mining Assumption-Based Argumentation from Reviews with Large Language Models* (Findings of AAMAS 2027)

## S1. Annotation rules for Task 1

| # | Annotation rule | Subtask |
|---|---|---|
| 1 | Copy spans verbatim from the review | T1.2 |
| 2 | Assign each span to the topic it is about | T1.1 |
| 3 | Decide sentiment by content, not by comment field | T1.3 |
| 4 | Split a topic's positive and negative mentions | T1.3 |
| 5 | List every topic in the output (null if absent) | T1.1 |
| 6 | Extract a span under every topic it concerns | T1.1/T1.2 |
| 7 | Group multiple spans of one topic in one list | T1.2 |

T1.1 is topic, T1.2 span and T1.3 sentiment.

## S2. Decomposing Task 1

One prompt with all seven rules (combined) against one prompt per subtask (separate). F1 on the 631 consistent reviews, mean of 3 runs. *Answered* is the number of reviews with usable output (separate: topic / span / sentiment prompt).

| Model | Prompting | Answered | Topic | Span | Sentiment |
|---|---|---|---|---|---|
| Llama 4 Scout | combined | 609 | .776 | **.704** | **.834** |
| Llama 4 Scout | separate | 611 / 491 / 506 | **.793** | .681 | .787 |
| Llama 3.2 3B | combined | 607 | .693 | .582 | .706 |
| Llama 3.2 3B | separate | 631 / 407 / 630 | .766 | .431 | .678 |

Separate prompting improves topic identification for Llama 3.2 and, within the 95% intervals, for Llama 4 Scout, but lowers span and sentiment F1 for both. Per-run values and intervals: `results/t1_decomposition.csv`.

## S3. Task 2 prompt families

Gold T1 spans as input; micro F1 (precision/recall), mean of 3 runs; best per model in bold; "–" means no usable output.

| Model | v1 | v2 | v3 | v4 | v5 | v6 |
|---|---|---|---|---|---|---|
| Gemma 4 31B | **.924** (.94/.91) | – | .871 (.96/.80) | – | .908 (.95/.87) | .897 (.95/.85) |
| Qwen 3.8 27B | **.920** (.95/.90) | .883 (.94/.83) | .861 (.95/.79) | .891 (.94/.85) | .910 (.94/.88) | .892 (.94/.84) |
| Llama 3.3 70B | **.894** (.88/.91) | .856 (.89/.83) | .846 (.92/.78) | .844 (.89/.80) | .889 (.89/.89) | .891 (.94/.85) |
| Llama 3.2 3B | **.845** (.86/.84) | .831 (.93/.75) | .763 (.88/.67) | .824 (.81/.84) | .693 (.65/.74) | .688 (.89/.56) |
| Llama 4 Scout | .803 (.92/.71) | **.822** (.94/.73) | .817 (.94/.72) | .526 (.93/.37) | .792 (.93/.69) | .815 (.95/.71) |

Per-run values and intervals: `results/t2_prompt_families.csv`, `results/t2_prompt_families_per_run.csv`.

## S4. ICCMA 2025 solvers

**Sceptical acceptance, preferred semantics (DS-PR).** Five topics, two claims each, with the gold labels and the labels of Gemma 4 (v6) and Qwen 3.8 (v3), unrepaired and after the polarity filter and union closure: 25 frameworks, 50 queries. All solvers agree on all 50 queries, and with the linear-time procedure of the paper (`solvers/linear.py`) on the 30 queries where it applies. Times are the median of 5 runs in seconds, including process start-up and reading the file (Intel Xeon w7-3565X).

| | Input | Median over queries | Slowest query |
|---|---|---|---|
| Linear-time procedure (Python) | set-valued | 0.018 | 0.022 |
| 100BA (UFS) | compiled | 0.004 | 0.023 |
| AcbAr | compiled | 0.060 | 0.171 |
| ASPforABA 1.2.0 | set-valued | 0.065 | 0.140 |
| ASPforABA 1.2.0 | compiled | 0.078 | 0.226 |

**Credulous acceptance with a dispute as explanation (MS-DIS).** MS-DIS expects one contrary per assumption, so it runs on the compiled frameworks. It agrees with ASPforABA on the 10 gold claims and takes 0.5 to 3.4 s. On the uncompiled, set-valued files it wrongly rejects 5 of the 10 claims.

Files: `solvers/results_ds_pr.csv`, `solvers/results_msdis_dc.csv`. Versions: ASPforABA `c698fe7`, 100BA `b686db9`, AcbAr `3b9de0a`, MS-DIS `7c7955f`.
