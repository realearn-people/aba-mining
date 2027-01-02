# ABA Mining

Full version, code, annotations and model answers for

> Teeradaj Racharak, Watanee Jearanaiwongkul, Patcharakorn Ngoendee, Ratchanon Thonkam, Nonraphan Tatipanithep, Petch Sajjacholapunt.
> *Reasoning over Many Voices: Mining Assumption-Based Argumentation from Reviews with Large Language Models.* Findings of AAMAS 2027.

The full version cited in the paper, with all proofs, detailed scores, the solver comparison and the prompts, is [paper/full_version.pdf](paper/full_version.pdf).

## Contents

| Folder | Contents |
|---|---|
| `paper/` | Full version of the paper |
| `data/` | Gold annotations and model answers for Task 3 (T3) |
| `prompts/` | All prompts of the main study, the T1 decomposition, and the T2 and T3 prompt families |
| `scoring/` | Scoring and bootstrap code for the tables on T1, T2 and T3 |
| `e2e/` | `evaluate.py`: T3 F1, label repairs and end-to-end verdicts |
| `solvers/` | Frameworks in ICCMA format, linear-time procedure, ICCMA 2025 solver benchmark |
| `results/` | The numbers behind each table |

## Data

| File | Contents |
|---|---|
| `zones.csv` | T1 gold: review, topic, sentiment |
| `rules.csv` | T2 gold for the five T3 topics (835 rules): review, topic, claim, supports. The assumption of support `p` is `no_evident_not_p` for positive claims and `have_evident_p` for negative ones |
| `t3_gold_<topic>.csv` | T3 gold on G1 (positive assumption, negative proposition), with the individual votes. Annotators are coded per file; `llm_*` columns (Facility only) were used to select pairs for adjudication. The 374 `Undetermined` pairs are not used |
| `t3_answers_open_models.tsv.gz` | Answers of the prompt-family study, and G2–G4 for Gemma 4 (v6) and Qwen 3.8 (v3) |
| `t3_answers_main_study.tsv.gz` | Answers of the main study (four topics) |

**Not included yet.** The T2 gold for the other topics and the answers of the recent API models (Table 6 and the Gemini 4 columns of Table 7 in the paper) are part of ongoing work and will be released later; their scores are in `results/`.

**The review text is not included.** The reviews come from the Kaggle dataset [Hotel Reviews Booking.com](https://www.kaggle.com/datasets/michelhatab/hotel-reviews-bookingcom), whose page states that the data is owned by Booking.com. T1 spans are verbatim excerpts of the reviews and are left out for the same reason. As a result, the T1 and T2 scoring scripts are provided for reference and do not run on this repository alone.

## Reproduce the results

```
pip install numpy pandas
python3 e2e/evaluate.py families     # T3 prompt families
python3 e2e/evaluate.py repairs      # end-to-end verdicts, Gemma 4 and Qwen 3.8
python3 e2e/evaluate.py main-study   # main-study models, end to end
```

| Result | Paper | Full version | File in `results/` |
|---|---|---|---|
| T1, main study | Table 2 | Tables 4, 12 | `t1_main_study.csv` |
| T1, decomposition | Section 7.1 | Table 5 | `t1_decomposition.csv` |
| T2, main study | Table 3 | Table 6 | `t2_main_study.csv` |
| T2, prompt families | Section 7.2 | Table 7 | `t2_prompt_families.csv` |
| T3, plain prompt | Table 4 | Tables 8, 13 | `t3_main_study.csv` |
| T3, prompt families | Table 5 | Table 9 | `t3_prompt_families.txt` |
| T3, recent API models | Table 6 | Table 10 | `t3_api_models.csv` |
| End-to-end verdicts | Table 7 | Table 11 | `e2e_repairs.txt` (Gemma 4, Qwen 3.8), `e2e_repairs_gemini.csv`, `e2e_main_study.txt` |

## Solver benchmark (Linux)

Clone [ASPforABA](https://bitbucket.org/coreo-group/aspforaba), [100BA](https://bitbucket.org/coreo-group/100ba), [AcbAr](https://bitbucket.org/lehtonen/acbar) and [MS-DIS](https://github.com/gorczyca/MS-DIS) into one folder, then:

```
SOLVERS=/path/to/folder bash solvers/run.sh
```

`solvers/aba/<topic>__<labels>.set.aba` keeps several contraries per assumption; `.single.aba` is the compiled framework with one contrary per assumption. `meta.json` maps claims to query numbers.
