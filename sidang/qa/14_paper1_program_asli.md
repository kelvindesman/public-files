# Paper 1 (JITK 2026): where the original program and data live

Paper: Wardhani, L. K., Buono, A., Wahjuni, S., & Syukur, M. (2026). *Evaluation of
ANN–Levenberg Marquardt Models for Fault Detection in Smart Farming System.* JITK 11(4),
1053–1060. doi:10.33480/jitk.v11i4.7481.

Written 2026-12-10, after Bu Luh's examiners asked about the paper at her defence and she
could not find the program (chat 10/12/26). Keep this file up to date so the program is
never lost again.

## Copies of the program

| Copy | Location | Outputs saved |
|---|---|---|
| Repo archive (primary) | `archive/paper1_sept2025/final-2_3_sept_2025.ipynb` | Grid run identical to Colab revision 14 Sep 2025 07.22 |
| Colab original | Google Drive kelvin111196@gmail.com → *Colab Notebooks* → `final.ipynb` (shared). Revision history has 11 pinned versions, 17 Jul–14 Sep 2025 | Revisions 14 Sep 07.22 and 14 Sep 08.11–09.04 contain grid runs; older revisions have code only |
| Kaggle | https://www.kaggle.com/code/kelvindsmn/rekonstruksi-paper-jitk-ann-lm (private), built by `build_19_program_asli_paper_jitk_notebook.py` | Rerun on Kaggle CPU |
| Older local copy | `~/Downloads/final-2 3 sept 2025.ipynb` (same file as the repo archive) | same |

kelvindsmn@gmail.com Drive holds nothing related (checked 2026-12-10).

## Data

`gistfile1.txt` in gist `814fc8bcde1d9768ca0cffa0f248e567`, a single revision
`9c599b4` (2025-09-02). The gist owner was renamed from `vousmeevoyez` to `kelvindesman`,
so the URL in the original notebook now 404s. The working URL is:

    https://gist.githubusercontent.com/kelvindesman/814fc8bcde1d9768ca0cffa0f248e567/raw/9c599b4fe444dc5f4f428088cc4a31d46dc00673/gistfile1.txt

SHA-256 `23d39c08d38b4028b548dd13c3636f0432586637a2f77c75b9f5666d08452871`, 10,000 rows,
columns `id, timestamp, suhu_udara_c, kelembaban_udara_persen, kelembaban_tanah_persen,
status_waktu, status_kesehatan, label` (label is all 0). The program uses
`kelembaban_tanah_persen` as the single sensor signal.

This is **not** `tabel_sensor4_generated.csv`. The Dec 2025 code (`final_databaru_optimized.ipynb`)
and notebook 17 use that 4-sensor file, so their numbers are a different experiment.

## Saved results vs the paper (model A per scenario)

| Scenario | Paper: h1, acc, F1, time, CPU | Colab 14 Sep 07.22 (= repo archive) | Colab 14 Sep 08.11–09.04 |
|---|---|---|---|
| S1 | 12, 0.997, 0.994, 591.88 s, 78.4 % | 3, 0.9975, 0.9962, 34.35 s, 50.6 % | 3, 0.999, 0.9987, 40.65 s, 50.2 % |
| S2 | 3, 0.999, 0.999, 58.84 s, 86.0 % | 3, 0.985, 0.9949, 53.68 s, 88.0 % | 3, 0.999, 0.9987, 58.13 s, 88.4 % |
| S3 | 5, 0.997, 0.992, 185.21 s, 81.6 % | 8, 0.9965, 0.9923, 441.70 s, 77.4 % | 5, 0.999, 0.9987, 195.14 s, 79.9 % |
| S4 | 5, 0.997, 0.992, 157.28 s, 82.5 % | 5, 0.9995, 1.000, 139.35 s, 82.5 % | 3, 0.999, 0.9987, 76.44 s, 85.5 % |
| S5 | 3, 0.997, 1.000, 33.74 s, 50.5 % | 3, 0.998, 0.9961, 34.31 s, 50.4 % | 5, 0.997, 0.9935, 130.79 s, 83.4 % |

The run that produced the paper's exact Table 1 and Table 2 is not saved in any copy we found.
It was a third run of the same program, probably between these two Colab revisions or in
Bu Luh's own Colab copy. Ask Bu Luh for her copy if an exact match is ever needed.

## Why a rerun cannot reproduce the exact table

- Scenario 1 picks its fault with `np.random.randint` and no seed.
- The simulators call `np.random.default_rng(None)`, so every run injects different faults.
- The grid stops early relative to the global best F1 so far (`early_margin`), so results
  depend on run order.
- Time, CPU % and memory % depend on the machine (core count, RAM, other processes).

Do not make the notebook print the paper's numbers. Notebook 19 shows the paper, the saved
Sep 2025 run, and the spread of fresh reruns side by side instead.

## Facts for the revision

- Notation `[1 h1 h2]`: 1 = one sensor signal (soil moisture). The network's input vector
  has 28–39 features derived from it (other numeric columns, the faulty signal columns,
  `label_fault`, diff, lags 1–10, NaN flags). See notebook 19 §1 for the exact list.
- Target: `label_auto` (moisture in the top 20 %), not the fault label.
- Split: time order, 60 % train, 20 % validation, 20 % test, no shuffle.
- Output: 1 sigmoid neuron (fault vs normal). Fault types are not distinguished by the model.
- `use_two_layers=False` in the grid, so h2 is only recorded; models A, B and C in one
  scenario are the same network.
- Methodological caveats are in notebook 17 (`17_Rekonstruksi_Paper_JITK.ipynb`).

## Kaggle run result (version 7, 2026-12-10, 92.7 min, no errors)

Raw outputs and log are in `hasil19/`. Model A, best per scenario (paper h1 / accuracy / F1 vs reruns):

| Scenario | Paper | Sep 2025 archive | Closest rerun | Rerun accuracy range | Rerun F1 range | Paper inside rerun range (acc, F1) |
|---|---|---|---|---|---|---|
| 1 | 12 / 0.997 / 0.994 | 3 / 0.9975 / 0.9962 | 3 / 0.9975 / 0.9949 | 0.9975–0.9995 | 0.9949–1.0000 | no, no (paper slightly lower) |
| 2 | 3 / 0.999 / 0.999 | 3 / 0.9850 / 0.9949 | 5 / 0.9995 / 1.0000 | 0.9970–0.9995 | 0.9936–1.0000 | yes, yes |
| 3 | 5 / 0.997 / 0.992 | 8 / 0.9965 / 0.9923 | 3 / 0.9975 / 0.9948 | 0.9955–0.9990 | 0.9898–0.9987 | yes, yes |
| 4 | 5 / 0.997 / 0.992 | 5 / 0.9995 / 1.0000 | 3 / 0.9985 / 0.9974 | 0.9945–0.9995 | 0.9873–1.0000 | yes, yes |
| 5 | 3 / 0.997 / 1.000 | 3 / 0.9980 / 0.9961 | 3 / 0.9990 / 0.9987 | 0.9935–0.9990 | 0.9844–0.9987 | yes, no (paper F1 1.000 is above every rerun) |

Mean absolute gap to the paper over the four metrics: 0.001–0.005 for the closest rerun.
Scenario 1 with each fault type fixed: drift F1 0.9949, spike 1.0000, bias 0.9987, hardware 0.9974.
The chosen hidden size changes between reruns (3, 5, 8, 16), so the paper's h1 values are one draw, not a stable property.
CPU % on Kaggle reads 0.1–0.2 against about 80 in the paper: most likely because the program counts only the parent process CPU time divided by all cores, so the loky worker processes are not counted (not verified). Time and memory columns are machine-dependent and are not comparable.

## The paper 1 grid does not measure fault identification (2026-12-11)

Bu Luh pointed this out on 2026-12-11. Notebook 21 (Kaggle `kelvindsmn/bukti-label-paper-jitk`, output in `hasil21/`) proves it with the original program on the 5,760-row chili data (`dataset_sintetis_tanaman_cabai.csv`, gist `d0549829`, the program's earlier data URL):

- `_prepare_df_for_grid` finds `label` all 0 and trains on `label_auto` (moisture at or above the 80th percentile). `label_fault` goes in as an input column.
- In scenarios 2-5, 100 % of points carry `label_fault = 1` (bias and drift mark every point), so there is no normal class to identify.
- A control with no fault injected at all still scores accuracy 0.9974 and F1 0.9957, the same level as the paper's table.
- With the target switched to `label_fault`, only scenario 1 has two classes (in this run S1 drew hardware: F1 0.970).

The fault-label version is notebook 15c (gist, 10,000 rows) and 15d (chili data, 5,760 rows, Kaggle `kelvindsmn/data-hipotetik-berlabel-ann-lm-data-cabai-5760`, output in `hasil15d/`). 15d F1 for the 2-layer (6,3) model: S1 0.917, S2 0.772, S3 0.692, S4 0.721, S5 0.784. Spike (0.96) and hardware (0.85-0.87) are detected. Drift and bias are not: AUC about 0.55-0.6 with FPR 0.9-1.0, so their F1 of about 0.63-0.66 comes from predicting fault almost everywhere.
