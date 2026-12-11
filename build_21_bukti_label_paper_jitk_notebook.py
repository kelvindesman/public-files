#!/usr/bin/env python3
"""Build 21_Bukti_Label_Paper_JITK.ipynb.

Proof, using the original paper 1 program itself, that its grid search does not
measure fault identification. Bu Luh (chat 2026-12-11 09.00) asked: "label yang dipakai
bukan label fault, jadi bukan ngukur kinerja identifikasi fault?"

Program cells come verbatim from archive/paper1_sept2025/final-2_3_sept_2025.ipynb,
data = dataset_sintetis_tanaman_cabai.csv (the file Bu Luh found; the program's own
earlier data URL). Same minimal changes as notebook 19/20 (data URL, pandas 3 ffill).

Proofs:
  1. Which label the grid trains on, and which columns go in as input.
  2. Control: the same grid on data with NO fault injected still scores ~0.99.
  3. With the target switched to label_fault: what the paper's five scenarios give.

Run: ./venv/bin/python build_21_bukti_label_paper_jitk_notebook.py
Quick local test: CEPAT=1 jupyter nbconvert --execute 21_...ipynb
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "21_Bukti_Label_Paper_JITK.ipynb"
KAGGLE_DIR = HERE / ".kaggle_push/21"
KAGGLE_FILE = KAGGLE_DIR / "bukti-label-paper-jitk.ipynb"
ARSIP = HERE / "archive/paper1_sept2025/final-2_3_sept_2025.ipynb"

SEL = {i: "".join(c["source"]) for i, c in enumerate(json.loads(ARSIP.read_text())["cells"])}
URL_LAMA = ("https://gist.githubusercontent.com/vousmeevoyez/814fc8bcde1d9768ca0cffa0f248e567/raw/"
            "9c599b4fe444dc5f4f428088cc4a31d46dc00673/gistfile1.txt")
URL_CABAI = ("https://gist.githubusercontent.com/kelvindesman/d0549829ec8f18e415734c045134482e/raw/"
             "294bd334a02949e31c240b8b47f2854510f94fb9/dataset_sintetis_tanaman_cabai.csv")
assert URL_LAMA in SEL[1]
SEL[1] = SEL[1].replace(URL_LAMA, URL_CABAI)
FILLNA_LAMA = 'stage1_top["h1_size"].fillna(method="ffill").fillna(method="bfill")'
assert FILLNA_LAMA in SEL[20]
SEL[20] = SEL[20].replace(FILLNA_LAMA, 'stage1_top["h1_size"].ffill().bfill()')
BARIS_RUN = ('combined_sorted, all_lbs = run_all_scenarios(checkpoint_path="nn_grid_checkpoint.csv", '
             'n_jobs=None, backend="loky", two_stage=True)')
assert SEL[20].rstrip().endswith(BARIS_RUN)
SEL20_DEF = SEL[20].rstrip()[: -len(BARIS_RUN)].rstrip() + "\n"
LABEL_ASLI = 'label_col="label"\n    if (label_col not in df.columns) or (df[label_col].nunique()<2):'
assert LABEL_ASLI in SEL20_DEF
assert "def neural_network_detection" in SEL[17]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# 21 — Bukti: grid search paper 1 tidak mengukur identifikasi fault

Paper: Wardhani, Buono, Wahjuni, Syukur (2026), JITK 11(4):1053–1060.

Notebook ini memakai **program asli** paper 1 (`archive/paper1_sept2025/final-2_3_sept_2025.ipynb`,
sel disalin langsung dari file arsip) dan data `dataset_sintetis_tanaman_cabai.csv`
(5.760 titik, URL lamanya ada di sel 1 program asli). Perubahan hanya URL data dan
`.ffill()` untuk pandas 3.

| Bukti | Pertanyaan | Cara |
|---|---|---|
| 1 | Label apa yang dipakai grid search? Kolom apa yang masuk sebagai input? | Panggil `_prepare_df_for_grid` asli pada tiap skenario |
| 2 | Kalau tidak ada fault sama sekali, berapa skornya? | Grid asli pada data tanpa fault |
| 3 | Kalau target diganti `label_fault`, apa yang terjadi? | Grid asli, hanya label diganti |

Versi yang dirancang untuk mengukur identifikasi fault: notebook 15c (data 10.000)
dan 15d (data cabai 5.760).
""")

code(r"""
import os, io, contextlib, time
import numpy as np, pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
CEPAT = os.environ.get("CEPAT") == "1"
T_MULAI = time.time()
print("CEPAT:", CEPAT)
""")

md("## Program asli (sel 1, 2, 4, 5, skenario 1–5, sel 17, definisi sel 20)")
code(SEL[1])
code(SEL[2])
code(r"""
import hashlib, requests
_b = requests.get("%s", timeout=120).content
print("baris:", len(df), "| sha256:", hashlib.sha256(_b).hexdigest())
assert hashlib.sha256(_b).hexdigest() == "399066b33a3d554890cc78efa91a859b054a0005a6c281a1d6075c7de5bfa02b"
assert len(df) == 5_760
if CEPAT:
    df = df.iloc[:1500].copy()
""" % URL_CABAI)
code(SEL[4])
code(SEL[5])
for i in (7, 9, 11, 13, 15):
    code(SEL[i])
code(SEL[17])
code(SEL20_DEF)
code(r"""
if CEPAT:
    grid_h1, grid_h2, max_nfev = [3, 5], [0, 4], 8
SKENARIO_PAPER = {k: globals()[f"df_scenario_{k}"].copy() for k in range(1, 6)}

def jalankan_grid(skenario, tag):
    # run_all_scenarios asli membaca df_scenario_1..5 dari globals.
    for k in range(1, 6):
        globals().pop(f"df_scenario_{k}", None)
    for k, d in skenario.items():
        globals()[f"df_scenario_{k}"] = d
    for f in os.listdir("."):
        if f.startswith(f"ckpt_{tag}"):
            os.remove(f)
    _global_best_f1.value = 0.0
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        combined, _ = run_all_scenarios(checkpoint_path=f"ckpt_{tag}.csv", n_jobs=None, backend="loky", two_stage=True)
    info = sorted({l.strip() for l in log.getvalue().splitlines() if l.startswith("[info]")})
    best = (combined.sort_values(["f1_best", "accuracy"], ascending=False)
                    .groupby("scenario", sort=False).head(1)
                    [["scenario", "h1_size", "accuracy", "precision", "recall", "f1_best"]]
                    .sort_values("scenario").round(4))
    return best, info
""")

md(r"""
## Bukti 1 — label dan input yang dipakai grid search

`_prepare_df_for_grid` (sel 20 asli) mencari kolom `label`. Di data, kolom itu semuanya 0,
jadi program membuat `label_auto` = 1 bila kelembaban ≥ kuantil 80 %. Tabel di bawah
membandingkan `label_auto` dengan `label_fault` (titik yang benar-benar disuntik fault),
dan mencatat apakah `label_fault` ikut menjadi kolom input.
""")
code(r"""
print("kolom 'label' di data:", df["label"].value_counts().to_dict())
baris = []
for k, d in SKENARIO_PAPER.items():
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        dfe, label_col, cols = _prepare_df_for_grid(d)
    lf = d["label_fault"].astype(int)
    la = dfe[label_col].astype(int)
    baris.append({
        "skenario": k,
        "label dipakai grid": label_col,
        "porsi label_auto=1": round(la.mean(), 3),
        "porsi label_fault=1": round(lf.mean(), 3),
        "label_auto sama dengan label_fault": f"{100 * (la == lf).mean():.1f} %",
        "label_fault jadi input?": "ya" if "label_fault" in cols else "tidak",
        "jumlah input": len(cols),
    })
    if k == 1:
        print(log.getvalue().strip())
        print("input skenario 1:", cols)
BUKTI1 = pd.DataFrame(baris)
print(BUKTI1.to_string(index=False))
""")

md(r"""
## Bukti 2 — kontrol tanpa fault

Data yang sama, **tanpa fault apa pun**: kolom sensor "fault" disalin dari sinyal bersih
dan `label_fault` = 0 untuk semua titik. Kalau grid search mengukur identifikasi fault,
skornya mestinya tidak bermakna (tidak ada fault yang bisa dikenali).
""")
code(r"""
kontrol = df.copy()
kontrol[f"{base}_tanpa_fault"] = kontrol[base].to_numpy()
kontrol["label_fault"] = 0
t0 = time.time()
BUKTI2, info2 = jalankan_grid({1: kontrol}, "kontrol")
print("\n".join(info2))
print(BUKTI2.assign(scenario="kontrol tanpa fault").to_string(index=False))
print(f"({time.time() - t0:.0f} s)")
""")

md(r"""
## Bukti 3 — target diganti `label_fault`

Satu-satunya perubahan: `_prepare_df_for_grid` memakai `label_fault` sebagai target, dan
`label_fault` dikeluarkan dari input. Fungsi lain (fitur, ANN-LM, split 60/20/20, ambang)
tetap asli. Skenario yang `label_fault`-nya hanya satu kelas tidak bisa dievaluasi; program
asli sendiri menolak kasus itu (`has a single class`).
""")
code(r"""
_prepare_asli = _prepare_df_for_grid

def _prepare_label_fault(df, base_signal=BASE_SIGNAL, pos_frac=POS_FRAC, n_lags=SEARCH_LAGS):
    d = df.drop(columns=["label"]).rename(columns={"label_fault": "label"})
    dfe, label_col, cols = _prepare_asli(d, base_signal=base_signal, pos_frac=pos_frac, n_lags=n_lags)
    return dfe, label_col, cols

kelas = {k: int(d["label_fault"].nunique()) for k, d in SKENARIO_PAPER.items()}
print("jumlah kelas label_fault per skenario:", kelas)
bisa = {k: d for k, d in SKENARIO_PAPER.items() if kelas[k] == 2}
_prepare_df_for_grid = _prepare_label_fault
try:
    t0 = time.time()
    BUKTI3, info3 = jalankan_grid(bisa, "labelfault") if bisa else (pd.DataFrame(), [])
    print("\n".join(info3) or "(tidak ada label_auto: target = label asli dari kolom label_fault)")
    print(BUKTI3.to_string(index=False))
    print(f"({time.time() - t0:.0f} s)")
finally:
    _prepare_df_for_grid = _prepare_asli
for k in SKENARIO_PAPER:
    if kelas[k] < 2:
        print(f"Scenario {k}: label_fault hanya satu kelas (porsi fault = "
              f"{SKENARIO_PAPER[k]['label_fault'].mean():.3f}) -> tidak bisa diukur")
""")

md(r"""
## Bukti grid asli dengan label paper (pembanding)

Grid yang sama pada kelima skenario paper, label apa adanya (`label_auto`).
""")
code(r"""
t0 = time.time()
ASLI, info_asli = jalankan_grid(SKENARIO_PAPER, "asli")
print("\n".join(info_asli))
print(ASLI.to_string(index=False))
print(f"({time.time() - t0:.0f} s)")
""")

md("## Ringkasan")
code(r"""
print("Bukti 1: label grid =", sorted(set(BUKTI1["label dipakai grid"])),
      "| label_fault jadi input:", sorted(set(BUKTI1["label_fault jadi input?"])))
print(f"Bukti 2: tanpa fault sama sekali -> akurasi {BUKTI2['accuracy'].iloc[0]:.4f}, F1 {BUKTI2['f1_best'].iloc[0]:.4f}")
print("Bukti 3: dengan target label_fault ->")
print(BUKTI3.to_string(index=False) if len(BUKTI3) else "  tidak ada skenario dengan dua kelas")
print("Pembanding label paper (label_auto):"); print(ASLI.to_string(index=False))
print(f"waktu total: {(time.time() - T_MULAI) / 60:.1f} menit")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"sel-{i:02d}"
teks = json.dumps(nb, ensure_ascii=False, indent=1)
OUT.write_text(teks)
KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
KAGGLE_FILE.write_text(teks)
print(f"Tersimpan {OUT.name}: {len(cells)} sel")
