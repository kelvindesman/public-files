#!/usr/bin/env python3
"""Build 20_Program_Asli_Paper_JITK_Data_Cabai.ipynb.

Same as notebook 19 (the original paper 1 program, run verbatim), but on the
5,760-row file `dataset_sintetis_tanaman_cabai.csv` instead of the 10,000-row gist.

Why: Bu Luh found this file on 2026-12-11 and asked to rerun the program on it.
The original program already names this file: cell 1 of
archive/paper1_sept2025/final-2_3_sept_2025.ipynb has it as a commented-out URL
(gist d0549829..., created 2025-07-16, SHA-256 399066b3...). It is the earlier data
source; the 10,000-row gist (814fc8bc..., 2025-09-02) replaced it later.

This builder reuses build_19 by text substitution, each one checked with an assert,
so the program cells stay byte-identical apart from the data URL.

Run: ./venv/bin/python build_20_program_asli_data_cabai_notebook.py
Quick local test: CEPAT=1 jupyter nbconvert --execute 20_...ipynb
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "build_19_program_asli_paper_jitk_notebook.py").read_text()

URL_GIST = ("https://gist.githubusercontent.com/kelvindesman/814fc8bcde1d9768ca0cffa0f248e567/raw/"
            "9c599b4fe444dc5f4f428088cc4a31d46dc00673/gistfile1.txt")
URL_CABAI = ("https://gist.githubusercontent.com/kelvindesman/d0549829ec8f18e415734c045134482e/raw/"
             "294bd334a02949e31c240b8b47f2854510f94fb9/dataset_sintetis_tanaman_cabai.csv")


def ganti(lama, baru, n=1):
    global src
    assert src.count(lama) == n, (lama, src.count(lama))
    src = src.replace(lama, baru)


# Outputs: new notebook and new Kaggle kernel folder.
ganti('OUT = HERE / "19_Program_Asli_Paper_JITK_Sept2025.ipynb"',
      'OUT = HERE / "20_Program_Asli_Paper_JITK_Data_Cabai.ipynb"')
ganti('KAGGLE_DIR = HERE / ".kaggle_push/17"', 'KAGGLE_DIR = HERE / ".kaggle_push/20"')
ganti('KAGGLE_FILE = KAGGLE_DIR / "rekonstruksi-paper-jitk-ann-lm.ipynb"',
      'KAGGLE_FILE = KAGGLE_DIR / "program-asli-paper-jitk-data-cabai.ipynb"')

# Program cell 1: point the active URL at the chili file (the program's own earlier source).
ganti('SEL[1] = SEL[1].replace(URL_LAMA, URL_BARU)',
      'SEL[1] = SEL[1].replace(URL_LAMA, %r)' % URL_CABAI)

# Data check cell.
ganti('GIST_SHA256 = "23d39c08d38b4028b548dd13c3636f0432586637a2f77c75b9f5666d08452871"',
      'GIST_SHA256 = "399066b33a3d554890cc78efa91a859b054a0005a6c281a1d6075c7de5bfa02b"')
ganti("assert len(df) == 10_000", "assert len(df) == 5_760")
ganti('    "%s",\n    timeout=120)' % URL_GIST, '    "%s",\n    timeout=120)' % URL_CABAI)

# Texts.
ganti("# 19 — Program asli paper JITK (Sept 2025) dijalankan ulang",
      "# 20 — Program asli paper JITK dijalankan pada data cabai (5.760 titik)\n\n"
      "Sama dengan notebook 19, hanya datanya diganti: `dataset_sintetis_tanaman_cabai.csv`\n"
      "(5.760 titik, 17 Mei–16 Jul 2025, tiap 15 menit). File ini sudah disebut di sel 1 program\n"
      "asli sebagai URL lama (gist `d0549829…`, 16 Jul 2025). Gist 10.000 titik yang dipakai\n"
      "notebook 19 menggantikannya pada 2 Sep 2025.")
ganti("| Data | gist `814fc8bc…` → `gistfile1.txt`: 10.000 titik, satu sensor `kelembaban_tanah_persen`, SHA-256 `23d39c08…` |",
      "| Data | gist `d0549829…` → `dataset_sintetis_tanaman_cabai.csv`: 5.760 titik, satu sensor `kelembaban_tanah_persen`, SHA-256 `399066b3…` |")
ganti("Data hipotetik gist: 10.000 titik", "Data cabai: 5.760 titik")
ganti("(data gist hanya punya satu sensor kelembaban tanah)",
      "(data cabai hanya punya satu sensor kelembaban tanah)")

exec(compile(src, "build_19 (data cabai)", "exec"), {"__file__": __file__, "__name__": "__main__"})
