#!/usr/bin/env python3
"""Build 15d_Data_Cabai_5760_ANN_LM.ipynb.

Notebook 15c (fault-label ANN-LM on one moisture signal: Q3-family fault injection,
target = injected fault label, time order, LM with analytic Jacobian) run on the
5,760-row file dataset_sintetis_tanaman_cabai.csv instead of the 10,000-row gist.

Why: Bu Luh (chat 2026-12-11 08.17-09.00) found this file, asked to rerun on it, and
pointed out that the paper 1 grid trains on label_auto instead of a fault label, so it
does not measure fault identification. 15c already measures fault identification; this
is the same program on her file.

Built from build_15c by text substitution; every substitution is asserted.
Run: ./venv/bin/python build_15d_data_cabai_ann_lm_notebook.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "build_15c_data_gist_10000_ann_lm_notebook.py").read_text()

URL_GIST = ("https://gist.githubusercontent.com/kelvindesman/814fc8bcde1d9768ca0cffa0f248e567/raw/"
            "\"\n            \"e4cf96a4f31440968706048c98d2df456816e63c/gistfile1.txt")
URL_CABAI = ("https://gist.githubusercontent.com/kelvindesman/d0549829ec8f18e415734c045134482e/raw/"
             "294bd334a02949e31c240b8b47f2854510f94fb9/dataset_sintetis_tanaman_cabai.csv")


def ganti(lama, baru, n=None):
    global src
    k = src.count(lama)
    assert k >= 1 and (n is None or k == n), (lama, k)
    src = src.replace(lama, baru)


ganti('"https://gist.githubusercontent.com/kelvindesman/814fc8bcde1d9768ca0cffa0f248e567/raw/"\n'
      '            "e4cf96a4f31440968706048c98d2df456816e63c/gistfile1.txt"', repr(URL_CABAI), 1)
ganti('"23d39c08d38b4028b548dd13c3636f0432586637a2f77c75b9f5666d08452871"',
      '"399066b33a3d554890cc78efa91a859b054a0005a6c281a1d6075c7de5bfa02b"', 1)
ganti('DATA_NAME = "gistfile1.txt"', 'DATA_NAME = "dataset_sintetis_tanaman_cabai.csv"', 1)
ganti("assert len(raw) == 10_000", "assert len(raw) == 5_760", 1)
ganti('isi gistfile1.txt berbeda dari yang dipakai final-2', 'isi file data cabai berubah', 1)
ganti("# 15c — Program data hipotetik berlabel + ANN-LM, pada data gist 10.000 titik",
      "# 15d — Program data hipotetik berlabel + ANN-LM, pada data cabai 5.760 titik\n\n"
      "Sama dengan notebook 15c, hanya datanya diganti ke `dataset_sintetis_tanaman_cabai.csv`\n"
      "(gist `d0549829…`, 5.760 titik, 17 Mei–16 Jul 2025, tiap 15 menit, sudah urut waktu).\n"
      "File ini adalah data awal program `final-2` (URL-nya ada di sel 1, dikomentari).\n"
      "Teks di bawah yang menyebut gist / 10.000 titik berasal dari notebook 15c; angka dan\n"
      "pemeriksaan di sel kode memakai data cabai.", 1)
ganti("# §1 — Data sumber: `gistfile1.txt` (10.000 titik)",
      "# §1 — Data sumber: `dataset_sintetis_tanaman_cabai.csv` (5.760 titik)", 1)
ganti("15c", "15d")
ganti('OUT = HERE / "15d_Data_Hipotetik_Gist_10000_ANN_LM.ipynb"',
      'OUT = HERE / "15d_Data_Cabai_5760_ANN_LM.ipynb"', 1)
ganti("Data gist 10.000 titik setelah fault injection", "Data cabai 5.760 titik setelah fault injection")
ganti('"nama": "ANN-LM deteksi gangguan, data gist 10.000 titik',
      '"nama": "ANN-LM deteksi gangguan, data cabai 5.760 titik', 1)

ganti('SAMPLING_SECONDS = 30                 # hanya untuk mengubah "hari" -> jumlah sampel di simulator\nDRIFT_EPISODE_DAYS = 0.5              # 0,5 x 86400 / 30 = 1.440 sampel per episode',
      'SAMPLING_SECONDS = 30 * 10_000 / 5_760   # data cabai: porsi episode terhadap panjang data sama dengan 15c\nDRIFT_EPISODE_DAYS = 0.5              # 0,5 x 86400 / 52,08 = 829 sampel per episode (15c: 1.440 dari 10.000)', 1)
ganti("assert len(CONDITIONS) == 16 and EPISODE_LEN == 1440", "assert len(CONDITIONS) == 16 and EPISODE_LEN == 829", 1)

exec(compile(src, "build_15c (data cabai)", "exec"), {"__file__": __file__, "__name__": "__main__"})
