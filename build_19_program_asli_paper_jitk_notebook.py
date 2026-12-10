#!/usr/bin/env python3
"""Build 19_Program_Asli_Paper_JITK_Sept2025.ipynb.

Paper 1: Wardhani, Buono, Wahjuni, Syukur (2026), "Evaluation of ANN-Levenberg
Marquardt Models for Fault Detection in Smart Farming System", JITK 11(4):1053-1060.

Notebook ini menjalankan ulang PROGRAM ASLI paper 1, bukan rekonstruksi:
  * kode  : archive/paper1_sept2025/final-2_3_sept_2025.ipynb
            (salinan Colab "final.ipynb" milik kelvin111196, revisi 14 Sep 2025 07.22,
            isi output grid identik dengan revisi itu);
  * data  : gist 814fc8bc... (gistfile1.txt, 10.000 titik, SHA-256 23d39c08...).

Sel program diambil langsung dari file arsip (bukan diketik ulang). Perubahan hanya:
  1. URL gist: pemilik gist berganti nama (vousmeevoyez -> kelvindesman), revisi sama.
  2. `.fillna(method="ffill")` -> `.ffill()` (pandas 3 menghapus argumen `method`;
     hasilnya sama).
  3. Sel grid dipecah: definisi dulu, lalu baris pemanggil `run_all_scenarios` yang sama.

Isi: arsitektur + alur, tabel paper, hasil tersimpan Sep 2025, run ulang program asli,
empat pilihan fault S1, ulangan untuk melihat sebaran acak, dan perbandingan.

Jalankan: ./venv/bin/python build_19_program_asli_paper_jitk_notebook.py
Uji cepat lokal: CEPAT=1 jupyter nbconvert --execute 19_...ipynb
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "19_Program_Asli_Paper_JITK_Sept2025.ipynb"
ARSIP = HERE / "archive/paper1_sept2025/final-2_3_sept_2025.ipynb"
KAGGLE_DIR = HERE / ".kaggle_push/17"
KAGGLE_FILE = KAGGLE_DIR / "rekonstruksi-paper-jitk-ann-lm.ipynb"

asli = json.loads(ARSIP.read_text())
SEL = {i: "".join(c["source"]) for i, c in enumerate(asli["cells"])}

# --- sel asli yang dipakai, dengan perubahan minimum yang diperiksa ---
URL_LAMA = ("https://gist.githubusercontent.com/vousmeevoyez/814fc8bcde1d9768ca0cffa0f248e567/raw/"
            "9c599b4fe444dc5f4f428088cc4a31d46dc00673/gistfile1.txt")
URL_BARU = URL_LAMA.replace("/vousmeevoyez/", "/kelvindesman/")
assert URL_LAMA in SEL[1]
SEL[1] = SEL[1].replace(URL_LAMA, URL_BARU)
assert "def describe" in SEL[5] and "def plot_with_mask" in SEL[5]
assert "fault_choices[np.random.randint(len(fault_choices))]" in SEL[7]
assert "def neural_network_detection" in SEL[17]
FILLNA_LAMA = 'stage1_top["h1_size"].fillna(method="ffill").fillna(method="bfill")'
assert FILLNA_LAMA in SEL[20]
SEL[20] = SEL[20].replace(FILLNA_LAMA, 'stage1_top["h1_size"].ffill().bfill()')
BARIS_RUN = 'combined_sorted, all_lbs = run_all_scenarios(checkpoint_path="nn_grid_checkpoint.csv", n_jobs=None, backend="loky", two_stage=True)'
assert SEL[20].rstrip().endswith(BARIS_RUN)
SEL20_DEF = SEL[20].rstrip()[: -len(BARIS_RUN)].rstrip() + "\n"
SKENARIO_SEL = [7, 9, 11, 13, 15]

# Tabel paper: diambil dari builder notebook 17 (disalin dari PDF hlm. 1056-1057).
SRC17 = (HERE / "build_17_rekonstruksi_paper_jitk_notebook.py").read_text()
m = re.search(r"(paper_t1 = pd\.DataFrame\(\[.*?\]\)\n\npaper_t2 = pd\.DataFrame\(\[.*?\]\))", SRC17, re.S)
assert m, "tabel paper tidak ditemukan di build_17"
TABEL_PAPER = m.group(1)

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md(r"""
# 19 — Program asli paper JITK (Sept 2025) dijalankan ulang

**Paper:** Wardhani, L. K., Buono, A., Wahjuni, S., & Syukur, M. (2026). *Evaluation of
ANN–Levenberg Marquardt Models for Fault Detection in Smart Farming System.* JITK 11(4),
1053–1060. doi:10.33480/jitk.v11i4.7481.

**Sumber (dicatat supaya tidak hilang lagi):**

| Apa | Di mana |
|---|---|
| Program asli | `archive/paper1_sept2025/final-2_3_sept_2025.ipynb` di repo `kelvindesman/public-files`. Isinya sama dengan revisi 14 Sep 2025 07.22 dari Colab `final.ipynb` (Drive kelvin111196, folder *Colab Notebooks*). |
| Data | gist `814fc8bc…` → `gistfile1.txt`: 10.000 titik, satu sensor `kelembaban_tanah_persen`, SHA-256 `23d39c08…` |
| Tabel paper | Tabel 1 dan 2, hlm. 1056–1057 |

**Yang bisa dan tidak bisa sama.** Run yang menghasilkan angka persis di paper tidak
tersimpan. Arsip hanya menyimpan dua run lain: Sep 2025 07.22 dan 14 Sep 2025 08.11–09.04.
Program ini juga tidak deterministik:
- fault skenario 1 dipilih acak tanpa seed;
- simulator memakai `default_rng(None)`;
- waktu, CPU %, dan memori % bergantung pada mesin.

Karena itu notebook ini tidak mencoba mencetak angka paper. Isinya:

| Bagian | Isi |
|---|---|
| §1 | Arsitektur dan alur program, termasuk daftar input sebenarnya |
| §2 | Tabel paper |
| §3 | Hasil tersimpan Sep 2025 (dibaca dari file arsip, bukan diketik) |
| §4 | Program asli dijalankan ulang apa adanya |
| §5 | Skenario 1 dengan keempat pilihan fault |
| §6 | Ulangan untuk melihat sebaran acak |
| §7 | Perbandingan paper vs Sep 2025 vs run ulang |
| §8 | Ringkasan untuk revisi |
""")

code(r"""
import os, io, re, json, time, hashlib, contextlib
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

CEPAT = os.environ.get("CEPAT") == "1"          # uji cepat lokal: data dan grid dikecilkan
ULANGAN = int(os.environ.get("ULANGAN", "1" if CEPAT else "3"))
GIST_SHA256 = "23d39c08d38b4028b548dd13c3636f0432586637a2f77c75b9f5666d08452871"
ARSIP = "archive/paper1_sept2025/final-2_3_sept_2025.ipynb"
T_MULAI = time.time()
print("CEPAT:", CEPAT, "| ULANGAN:", ULANGAN)
""")

# ------------------------------------------------------------------ §4 program asli (dijalankan dulu)
md(r"""
## Program asli (sel 1–20 dari `final-2_3_sept_2025.ipynb`)

Sel di bawah adalah sel program asli. Grid search di sel terakhir dijalankan di §4,
setelah arsitektur, alur, dan tabel paper ditampilkan.

### Dataset
""")
code(SEL[1])
code(SEL[2])
code(r"""
# Pemeriksaan: data sama dengan yang dipakai program Sept 2025.
print("baris:", len(df), "| kolom:", list(df.columns))
assert len(df) == 10_000
_b = __import__("requests").get(
    "https://gist.githubusercontent.com/kelvindesman/814fc8bcde1d9768ca0cffa0f248e567/raw/9c599b4fe444dc5f4f428088cc4a31d46dc00673/gistfile1.txt",
    timeout=120).content
print("sha256 file gist:", hashlib.sha256(_b).hexdigest())
assert hashlib.sha256(_b).hexdigest() == GIST_SHA256, "isi gist berubah"
x = df["kelembaban_tanah_persen"]
print(f"kelembaban_tanah_persen: min {x.min():.2f}, maks {x.max():.2f}, rata-rata {x.mean():.2f}, "
      f"{100 * x.between(60, 80).mean():.1f} % titik di 60–80 %")
if CEPAT:
    df = df.iloc[:1500].copy()
    print("[CEPAT] data dipotong ke", len(df), "baris")
""")
md("### Inject fault (simulator asli)")
code(SEL[4])
code(SEL[5])
for i, judul in zip(SKENARIO_SEL, ["Skenario 1", "Skenario 2", "Skenario 3", "Skenario 4", "Skenario 5"]):
    md(f"### {judul}")
    code(SEL[i])
md("### Deteksi fault: `neural_network_detection` (asli)")
code(SEL[17])
md("### NN grid search: definisi (asli; baris pemanggil dijalankan di §4)")
code(SEL20_DEF)
code(r"""
if CEPAT:
    grid_h1 = [3, 5]; grid_h2 = [0, 4]; max_nfev = 8
    print("[CEPAT] grid dikecilkan:", grid_h1, grid_h2, "max_nfev", max_nfev)
print("grid_h1:", grid_h1, "| grid_h2:", grid_h2, "| max_nfev:", max_nfev, "| n_repeats:", n_repeats,
      "| SEARCH_LAGS:", SEARCH_LAGS, "| FINAL_LAGS:", FINAL_LAGS)
print("mesin:", N_CPUS, "CPU logis, RAM", round(TOTAL_RAM_MB / 1024, 1), "GB")
""")

# ------------------------------------------------------------------ §1 arsitektur + alur
md(r"""
## §1 Arsitektur dan alur

### Input sebenarnya

Paper menulis arsitektur seperti `[1 12 4]`. Angka **1** adalah satu sinyal sensor:
`kelembaban_tanah_persen` (data gist hanya punya satu sensor kelembaban tanah). Vektor
input jaringan **bukan** satu angka. Sel di bawah menghitungnya dengan fungsi asli
`_prepare_df_for_grid` dan `make_features`, persis seperti yang dipakai grid search.
""")
code(r"""
daftar_input = []
for k in range(1, 6):
    _dfe, _lab, _ = _prepare_df_for_grid(globals()[f"df_scenario_{k}"], n_lags=FINAL_LAGS)
    _X, _y, _feats, _ = make_features(_dfe, BASE_SIGNAL, label_col=_lab)
    daftar_input.append(dict(skenario=k, jumlah_input=_X.shape[1], label_target=_lab,
                             input=", ".join(_feats)))
INPUT = pd.DataFrame(daftar_input)
print(INPUT[["skenario", "jumlah_input", "label_target"]].to_string(index=False))
print("\nDaftar input skenario 1:")
for f in daftar_input[0]["input"].split(", "):
    print("  -", f)
""")
md(r"""
Kelompok input:
- kolom numerik data: `id`, `suhu_udara_c`, `kelembaban_udara_persen`, `label` (semuanya 0);
- sinyal kelembaban tanah yang sudah diberi fault (satu kolom per jenis atau kombinasi fault);
- `label_fault` dan label per kombinasi fault;
- `diff` serta lag 1–10 dari kelembaban tanah, plus penanda nilai kosong (`_isna`).

Target yang dilatih adalah `label_auto`, bukan `label_fault`.

### Gambar arsitektur dan alur
""")
code(r"""
def gambar_arsitektur(ax, d, h1, h2, judul):
    lapisan = [("Input", d, f"{d} fitur"), ("Hidden 1", h1, f"{h1} neuron, tanh"),
               ("Hidden 2", h2, f"{h2} neuron\n(dicatat, tidak dilatih)"), ("Output", 1, "1 neuron, sigmoid\n(fault / normal)")]
    if h2 == 0:
        lapisan.pop(2)
    xs = np.linspace(0.1, 0.9, len(lapisan))
    pos = []
    for (nama, n, ket), x in zip(lapisan, xs):
        tampil = min(n, 8)
        ys = np.linspace(0.15, 0.85, tampil) if tampil > 1 else [0.5]
        warna = "#bbbbbb" if nama == "Hidden 2" else "#4c72b0"
        for y in ys:
            ax.add_patch(plt.Circle((x, y), 0.022, color=warna, zorder=3))
        if n > tampil:
            ax.text(x, 0.08, "⋮", ha="center", fontsize=14)
        ax.text(x, 0.96, nama, ha="center", fontweight="bold")
        ax.text(x, -0.02, ket, ha="center", va="top", fontsize=9)
        pos.append((x, ys, nama))
    for (x0, y0s, n0), (x1, y1s, n1) in zip(pos, pos[1:]):
        gaya = dict(color="#bbbbbb", lw=0.4, ls="--") if "Hidden 2" in (n0, n1) else dict(color="#4c72b0", lw=0.3)
        for a in y0s:
            for b in y1s:
                ax.plot([x0, x1], [a, b], zorder=1, **gaya)
    if h2:
        ax.annotate("kode memakai use_two_layers=False:\nHidden 1 langsung ke Output",
                    xy=(0.5, 0.5), xytext=(0.5, 1.08), ha="center", fontsize=8, color="#c44e52",
                    textcoords="data")
    ax.set_xlim(0, 1); ax.set_ylim(-0.15, 1.15); ax.axis("off"); ax.set_title(judul, pad=22)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
d1 = int(INPUT.loc[0, "jumlah_input"])
gambar_arsitektur(axes[0], d1, 12, 4, f"Paper skenario 1, model B: [1 12 4]\n(input nyata = {d1} fitur)")
gambar_arsitektur(axes[1], d1, 12, 0, "Yang benar-benar dilatih: input → 12 tanh → 1 sigmoid")
plt.tight_layout(); plt.show()
""")
code(r"""
langkah = [
    "Data hipotetik gist: 10.000 titik\nkelembaban tanah (1 sensor)",
    "Injeksi fault 5 skenario\nS1 1 fault acak | S2 4 tunggal | S3 6 pasangan\nS4 4 tripel | S5 keempat fault",
    "Label target label_auto:\n1 jika kelembaban di 20 % tertinggi",
    "Fitur: kolom numerik + kolom fault\n+ diff + lag (2 di tahap 1, 5 di tahap 2)\n+ lag 1–10 + penanda NaN",
    "Bagi urut waktu 60 / 20 / 20\n(latih / validasi / uji), StandardScaler dari data latih",
    "ANN dilatih Levenberg–Marquardt\n(scipy least_squares, method='lm', max_nfev 40)",
    "Grid 2 tahap: h1 ∈ {3,5,8,12,16}, h2 ∈ {0,4,8,12}\ntahap 1 = 25 % data, 3 teratas → tahap 2 = data penuh",
    "Metrik di data uji: ambang terbaik F1,\nakurasi, presisi, recall; waktu, CPU %, memori %",
    "Tabel 1 dan 2 paper:\n3 konfigurasi teratas per skenario (model A, B, C)",
]
fig, ax = plt.subplots(figsize=(9, 13))
for i, t in enumerate(langkah):
    y = 1 - i / len(langkah)
    ax.text(0.5, y, t, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.6", fc="#eaf0f8", ec="#4c72b0"))
    if i < len(langkah) - 1:
        ax.annotate("", xy=(0.5, y - 1 / len(langkah) + 0.045), xytext=(0.5, y - 0.045),
                    arrowprops=dict(arrowstyle="->", color="#4c72b0"))
ax.set_ylim(1 / len(langkah) - 0.08, 1.06); ax.axis("off"); ax.set_title("Alur program paper 1", fontweight="bold")
plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------------ §2 tabel paper
md(r"""
## §2 Tabel paper (disalin dari PDF, hlm. 1056–1057)

`h1` = neuron hidden layer 1, `h2` = neuron hidden layer 2 (0 = tidak ada).
""")
code(TABEL_PAPER + r"""
print("Tabel 1 paper"); print(paper_t1.to_string(index=False))
print("\nTabel 2 paper"); print(paper_t2.to_string(index=False))
""")

# ------------------------------------------------------------------ §3 hasil tersimpan
md(r"""
## §3 Hasil tersimpan Sept 2025

Dibaca langsung dari output sel grid di file arsip. Run ini sama dengan revisi Colab
14 Sep 2025 07.22. Revisi Colab 14 Sep 2025 08.11–09.04 menyimpan run lain; angkanya
dicatat di `sidang/qa/14_paper1_program_asli.md`.
""")
code(r"""
def baca_arsip():
    lokal = [Path(ARSIP), Path("..") / ARSIP, *Path("/kaggle/input").glob("**/final-2_3_sept_2025.ipynb")]
    for p in lokal:
        if p.exists():
            return json.loads(p.read_text()), str(p)
    import requests
    for u in ["https://raw.githubusercontent.com/kelvindesman/public-files/main/" + ARSIP,
              "https://cdn.jsdelivr.net/gh/kelvindesman/public-files@main/" + ARSIP]:
        try:
            r = requests.get(u, timeout=120); r.raise_for_status(); return r.json(), u
        except Exception as e:
            print("gagal:", u, e)
    raise RuntimeError("file arsip tidak bisa dibaca")

arsip_nb, sumber_arsip = baca_arsip()
print("arsip:", sumber_arsip)
teks = ""
for o in arsip_nb["cells"][20].get("outputs", []):
    teks += "".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", ""))

def parse_top(teks):
    baris, dalam, n = [], False, 0
    for l in teks.splitlines():
        if l.startswith("Top 5:"):
            dalam, n = True, 0; continue
        if dalam and re.match(r"\s*Scenario \d\s", l):
            a = l.split()
            if n < 3:
                baris.append(dict(skenario=int(a[1]), model="ABC"[n], h1=int(a[2]), h2=int(a[3]),
                                  akurasi=float(a[9]), presisi=float(a[10]), recall=float(a[11]), F1=float(a[12]),
                                  waktu_s=float(a[15]), cpu_persen=float(a[17]), memori_persen=float(a[19])))
            n += 1
        elif dalam and l.strip() == "" and n:
            dalam = False
    return pd.DataFrame(baris)

sep2025 = parse_top(teks)
assert len(sep2025) == 15, len(sep2025)
print(sep2025.to_string(index=False))
""")

# ------------------------------------------------------------------ §4 run ulang
md(r"""
## §4 Program asli dijalankan ulang

Baris pemanggil sama persis dengan sel asli:
`run_all_scenarios(checkpoint_path="nn_grid_checkpoint.csv", n_jobs=None, backend="loky", two_stage=True)`.
""")
code(r"""
for p in Path(".").glob("nn_grid_checkpoint*.csv"):
    p.unlink()
_global_best_f1.value = 0.0
t0 = time.time()
combined_sorted, all_lbs = run_all_scenarios(checkpoint_path="nn_grid_checkpoint.csv", n_jobs=None, backend="loky", two_stage=True)
print(f"\nwaktu total run: {time.time() - t0:.0f} s")
""")
code(r"""
def ringkas(combined):
    baris = []
    for k in range(1, 6):
        lb = (combined[combined["scenario"] == f"Scenario {k}"]
              .sort_values(by=["f1_best", "accuracy", "recall", "precision"], ascending=False).head(3))
        for n, (_, r) in enumerate(lb.iterrows()):
            baris.append(dict(skenario=k, model="ABC"[n], h1=int(r.h1_size), h2=int(r.h2_size),
                              akurasi=r.accuracy, presisi=r.precision, recall=r.recall, F1=r.f1_best,
                              waktu_s=r.wall_time_s, cpu_persen=r.cpu_percent, memori_persen=r.mem_percent))
    return pd.DataFrame(baris)

ulang = ringkas(combined_sorted)
print(ulang.to_string(index=False))
""")

# ------------------------------------------------------------------ §5 S1 empat pilihan
md(r"""
## §5 Skenario 1 dengan keempat pilihan fault

Sel skenario 1 asli memilih satu fault secara acak (`np.random.randint`, tanpa seed). Paper
tidak menyebut fault mana yang terpilih. Di sini sel asli dijalankan empat kali; satu-satunya
perubahan adalah indeks pilihan dibuat tetap (0 = drift, 1 = spike, 2 = bias, 3 = hardware).
Plot dimatikan supaya ringkas.
""")
code(r"""
SEL_SKENARIO = %s
PILIH_ACAK = "fault_choices[np.random.randint(len(fault_choices))]"

def bangun_skenario_asli(pilihan_s1=None):
    g = globals()
    simpan = g["plot_with_mask"], g["describe"]
    g["plot_with_mask"] = lambda *a, **k: None
    g["describe"] = lambda *a, **k: None
    try:
        for i, src in SEL_SKENARIO.items():
            if i == 7 and pilihan_s1 is not None:
                assert PILIH_ACAK in src
                src = src.replace(PILIH_ACAK, f"fault_choices[{int(pilihan_s1)}]")
            with contextlib.redirect_stdout(io.StringIO()):
                exec(src, g)
    finally:
        g["plot_with_mask"], g["describe"] = simpan
        plt.close("all")

def jalankan(tag, skenario=(1, 2, 3, 4, 5)):
    g = globals()
    simpan = {k: g[f"df_scenario_{k}"] for k in range(1, 6)}
    for k in range(1, 6):
        if k not in skenario:
            del g[f"df_scenario_{k}"]
    try:
        for p in Path(".").glob(f"ckpt_{tag}*.csv"):
            p.unlink()
        _global_best_f1.value = 0.0
        with contextlib.redirect_stdout(io.StringIO()):
            comb, _ = run_all_scenarios(checkpoint_path=f"ckpt_{tag}.csv", n_jobs=None, backend="loky", two_stage=True)
        return ringkas(comb)
    finally:
        for k, v in simpan.items():
            g.setdefault(f"df_scenario_{k}", v)

NAMA_FAULT = ["drift", "spike", "bias", "hardware"]
s1_pilihan = []
for j, nama in enumerate(NAMA_FAULT):
    t0 = time.time()
    bangun_skenario_asli(pilihan_s1=j)
    r = jalankan(f"s1_{nama}", skenario=(1,))
    r.insert(0, "fault_S1", nama)
    s1_pilihan.append(r)
    print(f"{nama}: {time.time() - t0:.0f} s")
s1_pilihan = pd.concat(s1_pilihan, ignore_index=True)
print(s1_pilihan.to_string(index=False))
""" % repr({i: SEL[i] for i in SKENARIO_SEL}))

# ------------------------------------------------------------------ §6 ulangan
md(r"""
## §6 Ulangan: seberapa besar sebaran acak?

Skenario dibangun ulang dengan sel asli (fault S1 kembali acak, simulator `default_rng(None)`),
lalu grid dijalankan lagi. Hasil §4 ikut dihitung sebagai satu ulangan.
""")
code(r"""
ulangan = [ulang.assign(ulangan=0)]
for u in range(1, ULANGAN + 1):
    t0 = time.time()
    bangun_skenario_asli()
    ulangan.append(jalankan(f"u{u}").assign(ulangan=u))
    print(f"ulangan {u}: {time.time() - t0:.0f} s")
ulangan = pd.concat(ulangan, ignore_index=True)
print(ulangan[ulangan["model"] == "A"].to_string(index=False))
""")

# ------------------------------------------------------------------ §7 perbandingan
md(r"""
## §7 Perbandingan: paper vs Sept 2025 vs run ulang

Untuk model A tiap skenario:
- **jarak** = rata-rata selisih mutlak akurasi, presisi, recall, dan F1 terhadap paper;
- **paper dalam rentang** = apakah nilai paper berada di antara minimum dan maksimum
  semua ulangan (§4 + §6).
""")
code(r"""
METRIK = ["akurasi", "presisi", "recall", "F1"]
p1 = paper_t1.merge(paper_t2, on="skenario")

def jarak(a, b):
    return float(np.mean([abs(a[m] - b[m]) for m in METRIK]))

baris = []
for k in range(1, 6):
    pa = p1[(p1.skenario == k) & (p1.model == "A")].iloc[0]
    sp = sep2025[(sep2025.skenario == k) & (sep2025.model == "A")].iloc[0]
    ua = ulangan[(ulangan.skenario == k) & (ulangan.model == "A")]
    terdekat = ua.iloc[int(np.argmin([jarak(r, pa) for _, r in ua.iterrows()]))]
    rentang = {m: (ua[m].min(), ua[m].max()) for m in METRIK}
    baris.append({
        "skenario": k,
        "paper h1/acc/F1": f"{pa.h1} / {pa.akurasi:.3f} / {pa.F1:.3f}",
        "Sep2025 h1/acc/F1": f"{sp.h1} / {sp.akurasi:.4f} / {sp.F1:.4f}",
        "ulang terdekat h1/acc/F1": f"{terdekat.h1} / {terdekat.akurasi:.4f} / {terdekat.F1:.4f}",
        "rentang acc ulangan": f"{rentang['akurasi'][0]:.4f}–{rentang['akurasi'][1]:.4f}",
        "rentang F1 ulangan": f"{rentang['F1'][0]:.4f}–{rentang['F1'][1]:.4f}",
        "jarak Sep2025": round(jarak(sp, pa), 4),
        "jarak ulang terdekat": round(jarak(terdekat, pa), 4),
        "paper dalam rentang (acc, F1)": " ".join("ya" if lo - 5e-4 <= pa[m] <= hi + 5e-4 else "tidak"
                                                   for m, (lo, hi) in rentang.items() if m in ("akurasi", "F1")),
    })
BANDING = pd.DataFrame(baris)
print(BANDING.to_string(index=False))
""")
code(r"""
pa = p1[p1.model == "A"].set_index("skenario")
sp = sep2025[sep2025.model == "A"].set_index("skenario")
fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
for ax, m in zip(axes, METRIK):
    for k in range(1, 6):
        v = ulangan[(ulangan.skenario == k) & (ulangan.model == "A")][m]
        ax.scatter([k] * len(v), v, color="#999999", s=18, label="run ulang" if k == 1 else None)
    ax.scatter(sp.index, sp[m], marker="s", color="#55a868", s=40, label="Sep 2025 (arsip)")
    ax.scatter(pa.index, pa[m], marker="*", color="#c44e52", s=120, label="paper")
    ax.set_title(m); ax.set_xticks(range(1, 6)); ax.set_xlabel("skenario")
axes[0].legend(fontsize=8)
plt.suptitle("Model A per skenario: paper vs arsip Sep 2025 vs run ulang"); plt.tight_layout(); plt.show()
""")
code(r"""
t2 = (ulangan[ulangan.model == "A"].groupby("skenario")[["waktu_s", "cpu_persen", "memori_persen"]]
      .agg(["min", "max"]).round(2))
t2.columns = [f"{a}_{b}" for a, b in t2.columns]
t2 = paper_t2.set_index("skenario").add_prefix("paper_").join(
     sep2025[sep2025.model == "A"].set_index("skenario")[["waktu_s", "cpu_persen", "memori_persen"]].add_prefix("sep2025_")).join(t2)
print("Tabel 2: paper vs arsip Sep 2025 vs rentang run ulang (mesin ini)")
print(t2.to_string())
""")

# ------------------------------------------------------------------ §8 ringkasan
md(r"""
## §8 Ringkasan untuk revisi

**Arsitektur.**
- Notasi `[1 h1 h2]` di paper berarti: 1 sinyal sensor (kelembaban tanah), `h1` neuron
  hidden layer 1, `h2` neuron hidden layer 2.
- Vektor input jaringan berisi puluhan fitur turunan dari sinyal itu (jumlahnya di §1).
- Output: 1 neuron sigmoid, fault atau normal.
- Kode memanggil `use_two_layers=False`, jadi `h2` hanya dicatat. Model A, B, dan C dalam satu
  skenario adalah jaringan yang sama. Inilah sebabnya metriknya identik.

**Pembagian data.** Urut waktu, tidak diacak: 60 % latih, 20 % validasi, 20 % uji.
StandardScaler di-fit hanya pada data latih.

**Jenis fault.** Model biner: normal vs fault. Jenis fault hanya dibedakan lewat skenario,
yaitu kolom fault mana yang diberikan ke model.

**Kenapa angka tidak bisa persis sama dengan paper.**
- Fault S1 dipilih acak tanpa seed.
- Simulator memakai `default_rng(None)`.
- Grid memakai `early_margin` terhadap F1 terbaik global, sehingga urutan konfigurasi dan
  hasil run sebelumnya ikut berpengaruh.
- Waktu, CPU %, dan memori % bergantung pada mesin: jumlah core, RAM, dan proses lain.
- Run yang menghasilkan angka persis paper tidak tersimpan. Arsip hanya punya dua run lain.

§7 menunjukkan seberapa jauh angka paper dari arsip Sep 2025 dan dari sebaran run ulang.

**Catatan metodologi.** Notebook 17 (`17_Rekonstruksi_Paper_JITK.ipynb`) membahas hal yang
membuat angka ±0,99 optimistis:
- target `label_auto`;
- ambang dipilih di data uji;
- akurasi dihitung dengan `p > t`, sedangkan presisi dan recall dengan `p >= t`.
""")
code(r"""
print(f"waktu total notebook: {(time.time() - T_MULAI) / 60:.1f} menit")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"sel-{i:02d}"
teks = json.dumps(nb, ensure_ascii=False, indent=1)
OUT.write_text(teks)
KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
KAGGLE_FILE.write_text(teks)
print(f"Tersimpan {OUT.name} dan {KAGGLE_FILE.relative_to(HERE)}: {len(cells)} sel")
