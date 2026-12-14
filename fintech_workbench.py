# ============================================================
# Credit Risk Workbench - platform analisis pengajuan kredit untuk bank
# Scoring engine: Logistic Regression + KNN + Random Forest
# ============================================================
import warnings
warnings.filterwarnings("ignore")

import tempfile
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import gradio as gr

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.inspection import permutation_importance

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})

NAMA_BANK = "Bank Nusantara (demo)"
NAMA_PRODUK = "Credit Risk Workbench"
PERAN_USER = "Credit Analyst"
MATA_UANG_ASLI = "$"          # ubah ke "Rp" kalau dataset asli kamu dalam rupiah
LGD_DEFAULT = 0.60            # Loss Given Default: % pokok kredit yang hilang saat macet
BIAYA_DANA_DEFAULT = 3.0      # biaya dana bank (% per tahun), asumsi; sensitivitas 0-6% ada di laporan

FITUR_AWAL = ["loan_amount", "int_rate", "annual_income", "dti", "total_acc"]
LABEL_FITUR = {
    "loan_amount": "Plafon kredit",
    "int_rate": "Suku bunga (%)",
    "annual_income": "Pendapatan tahunan",
    "dti": "Rasio utang / pendapatan (%)",
    "total_acc": "Jumlah akun kredit",
}
TXT_NAIK = {
    "loan_amount": "Plafon yang diajukan besar dibanding profil debitur tipikal",
    "int_rate": "Suku bunga tinggi, umumnya terkait profil risiko lebih tinggi",
    "annual_income": "Pendapatan tahunan di bawah rata-rata portofolio",
    "dti": "Rasio utang terhadap pendapatan tinggi",
    "total_acc": "Riwayat akun kredit terbatas",
}
TXT_TURUN = {
    "loan_amount": "Plafon yang diajukan relatif kecil",
    "int_rate": "Suku bunga rendah, profil risiko baik",
    "annual_income": "Pendapatan tahunan di atas rata-rata portofolio",
    "dti": "Rasio utang terhadap pendapatan rendah",
    "total_acc": "Riwayat akun kredit memadai",
}


# ------------------------------------------------------------
# 1. DATA
# ------------------------------------------------------------
def buat_data_sintetis(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "loan_amount": rng.choice([5_000_000, 10_000_000, 25_000_000, 50_000_000], n),
        "int_rate": rng.uniform(8, 24, n).round(2),
        "annual_income": rng.integers(36_000_000, 250_000_000, n),
        "dti": rng.uniform(5, 40, n).round(2),
        "total_acc": rng.integers(1, 15, n),
    })
    z = (-6.2 + 0.17 * d["int_rate"] + 0.06 * d["dti"]
         + 0.9 * (d["loan_amount"] / d["annual_income"])
         - 0.05 * d["total_acc"] + rng.normal(0, 0.8, n))
    d["loan_status"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return d


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[%,$\sRp]", "", regex=True), errors="coerce")


def _baca(path):
    return pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)


def load_data(paths=("financial_loan.xlsx", "fintech_loan.csv")):
    """Coba tiap file berurutan. Bunga/DTI desimal (0.12) otomatis diubah ke persen,
    status 'Current' dibuang karena hasil akhirnya belum diketahui."""
    for path in paths:
        try:
            raw = _baca(path)
            raw = raw.rename(columns={"loan_amnt": "loan_amount", "annual_inc": "annual_income"})
            tcol = "loan_status" if "loan_status" in raw.columns else raw.columns[-1]
            fitur = [f for f in FITUR_AWAL if f in raw.columns]
            if "loan_amount" not in fitur or "int_rate" not in fitur:
                continue
            d = raw[fitur].apply(_num)
            if "total_payment" in raw.columns:
                d["total_payment"] = _num(raw["total_payment"])
                d["term_bulan"] = _num(raw["term"].astype(str).str.extract(r"(\d+)")[0]) if "term" in raw.columns else 36.0
            st = raw[tcol].astype(str).str.lower()
            d["loan_status"] = (st.str.contains("charged off|default|late") | st.isin(["1", "1.0"])).astype(int)
            n_awal = len(d)
            d = d[~st.str.contains("current|issued").values].dropna()
            if d["int_rate"].max() <= 1.0:
                d["int_rate"] = d["int_rate"] * 100
            if "dti" in d and d["dti"].max() <= 1.0:
                d["dti"] = d["dti"] * 100
            if d["loan_status"].nunique() < 2 or len(d) < 200:
                continue
            sumber = f"Dataset asli: {path} ({len(d):,} dari {n_awal:,} baris dipakai)"
            if len(d) > 40000:
                d = d.sample(40000, random_state=42)
            return d.reset_index(drop=True), sumber, MATA_UANG_ASLI
        except Exception:
            continue
    return buat_data_sintetis(), "Dataset sintetis (upload financial_loan.xlsx ke Colab untuk data asli)", "Rp"


data, SUMBER_DATA, CUR = load_data()
FITUR = [f for f in FITUR_AWAL if f in data.columns]
REAL = "total_payment" in data.columns          # True: laba dihitung dari arus kas realisasi
if REAL:
    _bad = data["loan_status"] == 1
    LGD_DEFAULT = round(float(((data.loc[_bad, "loan_amount"] - data.loc[_bad, "total_payment"])
                               / data.loc[_bad, "loan_amount"]).clip(lower=0).mean()), 2)
X, y = data[FITUR], data["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


def fmt(v):
    s, a = ("-" if v < 0 else ""), abs(v)
    if CUR == "Rp":
        for batas, suf in [(1e12, "T"), (1e9, "M"), (1e6, "jt")]:
            if a >= batas:
                return f"{s}Rp {a / batas:,.2f} {suf}"
        return f"{s}Rp {a:,.0f}"
    for batas, suf in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if a >= batas:
            return f"{s}{CUR}{a / batas:,.2f}{suf}"
    return f"{s}{CUR}{a:,.0f}"


def fmt_penuh(v):
    return f"Rp {v:,.0f}" if CUR == "Rp" else f"{CUR}{v:,.0f}"


# ------------------------------------------------------------
# 2. SCORING ENGINE: 3 MODEL
# ------------------------------------------------------------
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {}

models["Logistic Regression"] = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
]).fit(X_train, y_train)

_sub = X_train.sample(min(len(X_train), 8000), random_state=42)
_grid = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
    {"clf__n_neighbors": [11, 21, 31, 51], "clf__weights": ["uniform", "distance"]},
    cv=cv, scoring="roc_auc", n_jobs=-1).fit(_sub, y_train.loc[_sub.index])
BEST_K = _grid.best_params_
models["KNN"] = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", KNeighborsClassifier(n_neighbors=BEST_K["clf__n_neighbors"],
                                 weights=BEST_K["clf__weights"])),
]).fit(X_train, y_train)

models["Random Forest"] = RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_leaf=10,
    random_state=42, n_jobs=-1).fit(X_train, y_train)

NAMA_MODEL = list(models)
WARNA_MODEL = {"Logistic Regression": "#4C78A8", "KNN": "#F58518",
               "Random Forest": "#54A24B", "Ensemble (rata-rata)": "#111827"}


def pm_vec(df):
    return np.column_stack([m.predict_proba(df[FITUR])[:, 1] for m in models.values()])


def proba_ensemble(df):
    return pm_vec(df).mean(axis=1)


PMAT_TEST = pm_vec(X_test)
PROBA_TEST = {n: PMAT_TEST[:, i] for i, n in enumerate(NAMA_MODEL)}
P = PMAT_TEST.mean(axis=1)
PROBA_TEST["Ensemble (rata-rata)"] = P
Y = y_test.values
L = X_test["loan_amount"].values.astype(float)
R = X_test["int_rate"].values.astype(float)
TP = data.loc[X_test.index, "total_payment"].values.astype(float) if REAL else None
TERM = data.loc[X_test.index, "term_bulan"].values.astype(float) if REAL else None
SALDO_RATA2 = 0.55   # rata-rata saldo pokok kredit cicilan ~55% dari plafon selama tenor
AUC_ENS = roc_auc_score(Y, P)

# ------------------------------------------------------------
# 3. ATURAN KEPUTUSAN
# ------------------------------------------------------------
RULE_ENS = "Ensemble (rata-rata skor 3 model)"
RULE_VOTE = "Voting mayoritas (tolak jika ≥2 model menolak)"
RULE_KONS = "Konservatif (tolak jika ≥1 model menolak)"
RULE_SINGLE = {n: f"{n} saja" for n in NAMA_MODEL}
RULES = [RULE_ENS, RULE_VOTE, RULE_KONS] + list(RULE_SINGLE.values())
LO_RATIO = 0.6


def ringkas(rule):
    return rule.split(" (")[0]


def putusan_vec(pmat, thr, rule):
    pe = pmat.mean(axis=1)
    rv = (pmat >= thr).sum(axis=1)
    if rule == RULE_ENS:
        rej = pe >= thr
    elif rule == RULE_VOTE:
        rej = rv >= 2
    elif rule == RULE_KONS:
        rej = rv >= 1
    else:
        idx = [i for i, n in enumerate(NAMA_MODEL) if RULE_SINGLE[n] == rule][0]
        rej = pmat[:, idx] >= thr
    cond = (~rej) & ((rv >= 1) | (pe >= LO_RATIO * thr))
    tier = np.where(rej, "REJECT", np.where(cond, "CONDITIONAL", "APPROVE"))
    return tier, pe, rv


LABEL_REKOM = {"APPROVE": "Setujui", "CONDITIONAL": "Setujui bersyarat", "REJECT": "Tolak"}


def skor_kredit(pd_):
    return int(round(850 - 550 * min(float(pd_) / 0.6, 1.0)))


def grade(pd_):
    for batas, g in [(0.05, "A"), (0.10, "B"), (0.20, "C"), (0.35, "D")]:
        if pd_ < batas:
            return g
    return "E"


# ------------------------------------------------------------
# 4. LOGIKA BISNIS (back-test pada data uji)
# ------------------------------------------------------------
def hitung_bisnis(thr, lgd, biaya, rule=RULE_ENS):
    tier, _, _ = putusan_vec(PMAT_TEST, thr, rule)
    approve = tier != "REJECT"
    bad, good = Y == 1, Y == 0
    if REAL:                       # arus kas realisasi (total dibayar - pokok) dikurangi biaya dana selama tenor
        net_pinjaman = TP - L - (biaya / 100.0) * L * (TERM / 12.0) * SALDO_RATA2
        inc, rugi = net_pinjaman, -net_pinjaman
    else:                          # asumsi: bunga bersih 1 tahun, kerugian = LGD x pokok
        inc, rugi = L * (R - biaya) / 100.0, L * lgd
    r = {
        "n": len(Y), "approve_n": int(approve.sum()), "tolak_n": int((~approve).sum()),
        "approve_rate": approve.mean(),
        "npl_base": bad.mean(),
        "npl_ai": (bad & approve).sum() / max(approve.sum(), 1),
        "inc_base": inc[good].sum(), "loss_base": rugi[bad].sum(),
        "inc_ai": inc[good & approve].sum(), "loss_ai": rugi[bad & approve].sum(),
        "bad_blocked": int((bad & ~approve).sum()), "bad_total": int(bad.sum()),
        "good_rejected": int((good & ~approve).sum()),
        "inc_hilang": inc[good & ~approve].sum(),
        "exposure_ai": L[approve].sum(),
    }
    r["net_base"] = r["inc_base"] - r["loss_base"]
    r["net_ai"] = r["inc_ai"] - r["loss_ai"]
    r["loss_avoided"] = r["loss_base"] - r["loss_ai"]
    return r


GRID_THR = np.round(np.arange(0.05, 0.951, 0.01), 2)


def kurva_threshold(lgd, biaya, rule=RULE_ENS):
    return [hitung_bisnis(t, lgd, biaya, rule) for t in GRID_THR]


def thr_optimal(rule, lgd=LGD_DEFAULT, biaya=BIAYA_DANA_DEFAULT):
    k = kurva_threshold(lgd, biaya, rule)
    i = int(np.argmax([r["net_ai"] for r in k]))
    return float(GRID_THR[i]), k[i]


OPT_RULE = {rule: thr_optimal(rule) for rule in RULES}
OPT_THR, R0 = OPT_RULE[RULE_ENS]
BEST_RULE = max(RULES, key=lambda r: OPT_RULE[r][1]["net_ai"])

# ------------------------------------------------------------
# 5. KOMPONEN HTML
# ------------------------------------------------------------
CSS = """
.kpirow{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:6px 0}
.kpi{border-radius:14px;padding:14px 16px;color:#fff}
.kpi .kl{font-size:11px;opacity:.85;text-transform:uppercase;letter-spacing:.05em}
.kpi .kv{font-size:23px;font-weight:800;margin:4px 0;line-height:1.15}
.kpi .ks{font-size:12px;opacity:.92}
.topbar{border-radius:16px;padding:16px 24px;color:#fff;background:linear-gradient(120deg,#0b1f3a,#12408a 65%,#1d70c9);
  display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
.topbar .t1{font-size:22px;font-weight:800;color:#fff}
.topbar .t2{font-size:12px;opacity:.85;color:#fff}
.topbar .usr{font-size:12px;text-align:right;color:#fff;opacity:.9;line-height:1.5}
.dec{border-radius:16px;padding:18px 22px;color:#fff;margin-bottom:8px}
.dec .dt{font-size:24px;font-weight:800}
.dec .dp{font-size:14px;margin-top:6px}
.dec .dr{font-size:13px;margin-top:8px;opacity:.96}
.dec .dk{font-size:12px;margin-top:8px;opacity:.92}
.infogrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:8px 0}
.info{border-radius:14px;padding:14px 18px;color:#fff;background:#1e293b;font-size:13px;line-height:1.6}
.info b.h{display:block;font-size:14px;margin-bottom:6px;color:#7dd3fc}
.idcard{border-radius:14px;padding:14px 18px;color:#fff;background:#0f2744;margin-bottom:8px}
.idcard .nm{font-size:19px;font-weight:800}
.idcard .sub{font-size:12px;opacity:.85;margin-top:3px}
.badge{display:inline-block;border-radius:999px;padding:2px 10px;font-size:11px;font-weight:700;background:#334155;color:#fff;margin-left:6px}
.gradebox{display:inline-block;border-radius:12px;padding:2px 14px;font-size:30px;font-weight:900;background:rgba(255,255,255,.2);margin-right:10px}
.kpi,.kpi *,.topbar,.topbar *,.dec,.dec *,.info,.info *,.idcard,.idcard *{color:#fff !important}
.info b.h{color:#7dd3fc !important}
"""

C_GREEN, C_RED, C_AMBER, C_SLATE, C_TEAL, C_BLUE, C_PURPLE = (
    "#059669", "#dc2626", "#d97706", "#334155", "#0891b2", "#1d4ed8", "#7c3aed")
GRADE_WARNA = {"A": C_GREEN, "B": "#65a30d", "C": C_AMBER, "D": "#ea580c", "E": C_RED}
TIER_WARNA = {"APPROVE": C_GREEN, "CONDITIONAL": C_AMBER, "REJECT": C_RED}


def kpi(label, value, sub="", warna=C_BLUE):
    return (f'<div class="kpi" style="background:linear-gradient(135deg,{warna},{warna}cc)">'
            f'<div class="kl">{label}</div><div class="kv">{value}</div><div class="ks">{sub}</div></div>')


def kpi_row(items):
    return '<div class="kpirow">' + "".join(items) + "</div>"


def sekarang_wib():
    return (datetime.utcnow() + timedelta(hours=7)).strftime("%d %b %Y %H:%M WIB")


TOPBAR = f"""<div class="topbar"><div><div class="t1">🏦 {NAMA_BANK}</div>
<div class="t2">{NAMA_PRODUK} · analisis pengajuan kredit nasabah</div></div>
<div class="usr">Masuk sebagai: <b>{PERAN_USER}</b><br>Scoring engine: Logistic Regression · KNN · Random Forest</div></div>"""


# ------------------------------------------------------------
# 6. ANTREAN PENGAJUAN (data simulasi platform)
# ------------------------------------------------------------
NAMA_D = ["Budi", "Siti", "Agus", "Dewi", "Rizky", "Putri", "Andi", "Sri", "Hendra", "Ayu", "Fajar", "Nur",
          "Eko", "Rina", "Dimas", "Lestari", "Bayu", "Maya", "Joko", "Wulan", "Irfan", "Tari", "Yoga", "Citra"]
NAMA_B = ["Santoso", "Wijaya", "Pratama", "Hidayat", "Lestari", "Saputra", "Kusuma", "Nugroho", "Rahayu",
          "Setiawan", "Firmansyah", "Wibowo", "Anggraini", "Permana", "Utomo", "Maharani"]
TGL_HARI_INI = (datetime.utcnow() + timedelta(hours=7)).date()
STATUS_AWAL = "Menunggu review"
STATUS_LIST = ["Menunggu review", "Disetujui", "Ditolak", "Perlu dokumen"]


def buat_antrean(n=80, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_test), size=min(n, len(X_test)), replace=False)
    q = X_test.iloc[idx].reset_index(drop=True).copy()
    q.insert(0, "no_aplikasi", [f"APP-{TGL_HARI_INI.strftime('%y%m%d')}-{i + 1:04d}" for i in range(len(q))])
    q.insert(1, "nama", [f"{rng.choice(NAMA_D)} {rng.choice(NAMA_B)}" for _ in range(len(q))])
    q.insert(2, "tgl", [TGL_HARI_INI - timedelta(days=int(rng.integers(0, 14))) for _ in range(len(q))])
    pm = pm_vec(q)
    for i in range(len(NAMA_MODEL)):
        q[f"p_{i}"] = pm[:, i]
    return q


def init_state():
    return {"q": buat_antrean(), "rule": RULE_ENS, "thr": OPT_THR, "status": {}, "log": [], "n_baru": 0}


def skor_q(S):
    q = S["q"]
    pmat = q[[f"p_{i}" for i in range(len(NAMA_MODEL))]].values
    tier, pe, rv = putusan_vec(pmat, S["thr"], S["rule"])
    return tier, pe, rv, pmat


def status_app(S, app):
    return S["status"].get(app, STATUS_AWAL)


def tabel_antrean(S, f_status="Semua", f_rek="Semua", cari=""):
    q = S["q"]
    tier, pe, rv, _ = skor_q(S)
    d = pd.DataFrame({
        "No. Aplikasi": q["no_aplikasi"].values,
        "Tanggal": [t.strftime("%d %b") for t in q["tgl"]],
        "Nama Pemohon": q["nama"].values,
        "Plafon": [fmt(v) for v in q["loan_amount"]],
        "Bunga": [f"{v:.1f}%" for v in q["int_rate"]],
        "Skor Kredit": [skor_kredit(p) for p in pe],
        "Grade": [grade(p) for p in pe],
        "PD": [f"{p:.1%}" for p in pe],
        "Rekomendasi": [LABEL_REKOM[t] for t in tier],
        "Status": [status_app(S, a) for a in q["no_aplikasi"]],
        "_pd": pe,
    })
    if f_status != "Semua":
        d = d[d["Status"] == f_status]
    if f_rek != "Semua":
        d = d[d["Rekomendasi"] == f_rek]
    if cari:
        c = cari.strip().lower()
        d = d[d["Nama Pemohon"].str.lower().str.contains(c) | d["No. Aplikasi"].str.lower().str.contains(c)]
    d = d.assign(_pend=(d["Status"] != STATUS_AWAL).astype(int)).sort_values(["_pend", "_pd"], ascending=[True, False])
    return d.drop(columns=["_pd", "_pend"]).reset_index(drop=True)


def faktor_risiko(row_df, p_base):
    med = X.median()
    out = {}
    for f in FITUR:
        tmp = row_df.copy()
        tmp[f] = med[f]
        out[f] = p_base - float(proba_ensemble(tmp)[0])
    return pd.Series(out)


def plot_skor_faktor(pd_, thr, deltas):
    skor = skor_kredit(pd_)
    cut = [(300, skor_kredit(0.35), "E"), (skor_kredit(0.35), skor_kredit(0.20), "D"),
           (skor_kredit(0.20), skor_kredit(0.10), "C"), (skor_kredit(0.10), skor_kredit(0.05), "B"),
           (skor_kredit(0.05), 850, "A")]
    fig = plt.figure(figsize=(6.4, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.2], hspace=0.7)
    ax = fig.add_subplot(gs[0])
    for a, b, g in cut:
        ax.barh([0], [b - a], left=a, color=GRADE_WARNA[g], height=0.5)
        ax.text((a + b) / 2, 0, g, ha="center", va="center", color="white", fontweight="bold")
    ax.scatter([skor], [0.42], marker="v", s=150, color="black", zorder=5)
    ax.axvline(skor_kredit(thr), color="black", ls="--", lw=1)
    ax.text(skor_kredit(thr), -0.72, f"batas kebijakan ≈ {skor_kredit(thr)}", fontsize=7.5, ha="center")
    ax.set_xlim(300, 850)
    ax.set_ylim(-0.95, 0.85)
    ax.set_yticks([])
    ax.set_title(f"Skor kredit {skor} · Grade {grade(pd_)}", fontsize=10)
    ax.grid(False)
    ax = fig.add_subplot(gs[1])
    d = deltas.sort_values()
    ax.barh([LABEL_FITUR[i] for i in d.index], d.values * 100,
            color=[C_RED if v > 0 else C_GREEN for v in d.values])
    ax.axvline(0, color="#475569", lw=0.8)
    ax.set_xlabel("Pengaruh ke PD (poin %, dibanding debitur tipikal)")
    ax.set_title("Faktor penentu skor", fontsize=10)
    fig.subplots_adjust(left=0.40, right=0.97, top=0.94, bottom=0.10)
    return fig


def alasan_html(deltas):
    naik = [f for f, v in deltas.sort_values(ascending=False).items() if v > 0.005][:3]
    turun = [f for f, v in deltas.sort_values().items() if v < -0.005][:3]
    a = "<br>".join(f"▲ {TXT_NAIK[f]}" for f in naik) or "Tidak ada faktor risiko yang menonjol."
    b = "<br>".join(f"▼ {TXT_TURUN[f]}" for f in turun) or "Tidak ada faktor pendukung yang menonjol."
    return (f'<div class="infogrid"><div class="info"><b class="h">Alasan yang meningkatkan risiko</b>{a}</div>'
            f'<div class="info"><b class="h">Faktor pendukung</b>{b}</div></div>')


def log_df(S, app=None):
    cols = ["Waktu", "No. Aplikasi", "Tindakan", "Analis", "Rekomendasi sistem", "Override", "Catatan"]
    rows = [r for r in S["log"] if app is None or r["No. Aplikasi"] == app]
    return pd.DataFrame(rows[::-1], columns=cols) if rows else pd.DataFrame(columns=cols)


def render_detail(S, app):
    q = S["q"]
    row = q[q["no_aplikasi"] == app].iloc[0]
    inp = pd.DataFrame([[float(row[f]) for f in FITUR]], columns=FITUR)
    pmat = np.array([[row[f"p_{i}"] for i in range(len(NAMA_MODEL))]])
    thr, rule = S["thr"], S["rule"]
    tier_a, pe_a, rv_a = putusan_vec(pmat, thr, rule)
    tier, pe, rv = str(tier_a[0]), float(pe_a[0]), int(rv_a[0])
    g, sk, st = grade(pe), skor_kredit(pe), status_app(S, app)

    items = [kpi("Plafon diajukan", fmt_penuh(row["loan_amount"]), "", C_SLATE),
             kpi("Suku bunga", f"{row['int_rate']:.1f}%", "per tahun", C_SLATE)]
    if "annual_income" in FITUR:
        items += [kpi("Pendapatan tahunan", fmt_penuh(row["annual_income"]), "", C_SLATE),
                  kpi("Plafon / pendapatan", f"{row['loan_amount'] / max(row['annual_income'], 1):.0%}", "", C_SLATE)]
    if "dti" in FITUR:
        items.append(kpi("Rasio utang (DTI)", f"{row['dti']:.1f}%", "", C_SLATE))
    if "total_acc" in FITUR:
        items.append(kpi("Akun kredit", f"{int(row['total_acc'])}", "riwayat", C_SLATE))
    profil = (f'<div class="idcard"><div class="nm">{row["nama"]}<span class="badge">{st}</span></div>'
              f'<div class="sub">{app} · diajukan {row["tgl"].strftime("%d %b %Y")}</div></div>' + kpi_row(items))

    rek = {"APPROVE": "Profil memenuhi kebijakan risiko bank. Dapat diproses.",
           "CONDITIONAL": "Dapat disetujui dengan syarat: ada sinyal risiko (skor mendekati batas atau ada model yang menolak). "
                          "Pertimbangkan plafon lebih kecil, jaminan, atau dokumen pendukung.",
           "REJECT": "Risiko gagal bayar melampaui kebijakan bank menurut aturan keputusan aktif."}[tier]
    tawar = ""
    if tier != "APPROVE":
        for frac in np.arange(0.9, 0.05, -0.1):
            t = inp.copy()
            t["loan_amount"] = float(row["loan_amount"]) * frac
            if putusan_vec(pm_vec(t), thr, rule)[0][0] == "APPROVE":
                tawar = (f'<div class="dr"><b>Counter-offer:</b> plafon ≈ {fmt_penuh(float(row["loan_amount"]) * frac)} '
                         f'({frac:.0%} dari permintaan) masuk zona aman.</div>')
                break
        if not tawar:
            tawar = '<div class="dr"><b>Counter-offer:</b> pengurangan plafon saja belum cukup menurunkan risiko.</div>'
    sisi = [p >= thr for p in pmat[0]]
    sel = max(pmat[0]) - min(pmat[0])
    yakin = ("Tinggi (ketiga model sepakat)" if len(set(sisi)) == 1 and sel < 0.15 else
             "Sedang (arah sama, selisih skor cukup besar)" if len(set(sisi)) == 1 else
             "Rendah (model berbeda pendapat, perlu telaah analis)")
    w = TIER_WARNA[tier]
    keputusan = (f'<div class="dec" style="background:linear-gradient(135deg,{w},{w}cc)">'
                 f'<div class="dt"><span class="gradebox">{g}</span>Rekomendasi sistem: {LABEL_REKOM[tier].upper()}</div>'
                 f'<div class="dp">Skor kredit <b>{sk}</b> · Probabilitas gagal bayar (PD) <b>{pe:.1%}</b> · batas tolak {thr:.0%}</div>'
                 f'<div class="dr">{rek}</div>{tawar}'
                 f'<div class="dk">Aturan: {rule} · Keyakinan: {yakin}</div></div>')

    suara = [kpi(n, f"{pmat[0, i]:.1%}", "✗ Menolak" if pmat[0, i] >= thr else "✓ Menyetujui",
                 C_RED if pmat[0, i] >= thr else C_GREEN) for i, n in enumerate(NAMA_MODEL)]
    suara.append(kpi("Hasil voting", f"{rv} dari 3", "model menolak", C_RED if rv >= 2 else (C_AMBER if rv == 1 else C_GREEN)))
    model_html = '<div style="font-weight:700;margin:6px 0 2px">Penilaian tiap model scoring</div>' + kpi_row(suara)

    deltas = faktor_risiko(inp, pe)
    return profil, keputusan, model_html, alasan_html(deltas), plot_skor_faktor(pe, thr, deltas), log_df(S, app)


KOSONG_DETAIL = ("<i>Pilih satu baris pada tabel antrean untuk melihat profil dan analisis pemohon.</i>", "", "", "", None, log_df({"log": []}))


def render_detail_ui(S, app):
    if not app:
        return KOSONG_DETAIL
    return render_detail(S, app)


def pilih(S, f_status, f_rek, cari, evt: gr.SelectData):
    d = tabel_antrean(S, f_status, f_rek, cari)
    r = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if r >= len(d):
        return (None,) + KOSONG_DETAIL
    app = d.iloc[r]["No. Aplikasi"]
    return (app,) + render_detail(S, app)


def aksi(S, app, tindakan, catatan):
    if not app:
        return S, "⚠️ Pilih pengajuan dari tabel terlebih dahulu."
    q = S["q"]
    row = q[q["no_aplikasi"] == app].iloc[0]
    pmat = np.array([[row[f"p_{i}"] for i in range(len(NAMA_MODEL))]])
    tier = str(putusan_vec(pmat, S["thr"], S["rule"])[0][0])
    override = (tindakan == "Setujui" and tier == "REJECT") or (tindakan == "Tolak" and tier != "REJECT")
    if override and len((catatan or "").strip()) < 5:
        return S, "⚠️ Keputusan berbeda dari rekomendasi sistem (override). Catatan alasan wajib diisi."
    S["status"][app] = {"Setujui": "Disetujui", "Tolak": "Ditolak", "Minta dokumen": "Perlu dokumen"}[tindakan]
    S["log"].append({"Waktu": sekarang_wib(), "No. Aplikasi": app, "Tindakan": tindakan, "Analis": PERAN_USER,
                     "Rekomendasi sistem": LABEL_REKOM[tier], "Override": "Ya" if override else "Tidak",
                     "Catatan": (catatan or "").strip()})
    return S, f"✅ {app}: status diperbarui menjadi **{S['status'][app]}**."


def terapkan(S, rule, thr):
    S["rule"], S["thr"] = rule, float(thr)
    return S, f"✅ Kebijakan diterapkan ke antrean: {ringkas(rule)}, tolak jika skor ≥ {thr:.0%}."


def ajukan(S, nama, loan, rate, inc, dti, acc):
    nilai = dict(loan_amount=loan, int_rate=rate, annual_income=inc, dti=dti, total_acc=acc)
    inp = pd.DataFrame([[float(nilai[f]) for f in FITUR]], columns=FITUR)
    pm = pm_vec(inp)
    S["n_baru"] += 1
    app = f"APP-{TGL_HARI_INI.strftime('%y%m%d')}-N{S['n_baru']:03d}"
    baru = {"no_aplikasi": app, "nama": (nama or "Pemohon Baru").strip() or "Pemohon Baru", "tgl": TGL_HARI_INI}
    baru.update({f: float(nilai[f]) for f in FITUR})
    baru.update({f"p_{i}": float(pm[0, i]) for i in range(len(NAMA_MODEL))})
    S["q"] = pd.concat([S["q"], pd.DataFrame([baru])], ignore_index=True)
    det = render_detail(S, app)
    msg = f"✅ Pengajuan **{app}** atas nama **{baru['nama']}** tercatat dan masuk antrean *Menunggu review*."
    return (S, msg) + det[:5]


# ------------------------------------------------------------
# 7. BERANDA
# ------------------------------------------------------------
def beranda(S):
    q = S["q"]
    tier, pe, rv, _ = skor_q(S)
    st = [status_app(S, a) for a in q["no_aplikasi"]]
    n = len(q)
    ok = tier != "REJECT"
    g = [grade(p) for p in pe]
    ops = kpi_row([
        kpi("Pengajuan dalam antrean", f"{n}", f"{sum(s == STATUS_AWAL for s in st)} menunggu review", C_BLUE),
        kpi("Sudah diputuskan", f"{sum(s in ('Disetujui', 'Ditolak') for s in st)}",
            f"{sum(s == 'Disetujui' for s in st)} disetujui · {sum(s == 'Ditolak' for s in st)} ditolak", C_TEAL),
        kpi("Perlu dokumen", f"{sum(s == 'Perlu dokumen' for s in st)}", "menunggu kelengkapan", C_AMBER),
        kpi("Total plafon diajukan", fmt(q["loan_amount"].sum()), f"rekomendasi setujui: {fmt(q.loc[ok, 'loan_amount'].sum())}", C_SLATE),
        kpi("Rata-rata PD antrean", f"{pe.mean():.1%}", f"{sum(x in ('D', 'E') for x in g)} pemohon grade D/E", C_RED),
    ])
    r = hitung_bisnis(S["thr"], LGD_DEFAULT, BIAYA_DANA_DEFAULT, S["rule"])
    bt = kpi_row([
        kpi("NPL dengan skoring", f"{r['npl_ai']:.1%}", f"vs {r['npl_base']:.1%} tanpa skoring", C_GREEN),
        kpi("Kredit macet dicegah", fmt(r["loss_avoided"]), f"{r['bad_blocked']} dari {r['bad_total']} debitur macet tertahan", C_AMBER),
        kpi("Laba bersih portofolio", fmt(r["net_ai"]), f"tanpa skoring: {fmt(r['net_base'])}", C_BLUE),
        kpi("Approval rate", f"{r['approve_rate']:.1%}", f"kebijakan: {ringkas(S['rule'])}, ≥{S['thr']:.0%}", C_TEAL),
    ])
    html = ('<div style="font-weight:700;margin:4px 0">Operasional hari ini</div>' + ops +
            '<div style="font-weight:700;margin:10px 0 4px">Dampak kebijakan skoring pada portofolio (uji historis / back-test)</div>' + bt)

    fig1, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    urut = list("ABCDE")
    cnt = [g.count(x) for x in urut]
    b = axes[0].bar(urut, cnt, color=[GRADE_WARNA[x] for x in urut])
    axes[0].bar_label(b, fontsize=8)
    axes[0].set_title("Distribusi grade antrean")
    lab = ["Setujui", "Setujui bersyarat", "Tolak"]
    cnt2 = [int((tier == k).sum()) for k in ["APPROVE", "CONDITIONAL", "REJECT"]]
    b = axes[1].bar(lab, cnt2, color=[C_GREEN, C_AMBER, C_RED])
    axes[1].bar_label(b, fontsize=8)
    axes[1].set_title("Rekomendasi sistem")
    fig1.tight_layout()

    t = q.groupby("tgl").size().sort_index()
    fig2, ax = plt.subplots(figsize=(9, 3))
    ax.plot([d.strftime("%d %b") for d in t.index], t.values, marker="o", color=C_BLUE)
    ax.fill_between(range(len(t)), t.values, alpha=0.12, color=C_BLUE)
    ax.set_title("Pengajuan masuk per hari (14 hari terakhir)")
    plt.setp(ax.get_xticklabels(), rotation=30, fontsize=7)
    fig2.tight_layout()
    return html, fig1, fig2


def refresh_semua(S, f_status, f_rek, cari):
    h, p1, p2 = beranda(S)
    return tabel_antrean(S, f_status, f_rek, cari), h, p1, p2


# ------------------------------------------------------------
# 8. KEBIJAKAN, PORTOFOLIO, VALIDASI
# ------------------------------------------------------------
def _uang_axis(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))


def plot_profit_bars(r, label="skoring"):
    kat = ["Pendapatan bunga\nbersih", "Kerugian\nkredit macet", "Laba bersih"]
    base = [r["inc_base"], -r["loss_base"], r["net_base"]]
    ai = [r["inc_ai"], -r["loss_ai"], r["net_ai"]]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs, w = np.arange(3), 0.36
    b1 = ax.bar(xs - w / 2, base, w, color="#94a3b8", label="Tanpa skoring (setujui semua)")
    b2 = ax.bar(xs + w / 2, ai, w, color=C_BLUE, label=f"Dengan skoring ({label})")
    for bars in (b1, b2):
        ax.bar_label(bars, labels=[fmt(b.get_height()) for b in bars], fontsize=7.5, padding=2)
    ax.axhline(0, color="#475569", lw=0.8)
    ax.set_xticks(xs, kat)
    _uang_axis(ax)
    ax.set_title("Dampak kebijakan terhadap laba bank")
    ax.legend(frameon=False, fontsize=8)
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig


def plot_kurva_profit(thr, lgd, biaya, rule):
    kurva = kurva_threshold(lgd, biaya, rule)
    net = np.array([r["net_ai"] for r in kurva])
    opt = GRID_THR[int(np.argmax(net))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(GRID_THR, net, color=C_BLUE, lw=2)
    ax.axhline(kurva[-1]["net_base"], color="#94a3b8", ls="--", lw=1)
    ax.text(GRID_THR[2], kurva[-1]["net_base"], " tanpa skoring", fontsize=8, va="bottom", color="#64748b")
    ax.axvline(thr, color=C_RED, lw=1.2)
    ax.axvline(opt, color=C_GREEN, lw=1.2, ls=":")
    ax.scatter([opt], [net.max()], color=C_GREEN, zorder=5)
    ax.set_xlabel("Batas tolak (PD)")
    ax.set_title(f"Laba bersih vs batas tolak · {ringkas(rule)} (optimal ≈ {opt:.0%})", fontsize=9)
    _uang_axis(ax)
    ax = axes[1]
    ax.plot(GRID_THR, [r["approve_rate"] * 100 for r in kurva], color=C_TEAL, lw=2, label="Approval rate (%)")
    ax.plot(GRID_THR, [r["npl_ai"] * 100 for r in kurva], color=C_RED, lw=2, label="NPL kredit disetujui (%)")
    ax.axvline(thr, color=C_RED, lw=1.2)
    ax.set_xlabel("Batas tolak (PD)")
    ax.set_title("Trade-off: volume kredit vs kualitas portofolio")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def simulasi(thr, lgd, biaya, rule):
    r = hitung_bisnis(thr, lgd, biaya, rule)
    kartu = kpi_row([
        kpi("Approval rate", f"{r['approve_rate']:.1%}", f"{r['approve_n']:,} dari {r['n']:,} pengajuan", C_TEAL),
        kpi("NPL (disetujui)", f"{r['npl_ai']:.1%}", f"tanpa skoring: {r['npl_base']:.1%}", C_GREEN),
        kpi("Laba bersih", fmt(r["net_ai"]), f"tanpa skoring: {fmt(r['net_base'])}", C_BLUE),
        kpi("Kredit macet dicegah", fmt(r["loss_avoided"]), f"{r['bad_blocked']} debitur macet tertahan", C_AMBER),
        kpi("Pendapatan hilang", fmt(r["inc_hilang"]), f"{r['good_rejected']:,} debitur baik tertolak", C_RED),
        kpi("Eksposur kredit", fmt(r["exposure_ai"]), "total pokok disetujui", C_SLATE),
    ])
    return kartu, plot_profit_bars(r, ringkas(rule)), plot_kurva_profit(thr, lgd, biaya, rule)


def _fmt_num(v):
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.1f}"


def plot_segmen(fitur):
    q = pd.qcut(data[fitur], 4, duplicates="drop")
    g = data.groupby(q, observed=True)["loan_status"].agg(["mean", "size"])
    lab = [f"{_fmt_num(i.left)} – {_fmt_num(i.right)}" for i in g.index]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(lab, g["mean"] * 100, color=C_BLUE)
    ax.bar_label(bars, labels=[f"{m:.1%}" for m in g["mean"]], fontsize=8, padding=2)
    ax.axhline(data["loan_status"].mean() * 100, color=C_RED, ls="--", lw=1)
    ax.set_ylabel("Kredit macet (%)")
    ax.set_xlabel(LABEL_FITUR[fitur] + " (kuartil)")
    ax.set_title(f"Kredit macet menurut {LABEL_FITUR[fitur].lower()}")
    ax.margins(y=0.2)
    plt.setp(ax.get_xticklabels(), rotation=15, fontsize=8)
    fig.tight_layout()
    return fig


def plot_heatmap():
    a, b = "int_rate", ("dti" if "dti" in FITUR else FITUR[-1])
    qa = pd.qcut(data[a], 4, labels=False, duplicates="drop")
    qb = pd.qcut(data[b], 4, labels=False, duplicates="drop")
    pv = data.groupby([qa, qb])["loan_status"].mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(5.4, 4))
    im = ax.imshow(pv.values, cmap="RdYlGn_r", aspect="auto", origin="lower")
    for (i, j), v in np.ndenumerate(pv.values):
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(pv.shape[1]), [f"Q{k + 1}" for k in range(pv.shape[1])])
    ax.set_yticks(range(pv.shape[0]), [f"Q{k + 1}" for k in range(pv.shape[0])])
    ax.set_xlabel(f"{LABEL_FITUR[b]} (Q1 rendah → Q4 tinggi)")
    ax.set_ylabel(f"{LABEL_FITUR[a]}")
    ax.set_title("Peta panas kredit macet (%)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_tier(thr):
    lo = LO_RATIO * thr
    masks = [("Setujui", P < lo, C_GREEN), ("Bersyarat", (P >= lo) & (P < thr), C_AMBER), ("Tolak", P >= thr, C_RED)]
    rates = [Y[m].mean() if m.sum() else 0 for _, m, _ in masks]
    ns = [int(m.sum()) for _, m, _ in masks]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    bars = ax.bar([n for n, _, _ in masks], [r * 100 for r in rates], color=[c for _, _, c in masks])
    ax.bar_label(bars, labels=[f"{r:.1%}\n(n={n})" for r, n in zip(rates, ns)], fontsize=8, padding=2)
    ax.axhline(Y.mean() * 100, color="#475569", ls="--", lw=1)
    ax.set_ylabel("Kredit macet aktual (%)")
    ax.set_title("Validasi: rekomendasi vs kredit macet sebenarnya")
    ax.margins(y=0.25)
    fig.tight_layout()
    return fig


def plot_strategi():
    rows = [("Tanpa skoring\n(setujui semua)", R0["net_base"], "#94a3b8")]
    for rule in RULES:
        rows.append((ringkas(rule).replace(" saja", "\n(model tunggal)"),
                     OPT_RULE[rule][1]["net_ai"], C_GREEN if rule == BEST_RULE else C_BLUE))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1])
    ax.bar_label(bars, labels=[fmt(b.get_width()) for b in bars], fontsize=8, padding=3)
    ax.axvline(0, color="#475569", lw=0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.set_title("Laba bersih bank menurut aturan skoring (hijau = terbaik)")
    ax.margins(x=0.2)
    fig.tight_layout()
    return fig


def tabel_strategi():
    rows = [{"Aturan skoring": "Tanpa skoring (setujui semua)", "Batas tolak": "-", "Approval rate": "100%",
             "NPL kredit disetujui": f"{R0['npl_base']:.1%}", "Kerugian dihindari": fmt(0), "Laba bersih": fmt(R0["net_base"])}]
    for rule in sorted(RULES, key=lambda r: -OPT_RULE[r][1]["net_ai"]):
        t, r = OPT_RULE[rule]
        rows.append({"Aturan skoring": rule, "Batas tolak": f"{t:.0%}", "Approval rate": f"{r['approve_rate']:.1%}",
                     "NPL kredit disetujui": f"{r['npl_ai']:.1%}", "Kerugian dihindari": fmt(r["loss_avoided"]),
                     "Laba bersih": fmt(r["net_ai"])})
    return pd.DataFrame(rows)


def plot_importance():
    rf = models["Random Forest"]
    imp_rf = pd.Series(rf.feature_importances_, index=FITUR)
    lr_coef = pd.Series(models["Logistic Regression"].named_steps["clf"].coef_[0], index=FITUR)
    Xs = X_test.sample(min(len(X_test), 1500), random_state=42)
    perm = permutation_importance(models["KNN"], Xs, y_test.loc[Xs.index], scoring="roc_auc",
                                  n_repeats=5, random_state=42, n_jobs=-1)
    imp_knn = pd.Series(perm.importances_mean, index=FITUR)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (judul, s, w) in zip(axes, [
            ("Random Forest\n(feature importance)", imp_rf, WARNA_MODEL["Random Forest"]),
            ("Logistic Regression\n(koefisien terstandarisasi)", lr_coef, WARNA_MODEL["Logistic Regression"]),
            ("KNN\n(permutation importance)", imp_knn, WARNA_MODEL["KNN"])]):
        s = s.sort_values()
        ax.barh([LABEL_FITUR[i] for i in s.index], s.values, color=w)
        ax.set_title(judul, fontsize=10)
    fig.tight_layout()
    return fig


def plot_roc():
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for nama, p in PROBA_TEST.items():
        fpr, tpr, _ = roc_curve(Y, p)
        ax.plot(fpr, tpr, color=WARNA_MODEL[nama], lw=3 if "Ensemble" in nama else 1.6,
                label=f"{nama} (AUC {roc_auc_score(Y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def tabel_model(thr):
    rows = []
    for nama, p in PROBA_TEST.items():
        pred = (p >= thr).astype(int)
        rows.append({"Model": nama, "Accuracy": accuracy_score(Y, pred),
                     "Precision": precision_score(Y, pred, zero_division=0),
                     "Recall": recall_score(Y, pred, zero_division=0),
                     "F1-Score": f1_score(Y, pred, zero_division=0),
                     "ROC-AUC": roc_auc_score(Y, p)})
    return pd.DataFrame(rows).round(4)


def plot_distribusi_skor(thr):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(P[Y == 0], bins=30, alpha=0.65, color=C_GREEN, label="Lancar")
    ax.hist(P[Y == 1], bins=30, alpha=0.65, color=C_RED, label="Macet")
    ax.axvline(thr, color="black", ls="--", lw=1)
    ax.set_xlabel("Probabilitas gagal bayar (PD)")
    ax.set_ylabel("Jumlah debitur")
    ax.set_title("Pemisahan debitur lancar vs macet")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def underwriting_batch(file, rule, thr, lgd, biaya):
    if file is None:
        return "<i>Upload file CSV terlebih dahulu.</i>", None, None
    df = pd.read_csv(file.name if hasattr(file, "name") else file)
    df = df.rename(columns={"loan_amnt": "loan_amount", "annual_inc": "annual_income"})
    kurang = [f for f in FITUR if f not in df.columns]
    if kurang:
        return f"<b>Kolom wajib tidak ada:</b> {kurang}. Dibutuhkan: {FITUR}", None, None
    df = df.copy()
    for f in FITUR:
        df[f] = _num(df[f])
    df = df.dropna(subset=FITUR)
    pmat = pm_vec(df)
    tier, pe, rv = putusan_vec(pmat, thr, rule)
    out = df.copy()
    out["PD"] = pe.round(4)
    out["skor_kredit"] = [skor_kredit(p) for p in pe]
    out["grade"] = [grade(p) for p in pe]
    for i, n in enumerate(NAMA_MODEL):
        out[f"PD_{n.replace(' ', '_')}"] = pmat[:, i].round(4)
    out["model_menolak"] = rv
    out["rekomendasi"] = [LABEL_REKOM[t] for t in tier]
    out["expected_loss"] = (pe * df["loan_amount"].values * lgd).round(0)
    ok = tier != "REJECT"
    html = kpi_row([
        kpi("Pengajuan diproses", f"{len(out):,}", "", C_SLATE),
        kpi("Approval rate", f"{ok.mean():.1%}", f"{(tier == 'APPROVE').sum()} setujui · {(tier == 'CONDITIONAL').sum()} bersyarat · {(tier == 'REJECT').sum()} tolak", C_TEAL),
        kpi("Eksposur disetujui", fmt(df.loc[ok, "loan_amount"].sum()), "total pokok kredit", C_BLUE),
        kpi("Expected loss", fmt(out.loc[ok, "expected_loss"].sum()), "pada kredit disetujui", C_RED),
    ])
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    out.to_csv(tmp.name, index=False)
    return html, out, tmp.name


def rentang(f):
    lo, hi = float(np.floor(X[f].quantile(0.01))), float(np.ceil(X[f].quantile(0.99)))
    return lo, (hi if hi > lo else lo + 1)


DEF = {f: float(np.round(X[f].median(), 1 if X[f].max() < 100 else 0)) for f in FITUR}
RNG = {f: rentang(f) for f in FITUR}

# ------------------------------------------------------------
# 9. PLATFORM (GRADIO)
# ------------------------------------------------------------
with gr.Blocks(title=f"{NAMA_PRODUK} - {NAMA_BANK}", theme=gr.themes.Soft(primary_hue="blue"), css=CSS) as demo:
    S = gr.State(init_state())
    sel = gr.State(None)
    gr.HTML(TOPBAR)
    gr.Markdown(f"Data pelatihan: {SUMBER_DATA} · {len(data):,} debitur historis · ROC-AUC ensemble {AUC_ENS:.3f}. "
                f"Nama pemohon, nomor aplikasi, dan tanggal pada antrean adalah data simulasi.")
    if AUC_ENS < 0.58:
        gr.Markdown("⚠️ **Sinyal prediktif data sangat lemah (AUC mendekati 0,5).** Data kemungkinan acak, hasil skoring tidak bermakna.")

    with gr.Tabs():
        # ---------- Beranda
        with gr.TabItem("🏠 Beranda"):
            b_kpi = gr.HTML()
            b_p1 = gr.Plot()
            b_p2 = gr.Plot()

        # ---------- Antrean
        with gr.TabItem("📋 Antrean Pengajuan"):
            gr.Markdown("Daftar pengajuan kredit yang perlu ditelaah. **Klik satu baris** untuk membuka profil, skor kredit, dan analisis pemohon.")
            with gr.Row():
                f_status = gr.Dropdown(["Semua"] + STATUS_LIST, value="Semua", label="Status")
                f_rek = gr.Dropdown(["Semua", "Setujui", "Setujui bersyarat", "Tolak"], value="Semua", label="Rekomendasi sistem")
                f_cari = gr.Textbox(label="Cari nama / no. aplikasi", placeholder="mis. Budi atau APP-")
            q_table = gr.Dataframe(interactive=False, wrap=True, label="Antrean pengajuan")
            gr.Markdown("---")
            with gr.Row():
                with gr.Column(scale=6):
                    d_profil = gr.HTML(KOSONG_DETAIL[0])
                    d_keputusan = gr.HTML()
                    d_model = gr.HTML()
                with gr.Column(scale=5):
                    d_alasan = gr.HTML()
                    d_plot = gr.Plot()
            gr.Markdown("**Keputusan analis**")
            a_catatan = gr.Textbox(label="Catatan analis (wajib bila keputusan berbeda dari rekomendasi sistem)", lines=2)
            with gr.Row():
                a_setuju = gr.Button("✅ Setujui", variant="primary")
                a_tolak = gr.Button("⛔ Tolak", variant="stop")
                a_dok = gr.Button("📎 Minta dokumen tambahan")
            a_msg = gr.Markdown()
            gr.Markdown("**Jejak audit pengajuan ini**")
            d_log = gr.Dataframe(interactive=False, wrap=True)

        # ---------- Pengajuan baru
        with gr.TabItem("➕ Pengajuan Baru"):
            gr.Markdown("Input pengajuan kredit baru. Sistem langsung menghitung skor kredit dan rekomendasi, lalu pengajuan masuk ke antrean.")
            with gr.Row():
                with gr.Column(scale=4):
                    n_nama = gr.Textbox(label="Nama pemohon", value="Calon Pemohon")
                    n_loan = gr.Number(value=DEF["loan_amount"], label=f"Plafon kredit diajukan ({CUR})")
                    n_rate = gr.Slider(RNG["int_rate"][0], max(RNG["int_rate"][1], 30), value=DEF["int_rate"], step=0.1, label="Suku bunga (% per tahun)")
                    n_inc = gr.Number(value=DEF.get("annual_income", 0), label=f"Pendapatan tahunan ({CUR})", visible="annual_income" in FITUR)
                    n_dti = gr.Slider(0, max(RNG.get("dti", (0, 50))[1], 50), value=DEF.get("dti", 0), step=0.5, label="Rasio utang / pendapatan (%)", visible="dti" in FITUR)
                    n_acc = gr.Slider(0, max(RNG.get("total_acc", (0, 30))[1], 30), value=DEF.get("total_acc", 0), step=1, label="Jumlah akun kredit", visible="total_acc" in FITUR)
                    n_btn = gr.Button("Ajukan & hitung skor", variant="primary")
                with gr.Column(scale=6):
                    n_msg = gr.Markdown()
                    n_profil = gr.HTML()
                    n_keputusan = gr.HTML()
                    n_model = gr.HTML()
                    n_alasan = gr.HTML()
                    n_plot = gr.Plot()

        # ---------- Kebijakan
        with gr.TabItem("⚙️ Kebijakan Kredit"):
            gr.Markdown("**Untuk Risk Manager.** Atur aturan keputusan dan batas tolak, lihat dampaknya ke laba dan NPL, lalu terapkan ke antrean.")
            if REAL:
                gr.Markdown(f"Laba back-test dihitung dari **arus kas realisasi** tiap pinjaman (total pembayaran − pokok) pada data historis, "
                            f"dikurangi **biaya dana** selama tenor. LGD tidak dipakai di back-test; LGD teramati pada pinjaman macet adalah **{LGD_DEFAULT:.0%}** "
                            f"(dipakai untuk expected loss pada unggah massal).")
            k_rule = gr.Radio(RULES, value=RULE_ENS, label="Aturan keputusan (cara menggabungkan 3 model scoring)")
            with gr.Row():
                k_thr = gr.Slider(0.05, 0.95, value=OPT_THR, step=0.01, label="Tolak jika PD ≥")
                k_lgd = gr.Slider(0.2, 1.0, value=LGD_DEFAULT, step=0.01, label="Loss Given Default", interactive=not REAL)
                k_biaya = gr.Slider(0, 15, value=BIAYA_DANA_DEFAULT, step=0.5, label="Biaya dana (% per tahun)")
            k_kartu = gr.HTML()
            k_bar = gr.Plot()
            k_kurva = gr.Plot()
            with gr.Row():
                k_btn = gr.Button("Terapkan kebijakan ini ke antrean", variant="primary")
                k_msg = gr.Markdown()

        # ---------- Portofolio
        with gr.TabItem("📊 Portofolio Debitur"):
            gr.Markdown("**Untuk Risk Manager.** Di segmen mana kredit macet terkonsentrasi?")
            with gr.Row():
                with gr.Column():
                    p_pilih = gr.Dropdown(FITUR, value="int_rate", label="Segmentasi menurut")
                    p_plot = gr.Plot()
                gr.Plot(value=plot_heatmap())
            with gr.Row():
                gr.Plot(value=plot_distribusi_skor(OPT_THR))
                gr.Plot(value=plot_tier(OPT_THR))

        # ---------- Unggah massal
        with gr.TabItem("📥 Unggah Massal (CSV)"):
            gr.Markdown(f"Upload daftar pengajuan (kolom: `{', '.join(FITUR)}`). Setiap baris diberi skor kredit, grade, dan rekomendasi.")
            m_file = gr.File(label="File CSV", file_types=[".csv"])
            m_rule = gr.Radio(RULES, value=RULE_ENS, label="Aturan keputusan")
            with gr.Row():
                m_thr = gr.Slider(0.05, 0.95, value=OPT_THR, step=0.01, label="Tolak jika PD ≥")
                m_lgd = gr.Slider(0.2, 1.0, value=LGD_DEFAULT, step=0.05, label="Loss Given Default")
                m_biaya = gr.Slider(0, 15, value=BIAYA_DANA_DEFAULT, step=0.5, label="Biaya dana (%)")
            m_btn = gr.Button("Proses", variant="primary")
            m_ringkas = gr.HTML()
            m_tabel = gr.Dataframe(label="Hasil")
            m_unduh = gr.File(label="Unduh hasil (CSV)")

        # ---------- Validasi model
        with gr.TabItem("🔬 Validasi Model"):
            gr.Markdown(
                "### Dasar scoring engine\n"
                "- **Logistic Regression**: stabil dan mudah dijelaskan ke auditor/regulator.\n"
                "- **KNN**: menilai pemohon berdasarkan kemiripan dengan debitur historis.\n"
                "- **Random Forest**: menangkap pola non-linear antar variabel.\n\n"
                "Ketiganya dibandingkan sebagai aturan keputusan. Setiap aturan diuji dengan batas tolak optimalnya pada data uji.")
            gr.Dataframe(value=tabel_strategi(), label="Perbandingan aturan skoring")
            gr.Plot(value=plot_strategi())
            gr.Dataframe(value=tabel_model(OPT_THR), label=f"Metrik klasifikasi pada batas tolak kebijakan ({OPT_THR:.0%})")
            gr.Plot(value=plot_roc())
            gr.Plot(value=plot_importance())
            gr.Markdown("Catatan tata kelola: batas tolak optimal dicari pada data uji untuk perbandingan. "
                        "Di produksi, batas ditetapkan pada data validasi dan dipantau berkala (drift, NPL aktual).")

    # ---------- wiring
    REFRESH_IN = [S, f_status, f_rek, f_cari]
    REFRESH_OUT = [q_table, b_kpi, b_p1, b_p2]
    PANEL = [d_profil, d_keputusan, d_model, d_alasan, d_plot, d_log]

    demo.load(refresh_semua, REFRESH_IN, REFRESH_OUT)
    for c in (f_status, f_rek):
        c.change(lambda S_, a, b, c_: tabel_antrean(S_, a, b, c_), [S, f_status, f_rek, f_cari], q_table)
    f_cari.change(lambda S_, a, b, c_: tabel_antrean(S_, a, b, c_), [S, f_status, f_rek, f_cari], q_table)
    q_table.select(pilih, [S, f_status, f_rek, f_cari], [sel] + PANEL)

    for btn, nama_aksi in [(a_setuju, "Setujui"), (a_tolak, "Tolak"), (a_dok, "Minta dokumen")]:
        btn.click(lambda S_, ap, ct, n=nama_aksi: aksi(S_, ap, n, ct), [S, sel, a_catatan], [S, a_msg]) \
           .then(refresh_semua, REFRESH_IN, REFRESH_OUT) \
           .then(render_detail_ui, [S, sel], PANEL)

    n_btn.click(ajukan, [S, n_nama, n_loan, n_rate, n_inc, n_dti, n_acc],
                [S, n_msg, n_profil, n_keputusan, n_model, n_alasan, n_plot]) \
         .then(refresh_semua, REFRESH_IN, REFRESH_OUT)

    k_in = [k_thr, k_lgd, k_biaya, k_rule]
    k_out = [k_kartu, k_bar, k_kurva]
    for c in k_in:
        c.change(simulasi, k_in, k_out)
    demo.load(simulasi, k_in, k_out)
    k_btn.click(terapkan, [S, k_rule, k_thr], [S, k_msg]).then(refresh_semua, REFRESH_IN, REFRESH_OUT)

    p_pilih.change(plot_segmen, p_pilih, p_plot)
    demo.load(plot_segmen, p_pilih, p_plot)
    m_btn.click(underwriting_batch, [m_file, m_rule, m_thr, m_lgd, m_biaya], [m_ringkas, m_tabel, m_unduh])

if __name__ == "__main__":
    demo.launch(share=True, debug=True)
