"""Tampilan bersama (tema, masthead institusi, stepper tahapan, CSS) untuk semua halaman."""
import base64
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# ====== ISI SESUAI KEBUTUHAN ======
JUDUL_SKRIPSI = "Segmentasi UMKM Jawa Timur dengan Weighted Ensemble Clustering berbasis Fuzzy Entropy"
PENELITI = "Erlangga Satrya Husada"
# ==================================

LOGOS = [
    ("logo-utm.png", "Universitas Trunojoyo Madura"),
    ("logo-ft.png", "Fakultas Teknik"),
    ("logo-sistem-informasi.png", "Program Studi Sistem Informasi"),
]

# Urutan tahapan penelitian (judul halaman -> label singkat di stepper)
STEPS = [
    ("Segmentasi UMKM Jawa Timur", "Data"),
    ("Data Preparation", "Preparation"),
    ("Transformasi dan Hopkins", "Transformasi"),
    ("Baseline", "Baseline"),
    ("Fuzzy Entropy", "Fuzzy Entropy"),
    ("Base Clustering FE", "Base Clustering"),
    ("Bobot dan Konsensus", "Konsensus"),
    ("Evaluasi dan Perbandingan", "Evaluasi"),
    ("Profil Cluster", "Profil"),
]

NAVY = "#12355B"
NAVY_2 = "#1F4E7F"
GOLD = "#C9A227"
LINE = "#DDE3EA"
MUTED = "#5B6675"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&family=Source+Serif+4:wght@600;700&display=swap');

html, body, .stApp, [class*="css"] {{ font-family: 'Source Sans 3', sans-serif; }}
.stAppDeployButton, #MainMenu, footer {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1280px; }}

/* ---------- Judul bagian ---------- */
h1, h2, h3, h4 {{ font-family: 'Source Serif 4', serif; color: {NAVY}; letter-spacing: -0.01em; }}
h2, h3 {{ margin-top: 2rem; padding-bottom: .4rem; border-bottom: 1px solid {LINE}; }}
h3 {{ font-size: 1.35rem; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}

/* ---------- Masthead ---------- */
.mast {{ background: #fff; border: 1px solid {LINE}; border-top: 4px solid {NAVY};
        border-radius: 10px; margin-bottom: 1.6rem; overflow: hidden; }}
.mast-id {{ display: flex; align-items: center; gap: 1rem; padding: .8rem 1.4rem;
           border-bottom: 1px solid {LINE}; }}
.mast-id img {{ height: 46px; width: auto; object-fit: contain; }}
.mast-id .sep {{ width: 1px; height: 36px; background: {LINE}; }}
.mast-id .inst {{ margin-left: auto; text-align: right; line-height: 1.25; color: {MUTED}; font-size: .88rem; }}
.mast-id .inst b {{ display: block; color: {NAVY}; font-size: .98rem; font-weight: 600; }}

.mast-title {{ padding: 1.5rem 1.4rem 1.3rem; }}
.mast-title h1 {{ margin: 0; padding: 0; border: 0; font-size: 2.35rem; line-height: 1.15; color: {NAVY}; }}
.mast-title p {{ margin: .55rem 0 0; color: {MUTED}; font-size: 1.05rem; max-width: 70ch; }}
.mast-title .bab {{ display: inline-block; margin-top: .8rem; padding: .15rem .65rem; font-size: .82rem; font-weight: 600;
                   color: {NAVY}; background: #F3EBC8; border-radius: 999px; }}

/* ---------- Stepper tahapan ---------- */
.pipe {{ display: flex; padding: 1rem 1.4rem 1rem; background: #F7F9FC; border-top: 1px solid {LINE}; }}
.pipe .st {{ flex: 1; display: flex; flex-direction: column; align-items: center; position: relative; min-width: 0; }}
.pipe .st::before {{ content: ""; position: absolute; top: 8px; left: -50%; width: 100%; height: 2px; background: #CBD3DD; }}
.pipe .st:first-child::before {{ display: none; }}
.pipe .st.done::before, .pipe .st.cur::before {{ background: {NAVY}; }}
.pipe .dot {{ width: 18px; height: 18px; border-radius: 50%; background: #fff; border: 2px solid #B9C3CF; z-index: 1; box-sizing: border-box; }}
.pipe .done .dot {{ background: {NAVY}; border-color: {NAVY}; }}
.pipe .cur .dot {{ background: {GOLD}; border-color: {NAVY}; box-shadow: 0 0 0 4px {GOLD}40; }}
.pipe .lb {{ margin-top: .45rem; font-size: .78rem; color: #7A8594; text-align: center; line-height: 1.2; padding: 0 .15rem; }}
.pipe .done .lb {{ color: {NAVY_2}; }}
.pipe .cur .lb {{ color: {NAVY}; font-weight: 700; }}

/* ---------- Komponen ---------- */
[data-testid="stMetric"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 8px; padding: 1rem 1.2rem; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .92rem; }}
[data-testid="stMetricValue"] {{ color: {NAVY}; font-family: 'Source Serif 4', serif; font-weight: 700; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 8px; overflow: hidden; background: #fff; }}
[data-testid="stFileUploader"] section {{ background: #fff; border: 1.5px dashed #9FB3C8; border-radius: 8px; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}
.stButton > button, .stDownloadButton > button {{ background: {NAVY}; color: #fff; border: 0; border-radius: 8px; font-weight: 600; padding: .5rem 1.2rem; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: {NAVY_2}; color: #fff; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {NAVY}; font-weight: 700; }}
[data-testid="stExpander"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 8px; }}

/* ---------- Alur metodologi ---------- */
.flow {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: .4rem 0 1rem; }}
.flow .it {{ background: #fff; border: 1px solid {LINE}; border-radius: 8px; padding: .85rem 1rem; }}
.flow .it small {{ color: {GOLD}; font-weight: 700; font-size: .78rem; }}
.flow .it b {{ display: block; color: {NAVY}; margin: .1rem 0 .25rem; font-size: 1rem; }}
.flow .it span {{ display: block; color: {MUTED}; font-size: .88rem; line-height: 1.35; }}
.about {{ background: #fff; border: 1px solid {LINE}; border-left: 4px solid {NAVY}; border-radius: 8px;
         padding: 1rem 1.3rem; color: #2B3644; line-height: 1.6; max-width: 100ch; }}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.side-note {{ margin-top: 1.5rem; padding: .9rem 1rem; border-left: 3px solid {GOLD}; background: #F7F9FC;
             border-radius: 0 8px 8px 0; font-size: .82rem; color: {MUTED}; line-height: 1.4; }}
.side-note b {{ color: {NAVY}; display: block; margin-bottom: .25rem; }}

@media (max-width: 900px) {{
    .flow {{ grid-template-columns: repeat(2, 1fr); }}
    .mast-id {{ flex-wrap: wrap; }}
    .mast-id .inst {{ margin-left: 0; text-align: left; width: 100%; }}
    .mast-title h1 {{ font-size: 1.6rem; }}
    .pipe .lb {{ display: none; }}
    .pipe .cur .lb {{ display: block; position: absolute; top: 24px; white-space: nowrap; }}
    .pipe {{ padding-bottom: 1.8rem; }}
}}
</style>
"""


def terapkan_tema_terang() -> None:
    """Tema matplotlib terang (menggantikan terapkan_tema_gelap)."""
    try:
        import matplotlib as mpl
        from cycler import cycler
    except ImportError:
        return
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#C3CCD8", "axes.labelcolor": "#1B2430", "text.color": "#1B2430",
        "axes.titlecolor": NAVY, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E6EAF0", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
        "axes.prop_cycle": cycler(color=[NAVY, GOLD, "#2A9D8F", "#C0504D", "#7B6FB0"]),
    })


@st.cache_resource
def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def _logos() -> str:
    parts = []
    for fname, alt in LOGOS:
        p = ASSETS / fname
        if p.exists():
            parts.append(f'<img src="data:image/png;base64,{_b64(str(p))}" alt="{alt}" title="{alt}">')
    return '<div class="sep"></div>'.join(parts)


def _stepper(title: str) -> str:
    idx = next((i for i, (t, _) in enumerate(STEPS) if t == title), None)
    if idx is None:
        return ""
    items = []
    for i, (_, label) in enumerate(STEPS):
        cls = "done" if i < idx else "cur" if i == idx else "todo"
        items.append(f'<div class="st {cls}"><span class="dot"></span><span class="lb">{label}</span></div>')
    return f'<div class="pipe">{"".join(items)}</div>'


def setup_page(title: str, subtitle: str = "", bab: str = "", icon: str = "📊") -> None:
    """Panggil di baris pertama setiap halaman.
    title    : judul halaman (samakan dengan nama di STEPS agar stepper aktif otomatis)
    subtitle : keterangan singkat
    bab      : opsional, mis. "Bab 4.3.1 – 4.3.3"
    """
    st.set_page_config(page_title=f"{title} | Segmentasi UMKM Jatim", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    terapkan_tema_terang()

    utm = ASSETS / LOGOS[0][0]
    if utm.exists():
        try:
            st.logo(str(utm), size="large")
        except Exception:
            pass

    sub = f"<p>{subtitle}</p>" if subtitle else ""
    chip = f'<span class="bab">{bab}</span>' if bab else ""
    html = (
        '<div class="mast">'
        f'<div class="mast-id">{_logos()}'
        '<div class="inst"><b>Program Studi Sistem Informasi</b>Fakultas Teknik, Universitas Trunodjoyo Madura</div></div>'
        f'<div class="mast-title"><h1>{title}</h1>{sub}{chip}</div>'
        f'{_stepper(title)}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

    who = f"<br>{PENELITI}" if PENELITI else ""
    st.sidebar.markdown(
        f'<div class="side-note"><b>Penelitian skripsi</b>{JUDUL_SKRIPSI}{who}</div>',
        unsafe_allow_html=True,
    )