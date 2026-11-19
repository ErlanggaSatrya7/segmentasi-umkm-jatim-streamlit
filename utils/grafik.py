"""Tema grafik matplotlib agar cocok dengan tema gelap Streamlit."""
import matplotlib.pyplot as plt
from cycler import cycler

LATAR = "#14181F"
TEKS = "#E6EDF3"
GARIS = "#3A4452"
GRID = "#2B3440"
MINT = "#2EC4B6"
AMBER = "#E09F3E"
TERAKOTA = "#C8553D"


def terapkan_tema_gelap():
    plt.rcParams.update({
        "figure.facecolor": LATAR,
        "axes.facecolor": LATAR,
        "savefig.facecolor": LATAR,
        "axes.edgecolor": GARIS,
        "axes.labelcolor": TEKS,
        "axes.titlecolor": TEKS,
        "text.color": TEKS,
        "xtick.color": TEKS,
        "ytick.color": TEKS,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=[MINT, TERAKOTA, AMBER]),
    })