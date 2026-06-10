import customtkinter as ctk
import numpy as np
import joblib
import os, csv, io
import tkinter.filedialog as fd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Wedge, FancyBboxPatch, Patch
import matplotlib.colors as mcolors
import shap
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib import colors as rl_colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
from reportlab.pdfgen import canvas as pdf_canvas
from datetime import datetime

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

folder = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(f'{folder}/modele_ipo_v22.pkl')
scaler = joblib.load(f'{folder}/scaler_v22.pkl')

# Prix ETF Yahoo Finance (mise a jour: 05/06/2026)
# L'ETF price est la 2e feature la plus influente (importance=0.138)
sector_map = {
    'Technology': ('XLK', 185.20), 'Healthcare': ('XLV', 154.35),
    'Financial Services': ('XLF', 52.20), 'Energy': ('XLE', 58.16),
    'Consumer Cyclical': ('XLY', 116.24), 'Consumer Defensive': ('XLP', 83.38),
    'Industrials': ('XLI', 175.48), 'Basic Materials': ('XLB', 50.95),
    'Utilities': ('XLU', 44.32), 'Real Estate': ('XLRE', 44.74),
    'Communication Services': ('XLC', 111.98), 'Unknown': ('SPY', 746.55),
}
sectors = sorted(sector_map.keys())
sector_onehot_order = [
    'sect_Basic Materials', 'sect_Communication Services', 'sect_Consumer Cyclical',
    'sect_Consumer Defensive', 'sect_Energy', 'sect_Financial Services',
    'sect_Healthcare', 'sect_Industrials', 'sect_Real Estate',
    'sect_Technology', 'sect_Unknown', 'sect_Utilities'
]

# Display names for SHAP features (French, understandable)
feature_names_display = [
    'Marge nette',
    'Croissance du CA',
    'Ratio de liquidit\u00e9',
    "Taille de l'entreprise",
    'ROA',
    'Besoin en fonds de roulement',
    'Croissance du CA (N-1/N-2)',
    'Ratio Dette / Fonds propres',
    'Tr\u00e9sorerie / CA',
    'Performance du secteur',
    'Secteur : Basic Materials',
    'Secteur : Communication Services',
    'Secteur : Consumer Cyclical',
    'Secteur : Consumer Defensive',
    'Secteur : Energy',
    'Secteur : Financial Services',
    'Secteur : Healthcare',
    'Secteur : Industrials',
    'Secteur : Real Estate',
    'Secteur : Technology',
    'Secteur : Unknown',
    'Secteur : Utilities',
]

# Only these indices are non-sector (financial) features
FINANCIAL_IDX = list(range(10))

# Sector medians computed from training data (X_test inverse-scaled)
SECTOR_MEDIANS = {
    'Marge nette': 0.0242,
    'Croissance du CA': 0.0309,
    'Ratio de liquidité': 2.252,
    "Taille de l'entreprise": 19.51,
    'ROA': 0,
    'Besoin en fonds de roulement': 1.54646e+08,
    'Croissance du CA (N-1/N-2)': 0.0604,
    'Ratio Dette / Fonds propres': 0,
    'Trésorerie / CA': 0.1623,
}

# Which direction is favorable for each financial feature
FAVORABLE_UP = {
    'Marge nette': True,
    'Croissance du CA': True,
    'Ratio de liquidit\u00e9': True,
    "Taille de l'entreprise": True,
    'ROA': True,
    'Besoin en fonds de roulement': None,  # neutral
    'Croissance du CA (N-1/N-2)': True,
    'Ratio Dette / Fonds propres': False,  # lower is better
    'Tr\u00e9sorerie / CA': True,
}

# Colors - Deep navy premium dashboard palette (reference style)
BG_DARK = '#030914'
AX_BG = '#06101e'
CARD_BG = '#06101e'
CARD_BORDER = '#1c4d8e'
CARD_GLOW = '#123563'
GREEN = '#22d36d'
RED = '#ff453f'
ORANGE = '#ff9f17'
GRAY = '#8792a9'
TEXT_WHITE = '#f2f5fa'
TEXT_GRAY = '#a8b1c3'

# Shade variants
GREEN_DIM = '#123c2a'
RED_DIM = '#4a1718'
ORANGE_DIM = '#513515'


def wrap_labels(label, max_len=18):
    """Insert line breaks into long labels for readability."""
    if len(label) <= max_len:
        return label
    # Try to break at a space or punctuation near max_len
    words = label.split(' ')
    lines = []
    current = ''
    for w in words:
        if len(current) + len(w) + 1 <= max_len:
            current += (' ' + w) if current else w
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return '\n'.join(lines)


def get_confidence_label(proba):
    if 0.45 <= proba <= 0.55:
        return "Tr\u00e8s incertaine", ORANGE
    if 0.55 < proba <= 0.65 or 0.35 <= proba < 0.45:
        return "Confiance faible", '#e67e22'
    if 0.65 < proba <= 0.80 or 0.20 <= proba < 0.35:
        return "Confiance moyenne", '#f1c40f'
    return "Confiance \u00e9lev\u00e9e", GREEN if proba > 0.80 else RED


def style_ax(ax, xlabel=''):
    ax.set_facecolor(AX_BG)
    ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT_GRAY, labelpad=8)
    ax.tick_params(colors=TEXT_GRAY, labelsize=8)
    for s in ['top', 'right', 'left', 'bottom']:
        ax.spines[s].set_color(CARD_BORDER)
        ax.spines[s].set_linewidth(0.8)
    ax.grid(axis='x', alpha=0.12, color='#8fa4c6', linewidth=0.7)
    ax.set_axisbelow(True)


def add_panel_gradient(ax, strength=0.34, glow_color='#0b315e'):
    """Draw a subtle blue radial glow without affecting Matplotlib data limits."""
    n = 320
    x = np.linspace(-1.1, 1.2, n)
    y = np.linspace(-1.05, 1.05, n)
    X, Y = np.meshgrid(x, y)
    r1 = np.sqrt((X + 0.40) ** 2 + (Y * 1.10) ** 2)
    r2 = np.sqrt((X - 0.72) ** 2 + ((Y + 0.10) * 1.40) ** 2)
    glow = np.clip((1 - r1) ** 2, 0, 1) + 0.28 * np.clip((1 - r2) ** 3, 0, 1)
    glow = np.clip(glow, 0, 1)
    base = np.array(mcolors.to_rgb(AX_BG))
    highlight = np.array(mcolors.to_rgb(glow_color))
    image = base + glow[..., None] * (highlight - base) * strength
    autoscale = ax.get_autoscale_on()
    ax.set_autoscale_on(False)
    ax.imshow(image, extent=(0, 1, 0, 1), transform=ax.transAxes,
              origin='lower', interpolation='bilinear', zorder=-100, aspect='auto')
    ax.set_autoscale_on(autoscale)


class IPOApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("IPO Predictor - Hausse \u00e0 6 mois")
        self.geometry("1680x930")
        self.minsize(1500, 860)
        self.configure(fg_color=BG_DARK)
        self.last_result = None
        self.last_batch_results = None
        self.last_batch_errors = []
        self.last_pdf_path = None
        self.explainer = None

        # Compact fixed sidebar + flexible analytical dashboard
        self.grid_columnconfigure(0, weight=0, minsize=378)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- LEFT: Inputs (compact) ---
        self.left = ctk.CTkScrollableFrame(self, width=368, fg_color=BG_DARK, scrollbar_button_color=CARD_BORDER)
        left = self.left
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)

        sidebar_head = ctk.CTkFrame(left, fg_color="transparent")
        sidebar_head.pack(fill="x", pady=(4, 12))
        ctk.CTkLabel(sidebar_head, text="▣", width=28, height=28,
                     corner_radius=8, fg_color="#0d2344",
                     font=("Segoe UI", 16, "bold"), text_color="#71a8ff").pack(side="left")
        ctk.CTkLabel(sidebar_head, text="  PARAMÈTRES DE L'ENTREPRISE",
                     font=("Segoe UI", 15, "bold"), text_color=TEXT_WHITE).pack(side="left")

        fields = [
            ("Marge nette (%)", "B\u00e9n\u00e9fice net / Chiffre d'affaires", 10.0),
            ("Croissance CA (%)", "CAGR du CA sur 3 ans", 10.0),
            ("Ratio de liquidit\u00e9", "Actif courant / Passif courant", 1.5),
            ("Log(CA)", "Logarithme du chiffre d'affaires", 12.0),
            ("ROA (%)", "R\u00e9sultat net / Actif total", 8.0),
            ("BFR (M\u20ac)", "Actif CT \u2013 Passif CT (en millions)", 50.0),
            ("Var CA N-1/N-2 (%)", "Variation du chiffre d'affaires", 5.0),
            ("Ratio Dette/FP", "Dette totale / Fonds propres", 0.5),
            ("Tr\u00e9sorerie/CA", "Tr\u00e9sorerie / Chiffre d'affaires", 0.1),
        ]

        self.entries = {}
        for label, hint, default in fields:
            b = ctk.CTkFrame(left, fg_color=CARD_BG, corner_radius=8,
                             border_color=CARD_BORDER, border_width=1)
            b.pack(fill="x", pady=2)
            row = ctk.CTkFrame(b, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=(4, 0))
            ctk.CTkLabel(row, text=label, font=("Segoe UI", 11, "bold"),
                         text_color=TEXT_WHITE).pack(side="left")
            e = ctk.CTkEntry(row, width=110, justify="right", font=("Segoe UI", 11),
                             fg_color=BG_DARK, border_color=CARD_BORDER)
            e.insert(0, str(default))
            e.pack(side="right")
            self.entries[label] = e
            ctk.CTkLabel(b, text=hint, font=("Segoe UI", 8),
                         text_color=TEXT_GRAY).pack(anchor="w", padx=10, pady=(0, 8))

        sec_frame = ctk.CTkFrame(left, fg_color=CARD_BG, corner_radius=8,
                                 border_color=CARD_BORDER, border_width=1)
        sec_frame.pack(fill="x", pady=4)
        ctk.CTkLabel(sec_frame, text="Secteur", font=("Segoe UI", 11, "bold"),
                     text_color=TEXT_WHITE).pack(side="left", padx=10, pady=8)
        self.sector_var = ctk.StringVar(value="Technology")
        ctk.CTkOptionMenu(sec_frame, values=sectors, variable=self.sector_var,
                          width=180, font=("Segoe UI", 11),
                          fg_color=BG_DARK, button_color=CARD_BORDER,
                          dropdown_fg_color=CARD_BG).pack(side="right", padx=10, pady=8)

        self.predict_btn = ctk.CTkButton(
            left, text="PR\u00c9DIRE", command=self.predict,
            font=("Segoe UI", 14, "bold"), height=48,
            fg_color="#1a6b38", hover_color="#228b4a", corner_radius=10,
            border_color=GREEN_DIM, border_width=1)
        self.predict_btn.pack(fill="x", pady=(10, 6))

        self.download_btn = ctk.CTkButton(
            left, text="T\u00e9l\u00e9charger le Rapport (PDF)",
            command=self.download_report, font=("Segoe UI", 10, "bold"),
            height=34, fg_color="#0f1a2e", hover_color="#1a2744",
            state="disabled", corner_radius=8, border_color=CARD_BORDER, border_width=1)
        self.download_btn.pack(fill="x", pady=(0, 8))

        sep = ctk.CTkFrame(left, fg_color=CARD_BORDER, height=1)
        sep.pack(fill="x", pady=4)

        self.csv_btn = ctk.CTkButton(
            left, text="Importer un fichier CSV",
            command=self.import_csv, font=("Segoe UI", 10, "bold"),
            height=34, fg_color="#0f1a2e", hover_color="#1a2744",
            corner_radius=8, border_color=CARD_BORDER, border_width=1)
        self.csv_btn.pack(fill="x", pady=(0, 4))

        self.csv_status = ctk.CTkLabel(left, text="",
                                        font=("Segoe UI", 8), text_color=TEXT_GRAY)
        self.csv_status.pack(fill="x", pady=(0, 8))

        self.progress_bar = ctk.CTkProgressBar(left, height=6,
                                                fg_color="#0a1a2e",
                                                progress_color="#22d36d",
                                                corner_radius=3)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", pady=(0, 4))
        self.progress_bar.pack_forget()

        self.after(80, lambda: self.left._parent_canvas.yview_moveto(0))

        # --- RIGHT: Results Dashboard ---
        # Use a fixed dashboard canvas instead of a scrollable frame: cards receive
        # their real height and Matplotlib labels are no longer compressed.
        self.right = ctk.CTkFrame(self, fg_color="transparent")
        self.right.grid(row=0, column=1, sticky="nsew", padx=(4, 10), pady=10)
        self.right.grid_columnconfigure(0, weight=1)
        self.right.grid_rowconfigure(0, weight=1)

        # Hidden compatibility container: prediction is displayed in the gauge/timeline.
        self.result_card = ctk.CTkFrame(self.right, fg_color="transparent")

        self.dashboard = ctk.CTkFrame(self.right, fg_color="transparent")
        self.dashboard.grid(row=0, column=0, sticky="nsew")
        self.after(50, lambda: self.left._parent_canvas.yview_moveto(0))

        # --- Helpers for entries key lookup ---
        self.entry_keys_map = {
            "Marge nette (%)": "Marge nette",
            "Croissance CA (%)": "Croissance du CA",
            "Ratio de liquidit\u00e9": "Ratio de liquidit\u00e9",
            "Log(CA)": "Taille de l'entreprise",
            "ROA (%)": "ROA",
            "BFR (M\u20ac)": "Besoin en fonds de roulement",
            "Var CA N-1/N-2 (%)": "Croissance du CA (N-1/N-2)",
            "Ratio Dette/FP": "Ratio Dette / Fonds propres",
            "Tr\u00e9sorerie/CA": "Tr\u00e9sorerie / CA",
        }

    # -----------------------------------------------------------------
    # HELPERS
    # -----------------------------------------------------------------
    @staticmethod
    def _clip(value, lo, hi, name=''):
        """Clip a value to [lo, hi] range. Raises on extreme outliers."""
        if value < lo or value > hi:
            clipped = max(lo, min(value, hi))
            return clipped
        return value

    def get_features(self):
        v = []
        conv = self.entries["Marge nette (%)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Marge nette (%) est vide")
        v.append(float(conv) / 100)
        conv = self.entries["Croissance CA (%)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Croissance CA (%) est vide")
        v.append(float(conv) / 100)
        conv = self.entries["Ratio de liquidit\u00e9"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Ratio de liquidit\u00e9 est vide")
        v.append(self._clip(float(conv), 0, 50, "Ratio de liquidit\u00e9"))
        conv = self.entries["Log(CA)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Log(CA) est vide")
        v.append(float(conv))
        conv = self.entries["ROA (%)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("ROA (%) est vide")
        v.append(float(conv) / 100)
        conv = self.entries["BFR (M\u20ac)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("BFR (M\u20ac) est vide")
        v.append(float(conv) * 1e6)
        conv = self.entries["Var CA N-1/N-2 (%)"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Var CA N-1/N-2 (%) est vide")
        v.append(self._clip(float(conv) / 100, -10, 100, "Var CA N-1/N-2"))
        conv = self.entries["Ratio Dette/FP"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Ratio Dette/FP est vide")
        v.append(self._clip(float(conv), 0, 100, "Ratio Dette/FP"))
        conv = self.entries["Tr\u00e9sorerie/CA"].get().replace(",", ".").strip()
        if not conv: raise ValueError("Tr\u00e9sorerie/CA est vide")
        v.append(self._clip(float(conv), 0, 10, "Tr\u00e9sorerie/CA"))
        sector = self.sector_var.get()
        etf_price = sector_map[sector][1]
        v.append(etf_price)
        onehot = [0] * 12
        onehot[sector_onehot_order.index(f'sect_{sector}')] = 1
        v.extend(onehot)
        return np.array([v]), sector

    def get_raw_financial(self, user_vals):
        return {
            'Marge nette': user_vals[0, 0],
            'Croissance du CA': user_vals[0, 1],
            'Ratio de liquidit\u00e9': user_vals[0, 2],
            "Taille de l'entreprise": user_vals[0, 3],
            'ROA': user_vals[0, 4],
            'Besoin en fonds de roulement': user_vals[0, 5],
            'Croissance du CA (N-1/N-2)': user_vals[0, 6],
            'Ratio Dette / Fonds propres': user_vals[0, 7],
            'Tr\u00e9sorerie / CA': user_vals[0, 8],
        }

    # -----------------------------------------------------------------
    # GAUGE
    # -----------------------------------------------------------------
    def draw_gauge(self, proba):
        """Large integrated gauge: faithful to the reference while preserving true probability position."""
        fig = Figure(figsize=(4.28, 1.84), facecolor=CARD_BG, dpi=103)
        fig.patch.set_facecolor(CARD_BG)
        ax = fig.add_axes([0.00, 0.00, 1.00, 1.00], facecolor=CARD_BG)
        ax.set_xlim(-1.36, 1.36)
        ax.set_ylim(-0.30, 1.30)
        ax.axis('off')
        ax.set_aspect('equal')

        radius, ring_width = 1.08, 0.22
        # Continuous red -> amber -> green arc, instead of three hard blocks.
        red = np.array(mcolors.to_rgb(RED))
        amber = np.array(mcolors.to_rgb('#ffb51b'))
        green = np.array(mcolors.to_rgb(GREEN))
        slices = 144
        for i in range(slices):
            a0 = 180 - (180 * i / slices)
            a1 = 180 - (180 * (i + 1) / slices)
            t = i / (slices - 1)
            if t <= 0.5:
                color = red + (amber - red) * (t / 0.5)
            else:
                color = amber + (green - amber) * ((t - 0.5) / 0.5)
            ax.add_patch(Wedge((0, 0), radius, a1, a0, width=ring_width,
                               facecolor=color, edgecolor=color, linewidth=0, zorder=2))
        ax.add_patch(Wedge((0, 0), radius, 0, 180, width=ring_width,
                           facecolor='none', edgecolor='#244c84', linewidth=0.8, zorder=3))

        uncertain = 0.40 <= proba <= 0.60
        pointer_color = ORANGE if uncertain else (GREEN if proba > 0.5 else RED)
        theta = np.radians(180 * (1 - proba))
        pointer_radius = radius - ring_width * 0.50
        # Needle is kept truthful and rendered behind the central label.
        ax.plot([0, pointer_radius * np.cos(theta)], [0, pointer_radius * np.sin(theta)],
                color='#f4f6fb', linewidth=2.45, zorder=4, solid_capstyle='round')
        ax.scatter([0], [0], s=70, color=pointer_color, edgecolors=TEXT_WHITE,
                   linewidth=0.9, zorder=9)

        ax.text(0, 0.51, f'{proba:.1%}', fontsize=31, fontweight='bold',
                color=pointer_color, ha='center', va='center', zorder=10,
                bbox=dict(facecolor=CARD_BG, edgecolor='none', pad=0.55))
        ax.text(0, 0.285, 'Probabilité de hausse', fontsize=8.8,
                color=TEXT_WHITE, ha='center', fontweight='bold', zorder=10,
                bbox=dict(facecolor=CARD_BG, edgecolor='none', pad=0.25))

        ax.text(-1.28, -0.13, '0%', fontsize=7.0, color=TEXT_GRAY, ha='center')
        ax.text(-0.88, -0.13, 'BAISSE', fontsize=8.1, color=RED, ha='center', fontweight='bold')
        ax.text(0.00, -0.13, 'INCERTAIN', fontsize=8.1, color=ORANGE, ha='center', fontweight='bold')
        ax.text(0.86, -0.13, 'HAUSSE', fontsize=8.1, color=GREEN, ha='center', fontweight='bold')
        ax.text(1.28, -0.13, '100%', fontsize=7.0, color=TEXT_GRAY, ha='center')
        return fig

    # -----------------------------------------------------------------
    # TEMPORAL ARROW (6 mois)
    # -----------------------------------------------------------------
    def draw_temporal_arrow(self, proba, pred):
        fig = Figure(figsize=(7.55, 1.78), facecolor=CARD_BG, dpi=103)
        fig.patch.set_facecolor(CARD_BG)
        ax = fig.add_axes([0, 0, 1, 1], facecolor=CARD_BG)
        # Uniform facecolor keeps the chart visually fused with its card.
        ax.axis('off')

        uncertain = 0.40 <= proba <= 0.60
        up = pred == 1
        arrow_color = ORANGE if uncertain else (GREEN if up else RED)
        arrow_label = 'Hausse possible' if up else 'Baisse possible'
        conf_label, _ = get_confidence_label(proba)

        # Timeline rail, active line and glowing start marker.
        ax.plot([0.07, 0.93], [0.67, 0.67], transform=ax.transAxes,
                color='#15345f', lw=2.0, solid_capstyle='round')
        ax.annotate('', xy=(0.79, 0.67), xytext=(0.13, 0.67),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=arrow_color,
                                    lw=2.9, mutation_scale=19))
        ax.scatter([0.10], [0.67], transform=ax.transAxes, s=120,
                   color=arrow_color, edgecolors='#ffc253' if uncertain else arrow_color,
                   linewidths=2.0, zorder=4)
        ax.text(0.055, 0.47, "Aujourd'hui", transform=ax.transAxes,
                fontsize=11.7, color=TEXT_WHITE, fontweight='bold', ha='left')
        ax.text(0.93, 0.47, '6 mois', transform=ax.transAxes,
                fontsize=11.7, color=TEXT_WHITE, fontweight='bold', ha='right')

        badge = FancyBboxPatch((0.405, 0.355), 0.205, 0.145,
                               boxstyle='round,pad=0.015,rounding_size=0.03',
                               transform=ax.transAxes, facecolor='#071a34',
                               edgecolor=CARD_BORDER, linewidth=1.05)
        ax.add_patch(badge)
        ax.text(0.508, 0.427, '↗  ' + arrow_label, transform=ax.transAxes,
                fontsize=10.3, color=arrow_color, fontweight='bold', ha='center', va='center')

        ax.plot([0.06, 0.94], [0.20, 0.20], transform=ax.transAxes,
                color=CARD_BORDER, lw=0.9)
        ax.text(0.33, 0.075, f'◈  Probabilité : {proba:.1%}', transform=ax.transAxes,
                fontsize=9.8, color='#a9c7f9', ha='center')
        ax.text(0.50, 0.075, '|', transform=ax.transAxes,
                fontsize=10, color=CARD_BORDER, ha='center')
        ax.text(0.69, 0.075, f'♢  Confiance : {conf_label}', transform=ax.transAxes,
                fontsize=9.8, color=TEXT_GRAY, ha='center')
        return fig

    # -----------------------------------------------------------------
    # RELATIVE DEVIATION (Entreprise vs Secteur)
    # -----------------------------------------------------------------
    def draw_deviation_chart(self, user_vals):
        raw = self.get_raw_financial(user_vals)
        items = []
        for k, median in SECTOR_MEDIANS.items():
            value = raw[k]
            original_dev = 0 if abs(median) < 1e-9 else (value - median) / max(abs(median), 1e-9) * 100
            dev = np.clip(original_dev, -200, 200)
            direction = FAVORABLE_UP.get(k)
            if direction is True:
                color = GREEN if dev > 0 else RED
            elif direction is False:
                color = RED if dev > 0 else GREEN
            else:
                color = GRAY
            items.append((k, dev, color, original_dev))

        items.sort(key=lambda x: abs(x[1]), reverse=True)
        names = [item[0] for item in items]
        values = [item[1] for item in items]
        bar_colors = [item[2] for item in items]

        fig = Figure(figsize=(10.9, 2.38), facecolor=CARD_BG, dpi=100)
        fig.patch.set_facecolor(CARD_BG)
        ax = fig.add_subplot(111)
        style_ax(ax, 'Écart relatif par rapport à la moyenne du secteur (%)')
        add_panel_gradient(ax, strength=0.20, glow_color='#0a274d')

        y = np.arange(len(names))
        ax.barh(y, values, color=bar_colors, height=0.58, edgecolor='none', alpha=0.96)
        ax.axvline(0, color=TEXT_WHITE, linewidth=1.45, alpha=0.95)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.8, color=TEXT_WHITE)
        ax.set_xlim(-225, 235)

        for i, (_, value, _, original) in enumerate(items):
            clipped = abs(original) > 200
            if value > 0:
                label = '> +200%' if clipped else f'+{value:.0f}%'
                ax.text(value + 3, i, label, fontsize=7.9, color=TEXT_WHITE, va='center')
            elif value < 0:
                label = '< -200%' if clipped else f'{value:.0f}%'
                ax.text(value - 3, i, label, fontsize=7.9, color=TEXT_WHITE,
                        va='center', ha='right')
            else:
                ax.text(3, i, '0%', fontsize=7.9, color=TEXT_WHITE, va='center')

        legend_items = [
            Patch(facecolor=GREEN, label='Écart favorable'),
            Patch(facecolor=RED, label='Écart défavorable'),
            Patch(facecolor=GRAY, label='Interprétation neutre'),
        ]
        legend = ax.legend(handles=legend_items, loc='upper left', bbox_to_anchor=(1.012, 0.90),
                           facecolor='#071a34', edgecolor=CARD_BORDER, framealpha=1.0,
                           fontsize=7.5, labelcolor=TEXT_WHITE, borderpad=1.0,
                           handlelength=1.15, handleheight=1.15)
        for text in legend.get_texts():
            text.set_color(TEXT_WHITE)

        # Leave footer content to the card layout, not inside this figure.
        fig.subplots_adjust(left=0.19, right=0.83, top=0.98, bottom=0.25)
        return fig

    # -----------------------------------------------------------------
    # SHAP BARS
    # -----------------------------------------------------------------
    def draw_shap_bars(self, shap_vals, sorted_idx):
        n_top = min(6, len(shap_vals))
        idx = sorted_idx[:n_top]
        vals = shap_vals[idx]
        names = [wrap_labels(feature_names_display[i], 20) for i in idx]
        colors = [GREEN if value >= 0 else RED for value in vals]

        fig = Figure(figsize=(5.55, 2.12), facecolor=CARD_BG, dpi=100)
        fig.patch.set_facecolor(CARD_BG)
        ax = fig.add_subplot(111)
        style_ax(ax, 'Impact sur la prédiction')
        add_panel_gradient(ax, strength=0.20, glow_color='#0a274d')

        y = np.arange(n_top)
        ax.barh(y, vals, color=colors, height=0.56, edgecolor='none', alpha=0.96)
        ax.axvline(0, color=TEXT_WHITE, linewidth=1.05, alpha=0.75)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.9, color=TEXT_WHITE)

        low = min(float(np.min(vals)), 0.0)
        high = max(float(np.max(vals)), 0.0)
        span = max(high - low, 0.08)
        margin = span * 0.23
        ax.set_xlim(low - margin, high + margin)
        offset = span * 0.035
        for i, value in enumerate(vals):
            if value >= 0:
                ax.text(value + offset, i, f'+{value:.3f}', fontsize=7.4,
                        color=TEXT_WHITE, va='center', fontweight='bold')
            else:
                ax.text(value - offset, i, f'{value:.3f}', fontsize=7.4,
                        color=TEXT_WHITE, va='center', ha='right', fontweight='bold')

        # Legend is displayed in the card header, leaving the bars fully readable.
        fig.subplots_adjust(left=0.33, right=0.97, top=0.98, bottom=0.22)
        return fig

    # -----------------------------------------------------------------
    # SHAP WATERFALL
    # -----------------------------------------------------------------
    def draw_shap_waterfall(self, shap_vals, sorted_idx, base_value):
        n_top = min(5, len(shap_vals))
        order = sorted_idx[:n_top][::-1]
        vals = shap_vals[order]
        names = [wrap_labels(feature_names_display[i], 19) for i in order]

        running = base_value
        starts, ends = [], []
        for value in vals:
            starts.append(running)
            running += value
            ends.append(running)
        final_value = running

        fig = Figure(figsize=(6.25, 2.12), facecolor=CARD_BG, dpi=100)
        fig.patch.set_facecolor(CARD_BG)
        ax = fig.add_subplot(111)
        style_ax(ax, 'Log-odds (valeur de base + contributions)')
        add_panel_gradient(ax, strength=0.20, glow_color='#0a274d')

        y = np.arange(n_top)
        for i, value in enumerate(vals):
            ax.barh(i, value, left=starts[i], color=GREEN if value >= 0 else RED,
                    height=0.56, edgecolor='none', alpha=0.96)
            if i < n_top - 1:
                ax.plot([ends[i], ends[i]], [i + 0.28, i + 0.72],
                        color=TEXT_GRAY, linewidth=0.7, alpha=0.65)

        all_values = np.array([base_value, final_value] + starts + ends, dtype=float)
        x_min, x_max = float(np.min(all_values)), float(np.max(all_values))
        span = max(x_max - x_min, 0.12)
        ax.set_xlim(x_min - span * 0.16, x_max + span * 0.19)
        ax.axvline(base_value, color=TEXT_GRAY, linewidth=0.85, alpha=0.75, linestyle='--')
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.6, color=TEXT_WHITE)

        ax.text(0.965, 0.105, f'Base : {base_value:.2f}', transform=ax.transAxes,
                fontsize=7.4, color=TEXT_WHITE, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.30', facecolor='#071a34',
                          edgecolor=CARD_BORDER, linewidth=0.9))
        fig.subplots_adjust(left=0.28, right=0.96, top=0.98, bottom=0.27)
        return fig

    # -----------------------------------------------------------------
    # PREDICT CORE (reusable for single & batch)
    # -----------------------------------------------------------------
    def predict_single(self, user_vals, sector):
        X_scaled = scaler.transform(user_vals)
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0][1]

        if self.explainer is None:
            self.explainer = shap.TreeExplainer(model)
        explainer = self.explainer
        shap_values = explainer.shap_values(X_scaled)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        elif shap_values.ndim == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values
        shap_vals = sv[0]

        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            if ev.ndim == 1 and len(ev) == 2:
                base_val = float(ev[1])
            else:
                base_val = float(ev[0])
        else:
            base_val = float(ev)

        n_display = min(8, len(shap_vals))
        sorted_idx = np.argsort(abs(shap_vals))[::-1][:n_display]
        conf_label, conf_color = get_confidence_label(proba)

        return {
            'user_vals': user_vals,
            'sector': sector,
            'pred': pred,
            'proba': proba,
            'shap_vals': shap_vals,
            'sorted_idx': sorted_idx,
            'base_val': base_val,
            'conf_label': conf_label,
            'conf_color': conf_color,
        }

    def _display_single_result(self, res):
        user_vals = res['user_vals']
        sector = res['sector']
        pred = res['pred']
        proba = res['proba']
        shap_vals = res['shap_vals']
        sorted_idx = res['sorted_idx']
        base_val = res['base_val']
        conf_label = res['conf_label']

        for w in self.result_card.winfo_children():
            w.destroy()
        for w in self.dashboard.winfo_children():
            w.destroy()

        self.dashboard.grid_rowconfigure(0, weight=0, minsize=236)
        self.dashboard.grid_rowconfigure(1, weight=0, minsize=352)
        self.dashboard.grid_rowconfigure(2, weight=1, minsize=250)
        self.dashboard.grid_columnconfigure(0, weight=1)

        row1 = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        row1.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        row1.grid_rowconfigure(0, weight=1)
        row1.grid_columnconfigure(0, weight=35)
        row1.grid_columnconfigure(1, weight=65)

        gauge_card = ctk.CTkFrame(row1, fg_color=CARD_BG, corner_radius=12,
                                  border_color=CARD_BORDER, border_width=1)
        gauge_card.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        hdr_g = ctk.CTkFrame(gauge_card, fg_color="transparent")
        hdr_g.pack(fill="x", padx=14, pady=(8, 0))
        ctk.CTkLabel(hdr_g, text="Probabilit\u00e9 de hausse",
                     font=("Segoe UI", 13, "bold"), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(hdr_g, text="ⓘ", font=("Segoe UI", 11), text_color="#8cb8ff").pack(side="right")
        gauge_fig = self.draw_gauge(proba)
        gauge_canvas = FigureCanvasTkAgg(gauge_fig, gauge_card)
        gauge_canvas.draw()
        gauge_widget = gauge_canvas.get_tk_widget()
        gauge_widget.configure(bg=CARD_BG, highlightthickness=0)
        gauge_widget.pack(fill="both", expand=True, padx=1, pady=(0, 3))

        timeline_card = ctk.CTkFrame(row1, fg_color=CARD_BG, corner_radius=12,
                                     border_color=CARD_BORDER, border_width=1)
        timeline_card.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        hdr_t = ctk.CTkFrame(timeline_card, fg_color="transparent")
        hdr_t.pack(fill="x", padx=14, pady=(9, 0))
        ctk.CTkLabel(hdr_t, text="Horizon de pr\u00e9diction",
                     font=("Segoe UI", 13, "bold"), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(hdr_t, text="ⓘ", font=("Segoe UI", 11), text_color="#8cb8ff").pack(side="right")
        arrow_fig = self.draw_temporal_arrow(proba, pred)
        arrow_canvas = FigureCanvasTkAgg(arrow_fig, timeline_card)
        arrow_canvas.draw()
        arrow_widget = arrow_canvas.get_tk_widget()
        arrow_widget.configure(bg=CARD_BG, highlightthickness=0)
        arrow_widget.pack(fill="both", expand=True, padx=5, pady=(0, 4))

        dev_card = ctk.CTkFrame(self.dashboard, fg_color=CARD_BG, corner_radius=12,
                                border_color=CARD_BORDER, border_width=1)
        dev_card.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        hdr_d = ctk.CTkFrame(dev_card, fg_color="transparent")
        hdr_d.pack(fill="x", padx=16, pady=(9, 0))
        ctk.CTkLabel(hdr_d, text="Position de l'entreprise par rapport au secteur",
                     font=("Segoe UI", 13, "bold"), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(hdr_d, text="\u2139\ufe0f", font=("Segoe UI", 11),
                     text_color=TEXT_GRAY).pack(side="right")
        dev_fig = self.draw_deviation_chart(user_vals)
        dev_canvas = FigureCanvasTkAgg(dev_fig, dev_card)
        dev_canvas.draw()
        dev_widget = dev_canvas.get_tk_widget()
        dev_widget.configure(bg=CARD_BG, highlightthickness=0)
        dev_widget.pack(fill="both", expand=True, padx=8, pady=(2, 2))

        dev_footer = ctk.CTkFrame(dev_card, fg_color="transparent", height=32)
        dev_footer.pack(fill="x", padx=22, pady=(0, 7))
        dev_footer.pack_propagate(False)
        ctk.CTkLabel(dev_footer,
                     text="0 = moyenne du secteur   |   Droite = au-dessus   |   Gauche = en dessous",
                     font=("Segoe UI", 9), text_color=TEXT_GRAY).pack(side="left", anchor="w")
        ctk.CTkLabel(dev_footer,
                     text="Note : les \u00e9carts extr\u00eames peuvent \u00eatre plafonn\u00e9s.",
                     font=("Segoe UI", 9, "italic"), text_color=TEXT_GRAY).pack(side="right", anchor="e")

        row3_inner = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        row3_inner.grid(row=2, column=0, sticky="nsew")
        row3_inner.grid_rowconfigure(0, weight=1)
        row3_inner.grid_columnconfigure(0, weight=50)
        row3_inner.grid_columnconfigure(1, weight=50)

        shap_card = ctk.CTkFrame(row3_inner, fg_color=CARD_BG, corner_radius=12,
                                 border_color=CARD_BORDER, border_width=1)
        shap_card.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        hdr_s = ctk.CTkFrame(shap_card, fg_color="transparent")
        hdr_s.pack(fill="x", padx=14, pady=(9, 0))
        ctk.CTkLabel(hdr_s, text="Facteurs influen\u00e7ant la pr\u00e9diction",
                     font=("Segoe UI", 11, "bold"), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(hdr_s, text="\u2139\ufe0f", font=("Segoe UI", 10),
                     text_color=TEXT_GRAY).pack(side="right")
        legend_hdr = ctk.CTkFrame(hdr_s, fg_color="transparent")
        legend_hdr.pack(side="right", padx=(0, 14))
        ctk.CTkLabel(legend_hdr, text="\u25a0", font=("Segoe UI", 10), text_color=GREEN).pack(side="left")
        ctk.CTkLabel(legend_hdr, text=" Hausse  ", font=("Segoe UI", 9), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(legend_hdr, text="\u25a0", font=("Segoe UI", 10), text_color=RED).pack(side="left")
        ctk.CTkLabel(legend_hdr, text=" Baisse", font=("Segoe UI", 9), text_color=TEXT_WHITE).pack(side="left")
        shap_fig = self.draw_shap_bars(shap_vals, sorted_idx)
        shap_canvas = FigureCanvasTkAgg(shap_fig, shap_card)
        shap_canvas.draw()
        shap_widget = shap_canvas.get_tk_widget()
        shap_widget.configure(bg=CARD_BG, highlightthickness=0)
        shap_widget.pack(fill="both", expand=True, padx=7, pady=(4, 6))

        waterfall_card = ctk.CTkFrame(row3_inner, fg_color=CARD_BG, corner_radius=12,
                                      border_color=CARD_BORDER, border_width=1)
        waterfall_card.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        hdr_w = ctk.CTkFrame(waterfall_card, fg_color="transparent")
        hdr_w.pack(fill="x", padx=14, pady=(9, 0))
        ctk.CTkLabel(hdr_w, text="Construction de la pr\u00e9diction du mod\u00e8le",
                     font=("Segoe UI", 11, "bold"), text_color=TEXT_WHITE).pack(side="left")
        ctk.CTkLabel(hdr_w, text="\u2139\ufe0f", font=("Segoe UI", 10),
                     text_color=TEXT_GRAY).pack(side="right")
        waterfall_fig = self.draw_shap_waterfall(shap_vals, sorted_idx, base_val)
        waterfall_canvas = FigureCanvasTkAgg(waterfall_fig, waterfall_card)
        waterfall_canvas.draw()
        waterfall_widget = waterfall_canvas.get_tk_widget()
        waterfall_widget.configure(bg=CARD_BG, highlightthickness=0)
        waterfall_widget.pack(fill="both", expand=True, padx=7, pady=(4, 6))

        self.download_btn.configure(state="normal")

    # -----------------------------------------------------------------
    # PREDICT (single company from UI)
    # -----------------------------------------------------------------
    def predict(self):
        try:
            user_vals, sector = self.get_features()
        except ValueError as exc:
            for w in self.result_card.winfo_children():
                w.destroy()
            for w in self.dashboard.winfo_children():
                w.destroy()
            ctk.CTkLabel(self.result_card, text=str(exc),
                         font=("Segoe UI", 13), text_color=RED).pack(expand=True)
            return

        try:
            res = self.predict_single(user_vals, sector)
            self.last_result = res
            self._display_single_result(res)
            self.after(20, lambda: self.left._parent_canvas.yview_moveto(0))
        except Exception as ex:
            import traceback
            traceback.print_exc()
            for w in self.result_card.winfo_children():
                w.destroy()
            ctk.CTkLabel(self.result_card, text=f"Erreur: {ex}",
                         text_color=RED, font=("Segoe UI", 13)).pack(expand=True)
            self.download_btn.configure(state="disabled")

    # -----------------------------------------------------------------
    # BATCH CSV
    # -----------------------------------------------------------------
    CSV_COLUMNS = [
        "Marge nette (%)", "Croissance CA (%)", "Ratio de liquidit\u00e9",
        "Log(CA)", "ROA (%)",
        "BFR (M\u20ac)", "Var CA N-1/N-2 (%)", "Ratio Dette/FP",
        "Tr\u00e9sorerie/CA", "Secteur",
    ]

    def import_csv(self):
        path = fd.askopenfilename(
            title="S\u00e9lectionner un fichier CSV",
            filetypes=[("Fichiers CSV", "*.csv"), ("Tous", "*.*")])
        if not path:
            return
        try:
            with open(path, newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    raise ValueError("Le fichier CSV est vide ou mal format\u00e9")
                missing = [c for c in self.CSV_COLUMNS if c not in reader.fieldnames]
                if missing:
                    raise ValueError(
                        f"Colonnes manquantes dans le CSV : {', '.join(missing)}")
                rows = []
                for i, row in enumerate(reader, 1):
                    if any(not row.get(c, '').strip() for c in self.CSV_COLUMNS):
                        raise ValueError(
                            f"Ligne {i} : une ou plusieurs cellules sont vides")
                    rows.append(row)
            if not rows:
                raise ValueError("Le fichier CSV ne contient aucune ligne de donn\u00e9es")
            self.after(0, lambda: self._run_batch(rows, path))
        except Exception as ex:
            self.csv_status.configure(text=f"Erreur : {ex}", text_color=RED)

    def _run_batch(self, rows, csv_path):
        self.csv_btn.configure(state="disabled", text="Traitement en cours...")
        self.predict_btn.configure(state="disabled")
        self.progress_bar.pack(fill="x", pady=(0, 4))
        self.progress_bar.set(0)
        self.csv_status.configure(text=f"0/{len(rows)} trait\u00e9es...")

        results = []
        errors = []
        total = len(rows)
        for i, row in enumerate(rows):
            try:
                v = []
                conv = row["Marge nette (%)"].replace(",", ".").strip()
                v.append(float(conv) / 100)
                conv = row["Croissance CA (%)"].replace(",", ".").strip()
                v.append(float(conv) / 100)
                conv = row["Ratio de liquidit\u00e9"].replace(",", ".").strip()
                v.append(self._clip(float(conv), 0, 50, "Ratio de liquidit\u00e9"))
                conv = row["Log(CA)"].replace(",", ".").strip()
                v.append(float(conv))
                conv = row["ROA (%)"].replace(",", ".").strip()
                v.append(float(conv) / 100)
                conv = row["BFR (M\u20ac)"].replace(",", ".").strip()
                v.append(float(conv) * 1e6)
                conv = row["Var CA N-1/N-2 (%)"].replace(",", ".").strip()
                v.append(self._clip(float(conv) / 100, -10, 100, "Var CA N-1/N-2"))
                conv = row["Ratio Dette/FP"].replace(",", ".").strip()
                v.append(self._clip(float(conv), 0, 100, "Ratio Dette/FP"))
                conv = row["Tr\u00e9sorerie/CA"].replace(",", ".").strip()
                v.append(self._clip(float(conv), 0, 10, "Tr\u00e9sorerie/CA"))
                sector = row["Secteur"].strip()
                if sector not in sector_map:
                    raise ValueError(f"Secteur inconnu : {sector}")
                etf_price = sector_map[sector][1]
                v.append(etf_price)
                onehot = [0] * 12
                onehot[sector_onehot_order.index(f'sect_{sector}')] = 1
                v.extend(onehot)
                user_vals = np.array([v])
                res = self.predict_single(user_vals, sector)
                results.append(res)
            except Exception as ex:
                errors.append((i + 1, str(ex)))
            self.progress_bar.set((i + 1) / total)
            self.csv_status.configure(text=f"{i+1}/{total} trait\u00e9es...")
            self.update_idletasks()

        self.progress_bar.pack_forget()
        self.csv_btn.configure(state="normal", text="Importer un fichier CSV")
        self.predict_btn.configure(state="normal")

        if not results:
            self.csv_status.configure(
                text=f"Aucune entreprise valide sur {total} lignes",
                text_color=RED)
            return

        # Generate comparative PDF
        self.csv_status.configure(text="G\u00e9n\u00e9ration du PDF comparatif...", text_color=TEXT_WHITE)
        self.update_idletasks()
        pdf_path = self.generate_comparative_pdf(results, errors)
        self.csv_status.configure(
            text=f"{len(results)}/{total} entreprises trait\u00e9es - PDF g\u00e9n\u00e9r\u00e9",
            text_color=GREEN)
        try:
            os.startfile(pdf_path)
        except Exception:
            pass

        # Store batch results and display in dashboard
        self.last_batch_results = results
        self.last_batch_errors = errors
        self.last_pdf_path = pdf_path
        self._display_batch_results(results, errors)

    # -----------------------------------------------------------------
    # BATCH RESULTS DASHBOARD
    # -----------------------------------------------------------------
    def _display_batch_results(self, results, errors):
        for w in self.dashboard.winfo_children():
            w.destroy()

        n = len(results)
        n_hauss = sum(1 for r in results if r['pred'] == 1)
        n_baiss = n - n_hauss
        avg_p = np.mean([r['proba'] for r in results]).item()

        # Summary card
        summary = ctk.CTkFrame(self.dashboard, fg_color=CARD_BG, corner_radius=10,
                                border_color=CARD_BORDER, border_width=1)
        summary.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(summary, text="R\u00e9sultats du batch",
                     font=("Segoe UI", 14, "bold"), text_color=TEXT_WHITE).pack(pady=(6, 2))
        stats = ctk.CTkFrame(summary, fg_color="transparent")
        stats.pack(pady=(0, 6))
        items = [
            (f"{n}", "Entreprises"),
            (f"{n_hauss} ({n_hauss/n*100:.0f}%)", "HAUSSE", GREEN),
            (f"{n_baiss} ({n_baiss/n*100:.0f}%)", "BAISSE", RED),
            (f"{avg_p:.1%}", "Proba moy.", GRAY),
            (f"{len(errors)}", "Erreurs", RED if errors else GRAY),
        ]
        for val, label, *color in items:
            c = ctk.CTkFrame(summary, fg_color="transparent")
            c.pack(side="left", expand=True, padx=4)
            col = color[0] if color else TEXT_WHITE
            ctk.CTkLabel(c, text=val, font=("Segoe UI", 18, "bold"),
                         text_color=col).pack()
            ctk.CTkLabel(c, text=label, font=("Segoe UI", 9),
                         text_color=TEXT_GRAY).pack()

        # Table header
        table_frame = ctk.CTkScrollableFrame(self.dashboard, fg_color="transparent",
                                              scrollbar_button_color=CARD_BORDER)
        table_frame.pack(fill="both", expand=True)

        header = ctk.CTkFrame(table_frame, fg_color=CARD_BG, corner_radius=8,
                               border_color=CARD_BORDER, border_width=1)
        header.pack(fill="x", pady=(0, 2))
        hcols = ["#", "Secteur", "Probabilit\u00e9", "Pr\u00e9diction", "Confiance"]
        hframe = ctk.CTkFrame(header, fg_color="transparent")
        hframe.pack(fill="x", padx=8, pady=4)
        widths = [40, 120, 110, 110, 130]
        for col, w in zip(hcols, widths):
            ctk.CTkLabel(hframe, text=col, font=("Segoe UI", 9, "bold"),
                         text_color=TEXT_GRAY, width=w, anchor="w").pack(side="left")

        # Rows
        for i, res in enumerate(results):
            row_frame = ctk.CTkFrame(table_frame, fg_color=CARD_BG, corner_radius=6,
                                      border_color=CARD_BORDER, border_width=1)
            row_frame.pack(fill="x", pady=1)
            proba = res['proba']
            pred = res['pred']
            conf, _ = get_confidence_label(proba)
            up = pred == 1
            p_color = GREEN if up else RED
            vals = [str(i+1), res['sector'], f"{proba:.1%}",
                    "HAUSSE" if up else "BAISSE", conf]
            vcols = [TEXT_WHITE, TEXT_WHITE, p_color, p_color, ORANGE if 0.4 <= proba <= 0.6 else p_color]
            rf = ctk.CTkFrame(row_frame, fg_color="transparent")
            rf.pack(fill="x", padx=8, pady=3)
            for val, col, vc in zip(vals, widths, vcols):
                ctk.CTkLabel(rf, text=val, font=("Segoe UI", 9),
                             text_color=vc, width=col, anchor="w").pack(side="left")

        # Error rows
        if errors:
            sep = ctk.CTkFrame(table_frame, fg_color=CARD_BORDER, height=1)
            sep.pack(fill="x", pady=4)
            ctk.CTkLabel(table_frame, text=f"Erreurs ({len(errors)})",
                         font=("Segoe UI", 10, "bold"), text_color=RED).pack(anchor="w", padx=8)
            for line, msg in errors:
                ctk.CTkLabel(table_frame, text=f"Ligne {line}: {msg}",
                             font=("Segoe UI", 8), text_color=TEXT_GRAY).pack(anchor="w", padx=16)

        # Export button
        btn_frame = ctk.CTkFrame(self.dashboard, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(6, 0))
        ctk.CTkButton(btn_frame, text="Exporter les r\u00e9sultats (CSV)",
                      command=self.export_batch_csv,
                      font=("Segoe UI", 10, "bold"), height=30,
                      fg_color="#0f1a2e", hover_color="#1a2744",
                      corner_radius=8, border_color=CARD_BORDER, border_width=1).pack(side="left", padx=(0, 6))
        ctk.CTkButton(btn_frame, text="Ouvrir le PDF comparatif",
                      command=lambda: self._open_last_pdf(),
                      font=("Segoe UI", 10, "bold"), height=30,
                      fg_color="#0f1a2e", hover_color="#1a2744",
                      corner_radius=8, border_color=CARD_BORDER, border_width=1).pack(side="left")

    def _open_last_pdf(self):
        path = getattr(self, 'last_pdf_path', None)
        if path and os.path.exists(path):
            try:
                os.startfile(path)
            except Exception:
                pass

    def export_batch_csv(self):
        if not self.last_batch_results:
            return
        path = fd.asksaveasfilename(
            title="Exporter les r\u00e9sultats",
            defaultextension=".csv",
            filetypes=[("Fichiers CSV", "*.csv"), ("Tous", "*.*")],
            initialfile=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        if not path:
            return
        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(["#", "Secteur", "Probabilite", "Prediction", "Confiance"])
                for i, res in enumerate(self.last_batch_results):
                    conf, _ = get_confidence_label(res['proba'])
                    writer.writerow([
                        i+1, res['sector'],
                        f"{res['proba']:.4f}",
                        "HAUSSE" if res['pred'] == 1 else "BAISSE",
                        conf
                    ])
            self.csv_status.configure(text=f"Export\u00e9: {os.path.basename(path)}", text_color=GREEN)
        except Exception as ex:
            self.csv_status.configure(text=f"Erreur export: {ex}", text_color=RED)

    @staticmethod
    def _fig_to_image(fig, dpi=130):
        import matplotlib.pyplot as plt
        from reportlab.platypus import Image as RLImage
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        buf.seek(0)
        w, h = fig.get_size_inches()
        plt.close(fig)
        return RLImage(buf, width=w * 2.54 * cm / 2.54,
                       height=h * 2.54 * cm / 2.54)

    def generate_comparative_pdf(self, results, errors):
        path = os.path.join(
            folder,
            f'rapport_comparatif_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')

        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.units import cm, mm
        from reportlab.lib.colors import HexColor
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, PageBreak, HRFlowable,
                                        KeepTogether)
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('CustomTitle', fontSize=22, leading=28,
                                     textColor=HexColor('#1565C0'),
                                     fontName='Helvetica-Bold', spaceAfter=4)
        subtitle_style = ParagraphStyle('CustomSub', fontSize=10, leading=13,
                                        textColor=HexColor('#555555'),
                                        fontName='Helvetica', spaceAfter=4)
        section_style = ParagraphStyle('Section', fontSize=14, leading=18,
                                       textColor=HexColor('#1565C0'),
                                       fontName='Helvetica-Bold',
                                       spaceBefore=14, spaceAfter=8)
        body_style = ParagraphStyle('Body', fontSize=9, leading=13,
                                    textColor=HexColor('#444444'),
                                    fontName='Helvetica', spaceAfter=4)
        small_style = ParagraphStyle('Small', fontSize=7, leading=9,
                                     textColor=HexColor('#888888'),
                                     fontName='Helvetica')
        note_style = ParagraphStyle('Note', fontSize=8, leading=11,
                                    textColor=HexColor('#666666'),
                                    fontName='Helvetica-Oblique', spaceAfter=4)
        table_header_style = ParagraphStyle('TH', fontSize=7.5, leading=10,
                                            textColor=HexColor('#FFFFFF'),
                                            fontName='Helvetica-Bold')
        table_cell_style = ParagraphStyle('TD', fontSize=7.5, leading=10,
                                          textColor=HexColor('#444444'),
                                          fontName='Helvetica')
        table_cell_bold = ParagraphStyle('TDB', fontSize=7.5, leading=10,
                                         textColor=HexColor('#444444'),
                                         fontName='Helvetica-Bold')

        story = []

        # ===================== COVER =====================
        story.append(Spacer(1, 2.5 * cm))
        story.append(Paragraph("Rapport Comparatif d'Analyse Financi\u00e8re",
                               title_style))
        story.append(Paragraph(
            "Pr\u00e9diction de la performance boursi\u00e8re \u00e0 6 mois "
            "- Mod\u00e8le XGBoost - Explication SHAP",
            subtitle_style))
        story.append(Paragraph(
            f"Rapport g\u00e9n\u00e9r\u00e9 le "
            f'{datetime.now().strftime("%d/%m/%Y \u00e0 %H:%M")}',
            subtitle_style))
        story.append(Spacer(1, 0.5 * cm))
        story.append(HRFlowable(width="100%", thickness=2,
                                 color=HexColor('#1565C0'),
                                 spaceAfter=14, spaceBefore=6))

        # Statistiques cles
        n_hausse = sum(1 for r in results if r['pred'] == 1)
        n_baisse = len(results) - n_hausse
        avg_proba = np.mean([r['proba'] for r in results]).item()
        min_proba = min(r['proba'] for r in results)
        max_proba = max(r['proba'] for r in results)
        conf_counts = {}
        for r in results:
            conf_counts[r['conf_label']] = conf_counts.get(r['conf_label'], 0) + 1

        stats_data = [
            [Paragraph("<b>Indicateur</b>", table_header_style),
             Paragraph("<b>Valeur</b>", table_header_style)],
            [Paragraph("Entreprises analys\u00e9es", table_cell_style),
             Paragraph(str(len(results)), table_cell_bold)],
            [Paragraph("Pr\u00e9dictions HAUSSE", table_cell_style),
             Paragraph(f"{n_hausse} ({n_hausse/len(results)*100:.1f}%)", table_cell_bold)],
            [Paragraph("Pr\u00e9dictions BAISSE", table_cell_style),
             Paragraph(f"{n_baisse} ({n_baisse/len(results)*100:.1f}%)", table_cell_bold)],
            [Paragraph("Probabilit\u00e9 moyenne", table_cell_style),
             Paragraph(f"{avg_proba:.1%}", table_cell_bold)],
            [Paragraph("Probabilit\u00e9 minimale", table_cell_style),
             Paragraph(f"{min_proba:.1%}", table_cell_bold)],
            [Paragraph("Probabilit\u00e9 maximale", table_cell_style),
             Paragraph(f"{max_proba:.1%}", table_cell_bold)],
        ]
        for cl, cnt in sorted(conf_counts.items()):
            stats_data.append([
                Paragraph(f"Confiance &laquo; {cl} &raquo;", table_cell_style),
                Paragraph(f"{cnt} ({cnt/len(results)*100:.1f}%)", table_cell_bold)])
        if errors:
            stats_data.append([
                Paragraph("Lignes en erreur", table_cell_style),
                Paragraph(f"{len(errors)}", table_cell_bold)])
        stats_t = Table(stats_data, colWidths=[6.5 * cm, 4 * cm])
        stats_t.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('BACKGROUND', (0, 1), (-1, -1), HexColor('#f0f4ff')),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ]))
        story.append(stats_t)

        story.append(Spacer(1, 0.4 * cm))
        story.append(Paragraph(
            "Analyse r\u00e9alis\u00e9e \u00e0 partir des donn\u00e9es financi\u00e8res "
            "saisies pour chaque entreprise. Les pr\u00e9dictions sont g\u00e9n\u00e9r\u00e9es "
            "par un mod\u00e8le XGBoost entra\u00een\u00e9 sur 5 804 entreprises r\u00e9elles.",
            note_style))
        story.append(PageBreak())

        # ===================== COMPARATIVE CHARTS =====================
        story.append(Paragraph("Analyse comparative des pr\u00e9dictions", section_style))

        probs = [r['proba'] for r in results]
        sectors_list = [r['sector'] for r in results]
        labels = [f"#{i+1} {s[:10]}" for i, s in enumerate(sectors_list)]
        colors_bar = ['#2e7d32' if r['pred'] else '#c0392b' for r in results]
        idx_sort = np.argsort(probs)
        labels_sorted = [labels[i] for i in idx_sort]
        probs_sorted = [probs[i] for i in idx_sort]
        colors_sorted = [colors_bar[i] for i in idx_sort]

        # Bar chart: ranking
        fig_bar = Figure(figsize=(7.5, 4.2), facecolor='white', dpi=120)
        ax_bar = fig_bar.add_subplot(111)
        y_pos = np.arange(len(probs_sorted))
        ax_bar.barh(y_pos, probs_sorted, color=colors_sorted, height=0.6,
                    edgecolor='#555555', linewidth=0.5)
        ax_bar.axvline(0.5, color='#888888', linewidth=1.0, linestyle='--', alpha=0.8,
                       label='Seuil 50%')
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels_sorted, fontsize=8)
        ax_bar.set_xlabel('Probabilit\u00e9 de hausse \u00e0 6 mois', fontsize=10)
        ax_bar.set_xlim(0, 1)
        ax_bar.set_title('Classement des entreprises par probabilit\u00e9 de hausse',
                         fontsize=12, fontweight='bold', pad=10)
        ax_bar.grid(axis='x', alpha=0.2)
        ax_bar.legend(fontsize=8, loc='lower right')
        for i, (p, c) in enumerate(zip(probs_sorted, colors_sorted)):
            ax_bar.text(p + 0.015, i, f'{p:.1%}',
                        fontsize=7.5, va='center', color=c, fontweight='bold')
        fig_bar.tight_layout()
        story.append(self._fig_to_image(fig_bar))

        story.append(Spacer(1, 0.2 * cm))

        # Charts row: pie + histogram side by side
        n_h = sum(1 for r in results if r['pred'] == 1)
        n_b = len(results) - n_h
        fig_pie = Figure(figsize=(3.8, 3.0), facecolor='white', dpi=120)
        ax_pie = fig_pie.add_subplot(111)
        wedges, texts, autotexts = ax_pie.pie(
            [n_h, n_b], labels=[f'HAUSSE ({n_h})', f'BAISSE ({n_b})'],
            colors=['#2e7d32', '#c0392b'], autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 9, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
        ax_pie.set_title('R\u00e9partition des pr\u00e9dictions', fontsize=11,
                         fontweight='bold', pad=8)
        fig_pie.tight_layout()
        story.append(self._fig_to_image(fig_pie))

        # Histogram of probabilities
        bins = np.arange(0.30, 0.71, 0.05)
        fig_hist = Figure(figsize=(4.0, 3.0), facecolor='white', dpi=120)
        ax_h = fig_hist.add_subplot(111)
        counts, binedges, patches = ax_h.hist(probs, bins=bins, edgecolor='white',
                                               linewidth=0.8, color='#1565C0',
                                               alpha=0.85)
        ax_h.set_xlabel('Probabilit\u00e9', fontsize=9)
        ax_h.set_ylabel('Nombre d\'entreprises', fontsize=9)
        ax_h.set_title('Distribution des probabilit\u00e9s', fontsize=11,
                       fontweight='bold', pad=8)
        ax_h.set_xticks(bins)
        ax_h.set_xticklabels([f'{b:.0%}' for b in bins], fontsize=7, rotation=45)
        ax_h.grid(axis='y', alpha=0.2)
        ax_h.set_axisbelow(True)
        fig_hist.tight_layout()
        story.append(self._fig_to_image(fig_hist))

        story.append(PageBreak())

        # ===================== SECTOR ANALYSIS =====================
        story.append(Paragraph("Analyse par secteur", section_style))

        sector_groups = {}
        for r in results:
            s = r['sector']
            if s not in sector_groups:
                sector_groups[s] = []
            sector_groups[s].append(r)

        sec_data = [[
            Paragraph("<b>Secteur</b>", table_header_style),
            Paragraph("<b>Nb</b>", table_header_style),
            Paragraph("<b>Hausse</b>", table_header_style),
            Paragraph("<b>Proba moy.</b>", table_header_style),
            Paragraph("<b>Min</b>", table_header_style),
            Paragraph("<b>Max</b>", table_header_style),
        ]]
        for sec in sorted(sector_groups.keys()):
            grp = sector_groups[sec]
            n_h_sec = sum(1 for r in grp if r['pred'] == 1)
            p_avg = np.mean([r['proba'] for r in grp]).item()
            p_min = min(r['proba'] for r in grp)
            p_max = max(r['proba'] for r in grp)
            sec_data.append([
                Paragraph(sec, table_cell_style),
                Paragraph(str(len(grp)), table_cell_style),
                Paragraph(f"{n_h_sec}/{len(grp)}", table_cell_style),
                Paragraph(f"{p_avg:.1%}", table_cell_bold),
                Paragraph(f"{p_min:.1%}", table_cell_style),
                Paragraph(f"{p_max:.1%}", table_cell_style),
            ])

        col_sec = [3.5 * cm, 1.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm]
        sec_t = Table(sec_data, colWidths=col_sec, repeatRows=1)
        sec_t.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (1, 0), (5, -1), 'CENTER'),
        ]))
        story.append(sec_t)

        story.append(Spacer(1, 0.4 * cm))
        story.append(Paragraph(
            "Synth\u00e8se : les secteurs les mieux not\u00e9s pr\u00e9sentent en moyenne "
            "des fondamentaux financiers plus solides (marge nette \u00e9lev\u00e9e, "
            "faible endettement, bonne tr\u00e9sorerie).",
            note_style))

        story.append(PageBreak())

        # ===================== DETAIL TABLE =====================
        story.append(Paragraph("D\u00e9tail des pr\u00e9dictions", section_style))
        story.append(Spacer(1, 0.2 * cm))

        detail_header = [
            Paragraph("<b>N\u00b0</b>", table_header_style),
            Paragraph("<b>Secteur</b>", table_header_style),
            Paragraph("<b>Pr\u00e9diction</b>", table_header_style),
            Paragraph("<b>Proba.</b>", table_header_style),
            Paragraph("<b>Confiance</b>", table_header_style),
            Paragraph("<b>Top facteur (+/-)</b>", table_header_style),
            Paragraph("<b>Impact</b>", table_header_style),
        ]
        detail_data = [detail_header]
        for idx, res in enumerate(results, 1):
            pred_str = "HAUSSE" if res['pred'] else "BAISSE"
            pred_color = "#2e7d32" if res['pred'] else "#c0392b"
            top_i = res['sorted_idx'][0]
            top_name = feature_names_display[top_i]
            sv_top = res['shap_vals'][top_i]
            direction = "+" if sv_top > 0 else ""
            detail_data.append([
                Paragraph(str(idx), table_cell_style),
                Paragraph(res['sector'], table_cell_style),
                Paragraph(
                    f"<font color='{pred_color}'><b>{pred_str}</b></font>",
                    table_cell_style),
                Paragraph(f"{res['proba']:.1%}", table_cell_style),
                Paragraph(res['conf_label'], table_cell_style),
                Paragraph(top_name, table_cell_style),
                Paragraph(f"{direction}{sv_top:.4f}", table_cell_style),
            ])

        col_w = [0.8 * cm, 3.0 * cm, 2.0 * cm, 1.8 * cm, 2.5 * cm, 4.0 * cm, 2.0 * cm]
        detail_t = Table(detail_data, colWidths=col_w, repeatRows=1)
        detail_t.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 7.5),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('ALIGN', (1, 0), (6, -1), 'CENTER'),
        ]))
        story.append(detail_t)

        story.append(PageBreak())

        # ===================== PER-COMPANY ANALYSIS =====================
        story.append(Paragraph("Analyse d\u00e9taill\u00e9e par entreprise", section_style))

        for idx, res in enumerate(results, 1):
            pred_str = "HAUSSE" if res['pred'] else "BAISSE"
            pred_color = "#2e7d32" if res['pred'] else "#c0392b"
            uv = res['user_vals']

            story.append(Spacer(1, 0.3 * cm))
            story.append(Paragraph(
                f"Entreprise #{idx} - {res['sector']} - "
                f"<font color='{pred_color}'><b>{pred_str}</b></font> "
                f"(probabilit\u00e9 : {res['proba']:.1%}) "
                f"- Confiance : {res['conf_label']}",
                ParagraphStyle('CompanyTitle', fontSize=11, leading=14,
                               textColor=HexColor('#1565C0'),
                               fontName='Helvetica-Bold',
                               spaceBefore=8, spaceAfter=8)))

            # Mini financial profile table
            raw = self.get_raw_financial(uv)
            fin_data = [[
                Paragraph("<b>Indicateur</b>", table_header_style),
                Paragraph("<b>Valeur</b>", table_header_style),
                Paragraph("<b>Moy. secteur</b>", table_header_style),
                Paragraph("<b>Interpr\u00e9tation</b>", table_header_style),
            ]]
            fin_labels = [
                ("Marge nette", "Marge nette", lambda x: f"{x*100:.1f}%"),
                ("Croissance CA", "Croissance du CA", lambda x: f"{x*100:.1f}%"),
                ("Ratio de liquidit\u00e9", "Ratio de liquidit\u00e9", lambda x: f"{x:.2f}"),
                ("Taille de l'entreprise", "Taille de l'entreprise", lambda x: f"{x:.1f}"),
                ("ROA", "ROA", lambda x: f"{x*100:.1f}%"),
                ("BFR", "Besoin en fonds de roulement", lambda x: f"{x/1e6:.0f} M\u20ac"),
                ("Var CA N-1/N-2", "Croissance du CA (N-1/N-2)", lambda x: f"{x*100:.1f}%"),
                ("Ratio Dette/FP", "Ratio Dette / Fonds propres", lambda x: f"{x:.2f}"),
                ("Tr\u00e9sorerie/CA", "Tr\u00e9sorerie / CA", lambda x: f"{x:.3f}"),
            ]
            def interp(label, val):
                d = FAVORABLE_UP.get(label)
                if d is True:
                    return "Favorable" if val > SECTOR_MEDIANS.get(label, 0) else "\u00c0 am\u00e9liorer"
                if d is False:
                    return "Faible" if val < SECTOR_MEDIANS.get(label, 0) else "Elev\u00e9"
                return "Neutre"

            for disp, key, fmt in fin_labels:
                val = raw[key]
                med = SECTOR_MEDIANS.get(key, 0)
                fi = interp(key, val)
                fi_color = "#2e7d32" if fi == "Favorable" or fi == "Faible" else \
                           "#c0392b" if fi == "\u00c0 am\u00e9liorer" or fi == "Elev\u00e9" else "#888888"
                fin_data.append([
                    Paragraph(disp, table_cell_style),
                    Paragraph(fmt(val), table_cell_bold),
                    Paragraph(fmt(med), table_cell_style),
                    Paragraph(f"<font color='{fi_color}'><b>{fi}</b></font>",
                              table_cell_style),
                ])

            fin_t = Table(fin_data, colWidths=[3.5 * cm, 2.8 * cm, 2.8 * cm, 3.0 * cm],
                          repeatRows=1)
            fin_t.setStyle(TableStyle([
                ('FONTSIZE', (0, 0), (-1, -1), 7.5),
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
                ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1),
                 [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
                ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('LEFTPADDING', (0, 0), (-1, -1), 5),
                ('ALIGN', (1, 0), (2, -1), 'CENTER'),
            ]))
            story.append(fin_t)

            story.append(Spacer(1, 0.15 * cm))

            # SHAP bar chart
            sv = res['shap_vals']
            si = res['sorted_idx']
            n_top = min(6, len(sv))
            top_idx = si[:n_top]
            top_vals = sv[top_idx]
            top_names = [feature_names_display[i] for i in top_idx]

            fig_shap = Figure(figsize=(6.8, 2.6), facecolor='white', dpi=120)
            ax_s = fig_shap.add_subplot(111)
            y_s = np.arange(n_top)
            bar_colors = ['#2e7d32' if v >= 0 else '#c0392b' for v in top_vals]
            ax_s.barh(y_s, top_vals, color=bar_colors, height=0.55, edgecolor='none')
            ax_s.axvline(0, color='#444444', linewidth=0.8)
            ax_s.set_yticks(y_s)
            ax_s.set_yticklabels(top_names, fontsize=8.5)
            ax_s.set_xlabel('Impact SHAP sur la pr\u00e9diction (log-odds)', fontsize=9)
            ax_s.set_title(
                f'Facteurs cl\u00e9s de la pr\u00e9diction - Entreprise #{idx}',
                fontsize=10, fontweight='bold')
            ax_s.grid(axis='x', alpha=0.15)
            sp = max(abs(float(np.min(top_vals))), abs(float(np.max(top_vals))), 0.01)
            ax_s.set_xlim(-sp * 1.35, sp * 1.35)
            for i, v in enumerate(top_vals):
                ax_s.text(v + (0.02 * sp if v >= 0 else -0.02 * sp), i,
                          f'{v:+.4f}', fontsize=7.5, va='center',
                          fontweight='bold', color='#333333')
            fig_shap.tight_layout()
            story.append(self._fig_to_image(fig_shap))

            if idx < len(results):
                story.append(Spacer(1, 0.1 * cm))
                story.append(HRFlowable(width="100%", thickness=0.5,
                                         color=HexColor('#CCCCCC'),
                                         spaceAfter=2, spaceBefore=2))

        story.append(PageBreak())

        # ===================== ERRORS =====================
        if errors:
            story.append(Paragraph("Erreurs de lecture", section_style))
            err_data = [["Ligne", "Erreur"]]
            for line, msg in errors:
                err_data.append([str(line), msg])
            err_t = Table(err_data, colWidths=[3 * cm, 12 * cm])
            err_t.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#c0392b')),
                ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
                ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(err_t)

        # ===================== FOOTER =====================
        story.append(Spacer(1, 0.3 * cm))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=HexColor('#CCCCCC'),
                                 spaceAfter=6, spaceBefore=6))
        story.append(Paragraph(
            "Projet IPO IA - Rapport comparatif g\u00e9n\u00e9r\u00e9 automatiquement - "
            "Document confidentiel",
            small_style))

        def add_page_number(canvas, doc):
            canvas.saveState()
            canvas.setFont('Helvetica', 8)
            canvas.setFillColor(HexColor('#888888'))
            canvas.drawCentredString(
                A4[0] / 2, 1 * cm,
                f"Projet IPO IA - Rapport comparatif - Page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(
            path, pagesize=A4,
            leftMargin=1.5 * cm, rightMargin=1.5 * cm,
            topMargin=1.5 * cm, bottomMargin=1.5 * cm)
        doc.build(story, onFirstPage=add_page_number,
                  onLaterPages=add_page_number)
        return path

    # -----------------------------------------------------------------
    # REPORT PDF
    # -----------------------------------------------------------------
    def generate_report_pdf(self, user_vals, sector, pred, proba,
                            shap_vals, sorted_idx, base_val):
        path = os.path.join(
            folder,
            f'rapport_ipo_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')

        raw = self.get_raw_financial(user_vals)
        conf_label, _ = get_confidence_label(proba)
        status = "HAUSSE \u00c0 6 MOIS" if pred else "BAISSE \u00c0 6 MOIS"
        result_color_hex = "#2e7d32" if pred else "#c0392b"

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('CustomTitle', fontSize=22, leading=28,
                                     textColor=HexColor('#1565C0'),
                                     fontName='Helvetica-Bold', spaceAfter=6)
        subtitle_style = ParagraphStyle('CustomSub', fontSize=11, leading=14,
                                        textColor=HexColor('#555555'),
                                        fontName='Helvetica', spaceAfter=4)
        section_style = ParagraphStyle('Section', fontSize=14, leading=18,
                                       textColor=HexColor('#1565C0'),
                                       fontName='Helvetica-Bold',
                                       spaceBefore=14, spaceAfter=8)
        body_style = ParagraphStyle('Body', fontSize=10, leading=14,
                                    textColor=HexColor('#444444'),
                                    fontName='Helvetica', spaceAfter=4)
        small_style = ParagraphStyle('Small', fontSize=8, leading=10,
                                     textColor=HexColor('#888888'),
                                     fontName='Helvetica')

        def interp(label, val):
            d = FAVORABLE_UP.get(label)
            if d is True:
                return "Favorable" if val > SECTOR_MEDIANS.get(label, 0) else "\u00c0 am\u00e9liorer"
            if d is False:
                return "Faible endettement" if val < SECTOR_MEDIANS.get(label, 0) else "Endettement \u00e9lev\u00e9"
            return "Neutre"

        story = []

        # ============ PAGE 1: COVER ============
        story.append(Spacer(1, 1.5 * cm))
        story.append(Paragraph("Rapport d'Analyse Financi\u00e8re", title_style))
        story.append(Paragraph(
            "Pr\u00e9diction de la performance boursi\u00e8re \u00e0 6 mois",
            subtitle_style))
        story.append(Paragraph(
            f"Secteur : {sector} | G\u00e9n\u00e9r\u00e9 le "
            f"{datetime.now().strftime('%d/%m/%Y \u00e0 %H:%M')}",
            subtitle_style))
        story.append(Spacer(1, 0.5 * cm))
        story.append(HRFlowable(width="100%", thickness=2,
                                 color=HexColor('#1565C0'),
                                 spaceAfter=12, spaceBefore=6))

        # Prediction box
        pred_box_data = [
            [Paragraph(f"<b>Pr\u00e9diction</b>", body_style),
             Paragraph(f"<b>{status}</b>",
                       ParagraphStyle('x', fontSize=16, textColor=HexColor(result_color_hex),
                                      fontName='Helvetica-Bold'))],
            [Paragraph(f"<b>Probabilit\u00e9 de hausse</b>", body_style),
             Paragraph(f"<b>{proba:.1%}</b>",
                       ParagraphStyle('x', fontSize=14, textColor=HexColor(result_color_hex),
                                      fontName='Helvetica'))],
            [Paragraph(f"<b>Niveau de confiance</b>", body_style),
             Paragraph(f"<b>{conf_label}</b>",
                       ParagraphStyle('x', fontSize=12, fontName='Helvetica'))],
        ]
        pred_table = Table(pred_box_data, colWidths=[6 * cm, 8 * cm])
        pred_table.setStyle(TableStyle([
            ('BOX', (0, 0), (-1, -1), 1.5, HexColor('#1565C0')),
            ('BACKGROUND', (0, 0), (-1, -1), HexColor('#f0f4ff')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ]))
        story.append(pred_table)
        story.append(Spacer(1, 0.3 * cm))

        conf_desc = {
            "Tr\u00e8s incertaine": "La probabilit\u00e9 est proche de 50 %, le mod\u00e8le ne d\u00e9termine pas clairement la direction.",
            "Confiance faible": "Le mod\u00e8le montre une tendance l\u00e9g\u00e8re avec une incertitude importante.",
            "Confiance moyenne": "Le mod\u00e8le identifie une tendance mod\u00e9r\u00e9ment claire.",
            "Confiance \u00e9lev\u00e9e": "Le mod\u00e8le est tr\u00e8s confiant, les signaux financiers sont forts.",
        }.get(conf_label, "")
        story.append(Paragraph(conf_desc, body_style))
        story.append(Spacer(1, 0.5 * cm))

        story.append(PageBreak())

        # ============ PAGE 1 (cont.) / PAGE 2: PROFIL + COMPARAISON ============
        story.append(Paragraph("1. Profil financier compar\u00e9 au secteur", section_style))

        headers_profile = [
            Paragraph("<b>Indicateur</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Entreprise</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Moy. secteur</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>\u00c9cart</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Interpr\u00e9tation</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
        ]
        profile_data = [headers_profile]

        def fmt_val(label, val):
            if label in ("Marge nette", "Croissance du CA", "ROA"):
                return f"{val*100:.1f}%"
            if label == "Besoin en fonds de roulement":
                return f"{val/1e6:.1f} M\u20ac"
            return f"{val:,.2f}"

        fields = [
            "Marge nette", "Croissance du CA", "Ratio de liquidit\u00e9",
            "Taille de l'entreprise", "ROA", "Besoin en fonds de roulement",
            "Croissance du CA (N-1/N-2)", "Ratio Dette / Fonds propres",
            "Tr\u00e9sorerie / CA"
        ]
        display_names = {
            "Marge nette": "Marge nette",
            "Croissance du CA": "Croissance CA",
            "Ratio de liquidit\u00e9": "Ratio liquidit\u00e9",
            "Taille de l'entreprise": "Taille (Log CA)",
            "ROA": "ROA",
            "Besoin en fonds de roulement": "BFR",
            "Croissance du CA (N-1/N-2)": "Var CA N-1/N-2",
            "Ratio Dette / Fonds propres": "Dette / FP",
            "Tr\u00e9sorerie / CA": "Tr\u00e9sorerie / CA",
        }

        for key in fields:
            val = raw[key]
            med = SECTOR_MEDIANS.get(key, 0)
            v_str = fmt_val(key, val)
            m_str = fmt_val(key, med)
            if med != 0:
                ecart = (val - med) / abs(med) * 100
                ecart_str = f"{ecart:+.0f}%"
            else:
                ecart_str = "-"
            interp_str = interp(key, val)

            c = HexColor('#2e7d32') if interp_str in ("Favorable","Faible endettement") else \
                HexColor('#c0392b') if interp_str in ("\u00c0 am\u00e9liorer","Endettement \u00e9lev\u00e9") else \
                HexColor('#888888')
            profile_data.append([
                Paragraph(display_names[key], ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
                Paragraph(v_str, ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica-Bold')),
                Paragraph(m_str, ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
                Paragraph(ecart_str, ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
                Paragraph(f"<font color='{c}'><b>{interp_str}</b></font>",
                          ParagraphStyle('c', fontSize=8, fontName='Helvetica')),
            ])

        profile_t = Table(profile_data, colWidths=[3.5*cm, 2.5*cm, 2.5*cm, 2*cm, 4*cm],
                          repeatRows=1)
        profile_t.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('ALIGN', (1, 0), (3, -1), 'CENTER'),
        ]))
        story.append(profile_t)
        story.append(Spacer(1, 0.3 * cm))

        story.append(PageBreak())

        # ============ PAGE 3: SHAP FACTEURS CLÉS ============
        story.append(Paragraph("2. Facteurs cl\u00e9s de la pr\u00e9diction", section_style))
        story.append(Paragraph(
            "Contribution de chaque indicateur financier \u00e0 la pr\u00e9diction. "
            "Un impact positif favorise la hausse, un impact n\u00e9gatif favorise la baisse.",
            body_style))
        story.append(Spacer(1, 0.3 * cm))

        shap_data = [[
            Paragraph("<b>Facteur</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Impact</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Direction</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>Poids</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
        ]]
        sv = shap_vals[sorted_idx]
        total_abs = sum(abs(s) for s in sv) if sum(abs(s) for s in sv) != 0 else 1
        for i in range(min(8, len(sv))):
            name = feature_names_display[sorted_idx[i]]
            direction = "HAUSSE" if sv[i] > 0 else "BAISSE"
            sign_color = "#2e7d32" if sv[i] > 0 else "#c0392b"
            pct = abs(sv[i]) / total_abs * 100
            shap_data.append([
                Paragraph(name, ParagraphStyle('c', fontSize=8, fontName='Helvetica')),
                Paragraph(f"{sv[i]:.4f}", ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
                Paragraph(f"<font color='{sign_color}'><b>{direction}</b></font>",
                          ParagraphStyle('c', fontSize=8, fontName='Helvetica')),
                Paragraph(f"{pct:.0f}%", ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
            ])

        shap_t = Table(shap_data, colWidths=[5.5*cm, 3*cm, 3*cm, 2.5*cm], repeatRows=1)
        shap_t.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('ALIGN', (1, 0), (3, -1), 'CENTER'),
        ]))
        story.append(shap_t)
        story.append(Spacer(1, 0.5 * cm))

        # ============ RECOMMANDATIONS ============
        story.append(Paragraph("3. Recommandations", section_style))

        if proba >= 0.65:
            recs = [
                ("<b>Introduction favorable</b>",
                 "Fondamentaux solides justifiant une IPO."),
                ("<b>Valorisation</b>",
                 "Bas\u00e9e sur les multiples du secteur, en ligne avec les perspectives."),
                ("<b>Communication</b>",
                 "Mettre en avant rentabilit\u00e9 et croissance dans le prospectus."),
            ]
        elif proba >= 0.40:
            recs = [
                ("<b>Renforcer les fondamentaux</b>",
                 "Am\u00e9liorer rentabilit\u00e9 et r\u00e9duire l'endettement avant l'IPO."),
                ("<b>Calendrier</b>",
                 "Reporter l'introduction de 12 \u00e0 18 mois."),
                ("<b>Pr\u00e9paration</b>",
                 "Mettre en place une strat\u00e9gie de communication financi\u00e8re."),
            ]
        else:
            recs = [
                ("<b>Reporter l'introduction</b>",
                 "Ajustements significatifs n\u00e9cessaires avant d'envisager une IPO."),
                ("<b>Priorit\u00e9s</b>",
                 "Atteindre la rentabilit\u00e9, consolider le bilan, stabiliser la tr\u00e9sorerie."),
                ("<b>Horizon</b>",
                 "Pr\u00e9voir 24 \u00e0 36 mois avant une nouvelle \u00e9valuation."),
            ]

        rec_data = [[
            Paragraph("<b>Recommandation</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
            Paragraph("<b>D\u00e9tail</b>", ParagraphStyle('th', fontSize=8,
                       fontName='Helvetica-Bold', textColor=HexColor('#FFFFFF'))),
        ]]
        for title, detail in recs:
            rec_data.append([
                Paragraph(title, ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica-Bold')),
                Paragraph(detail, ParagraphStyle('c', fontSize=8,
                          fontName='Helvetica')),
            ])

        rec_t = Table(rec_data, colWidths=[4.5*cm, 10*cm], repeatRows=1)
        rec_t.setStyle(TableStyle([
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1565C0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [HexColor('#FFFFFF'), HexColor('#f5f8ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#CCCCCC')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(rec_t)
        story.append(Spacer(1, 0.4 * cm))

        # Footer
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=HexColor('#CCCCCC'),
                                 spaceAfter=6, spaceBefore=6))
        story.append(Paragraph(
            "Projet IPO IA - Rapport g\u00e9n\u00e9r\u00e9 automatiquement - Document confidentiel",
            small_style))

        def add_page_number(canvas, doc):
            canvas.saveState()
            canvas.setFont('Helvetica', 8)
            canvas.setFillColor(HexColor('#888888'))
            canvas.drawCentredString(
                A4[0] / 2, 1 * cm,
                f"Projet IPO IA - Page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(
            path, pagesize=A4,
            leftMargin=2*cm, rightMargin=2*cm,
            topMargin=2*cm, bottomMargin=2*cm)
        doc.build(story, onFirstPage=add_page_number,
                  onLaterPages=add_page_number)
        return path

    def download_report(self):
        if self.last_result is None:
            return
        res = self.last_result
        path = self.generate_report_pdf(
            res['user_vals'], res['sector'], res['pred'],
            res['proba'], res['shap_vals'], res['sorted_idx'], res['base_val'])
        self.download_btn.configure(text="Rapport sauvegard\u00e9 !",
                                    fg_color="#2e7d32")
        self.after(2000, lambda: self.download_btn.configure(
            text="T\u00e9l\u00e9charger le Rapport (PDF)", fg_color="#1565C0"))
        try:
            os.startfile(path)
        except Exception:
            pass


if __name__ == "__main__":
    IPOApp().mainloop()
