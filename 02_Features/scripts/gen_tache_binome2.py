from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                  TableStyle, HRFlowable)
from reportlab.lib.enums import TA_CENTER

doc = SimpleDocTemplate(r"C:\Users\ibrah\Desktop\Binome2\Tache_Binome2_Detaillee.pdf",
    pagesize=A4, rightMargin=2*cm, leftMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)

styles = getSampleStyleSheet()
ts = ParagraphStyle("T", parent=styles["Title"], fontSize=18, spaceAfter=4, alignment=TA_CENTER, textColor=colors.HexColor("#1a5276"))
sub = ParagraphStyle("S", parent=styles["Normal"], fontSize=11, alignment=TA_CENTER, spaceAfter=12, textColor=colors.HexColor("#2c3e50"))
h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#1a5276"), spaceBefore=16, spaceAfter=7)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#2c3e50"), spaceBefore=10, spaceAfter=4)
b = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=4)
bb = ParagraphStyle("BB", parent=b, fontName="Helvetica-Bold")
code = ParagraphStyle("Code", parent=b, fontName="Courier", fontSize=8, leading=10.5, leftIndent=12, textColor=colors.HexColor("#2c3e50"), backColor=colors.HexColor("#f4f6f7"))

BLUE = colors.HexColor("#1a5276")
GREEN = colors.HexColor("#27ae60")
ORANGE = colors.HexColor("#e67e22")
GREY = colors.HexColor("#7f8c8d")

def make_table(data, col_widths, header_color=BLUE):
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),header_color),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("ALIGN",(0,0),(-1,-1),"LEFT"),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),8.5),("GRID",(0,0),(-1,-1),0.5,colors.grey),
        ("BOTTOMPADDING",(0,0),(-1,-1),3),("TOPPADDING",(0,0),(-1,-1),3),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f4f6f7")]),
    ]))
    return t

elements = []
elements.append(Paragraph("Tache detaillee du Binome 2", ts))
elements.append(Paragraph("17 features (sans dependance Yahoo Finance) + preparation ML", sub))
elements.append(HRFlowable(width="100%", thickness=1.5, color=BLUE))
elements.append(Spacer(1, 10))

# 1. OBJECTIF
elements.append(Paragraph("1. Objectif", h1))
elements.append(Paragraph("A partir du fichier <b>donnees_finales_propres.csv</b> du Binome 1 (<b>18 colonnes : 17 originales + hausse_j90</b>), le Binome 2 cree le jeu de donnees final pour le ML.", b))
elements.append(Paragraph("Sortie : X_train.npy, X_test.npy, y_train.npy, y_test.npy, scaler.pkl", bb))
elements.append(Spacer(1, 6))

# 2. RAPPEL DES 18 COLONNES
elements.append(Paragraph("2. Donnees fournies par Binome 1", h1))
c18 = [
    ["#", "Colonne", "Source"],
    ["1", "entreprise_id", "Symbole boursier"],
    ["2", "secteur", "Secteur d'activite"],
    ["3-17", "age, effectif, ca_n3/n2/n1, benefice_n3/n2/n1, dette, tresorerie, fonds_propres, actif_ct, passif_ct, introduction_bourse, cours_j90", "Yahoo Finance"],
    ["18", "hausse_j90 (CIBLE)", "1 si hausse, 0 si baisse"],
]
elements.append(make_table(c18, [1*cm, 11*cm, 3.5*cm], BLUE))
elements.append(Spacer(1, 10))

# 3. FEATURES
elements.append(Paragraph("3. Les 17 features finales", h1))
elements.append(Paragraph("Contrairement a la version precedente, on evite les features qui dependent de l'EBITDA et du BPA (rate-limit Yahoo). Ces 17 features utilisent uniquement les colonnes disponibles sans extraction supplementaire.", b))
elements.append(Spacer(1, 4))

# Originales
f_orig = [
    ["#", "Feature", "Formule", "Groupe"],
    ["F1", "marge_nette", "benefice_n1 / ca_n1", "Originale"],
    ["F2", "cagr_ca", "(ca_n1 / ca_n3)^(1/3) - 1", "Originale"],
    ["F3", "ratio_liquidite", "actif_ct / passif_ct", "Originale"],
    ["F4", "log_ca", "log(1 + ca_n1)", "Originale"],
    ["F5", "roa", "benefice_n1 / fonds_propres", "Originale"],
    ["F6", "age", "(deja dans le CSV)", "Originale"],
    ["F7", "effectif", "(deja dans le CSV)", "Originale"],
]
elements.append(Paragraph("3.1 Features originales (7)", h2))
elements.append(make_table(f_orig, [1*cm, 2.8*cm, 5*cm, 2.5*cm], GREEN))
elements.append(Paragraph("<b>Note :</b> La feature 'levier' (dette/EBITDA) est supprimee car EBITDA non disponible (rate-limit Yahoo). Remplacee par ratio_dette_fp ci-dessous.", b))
elements.append(Spacer(1, 4))

# Micro
f_micro = [
    ["#", "Feature", "Formule", "Groupe"],
    ["F8", "bfr", "actif_ct - passif_ct", "Micro"],
    ["F9", "var_ca_n1_n2", "(ca_n1 - ca_n2) / |ca_n2|", "Micro"],
    ["F10", "intensite_cap", "actif_ct / ca_n1", "Micro"],
    ["F11", "ratio_dette_fp", "dette / fonds_propres", "Micro"],
    ["F12", "tresorerie_ca", "tresorerie / ca_n1", "Micro"],
]
elements.append(Paragraph("3.2 Features micro (5)", h2))
elements.append(make_table(f_micro, [1*cm, 2.8*cm, 5*cm, 2.5*cm], ORANGE))
elements.append(Paragraph("<b>Note :</b> PER, PEG, marge_ebitda supprimees (besoin BPA/EBITDA non disponibles).", b))
elements.append(Spacer(1, 4))

# Macro
f_macro = [
    ["#", "Feature", "Source Yahoo", "Groupe"],
    ["F13", "taux_fed", "^IRX", "Macro"],
    ["F14", "vix", "^VIX", "Macro"],
    ["F15", "sp500", "^GSPC", "Macro"],
    ["F16", "pib", "Valeur approx. 2.5%", "Macro"],
    ["F17", "indice_sectoriel", "^XLK / ^XLF / ...", "Macro"],
]
elements.append(Paragraph("3.3 Features macro (5)", h2))
elements.append(make_table(f_macro, [1*cm, 2.8*cm, 4.5*cm, 2.5*cm], BLUE))
elements.append(Spacer(1, 10))

# 4. SCRIPT
elements.append(Paragraph("4. Script complet du Binome 2", h1))
elements.append(Paragraph("import pandas as pd", code))
elements.append(Paragraph("import numpy as np", code))
elements.append(Paragraph("import yfinance as yf", code))
elements.append(Paragraph("from sklearn.model_selection import train_test_split", code))
elements.append(Paragraph("from sklearn.preprocessing import StandardScaler", code))
elements.append(Paragraph("import joblib", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("print('=== BINOME 2 - FEATURE ENGINEERING (17 features) ===')", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 1. CHARGEMENT ----", code))
elements.append(Paragraph("df = pd.read_csv('donnees_finales_propres.csv')", code))
elements.append(Paragraph("print(f'Charge : {df.shape[0]} entreprises, {df.shape[1]} colonnes')", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 2. CALCUL DES 7 FEATURES ORIGINALES ----", code))
elements.append(Paragraph("EPS = 1e-9  # evite division par zero", code))
elements.append(Paragraph("df['marge_nette'] = df['benefice_n1'] / (df['ca_n1'] + EPS)", code))
elements.append(Paragraph("df['cagr_ca'] = (df['ca_n1'] / df['ca_n3']) ** (1/3) - 1", code))
elements.append(Paragraph("df['ratio_liquidite'] = df['actif_ct'] / (df['passif_ct'] + EPS)", code))
elements.append(Paragraph("df['log_ca'] = np.log1p(df['ca_n1'])", code))
elements.append(Paragraph("df['roa'] = df['benefice_n1'] / (df['fonds_propres'] + EPS)", code))
elements.append(Paragraph("# age et effectif sont deja dans df", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 3. CALCUL DES 5 FEATURES MICRO ----", code))
elements.append(Paragraph("df['bfr'] = df['actif_ct'] - df['passif_ct']", code))
elements.append(Paragraph("df['var_ca_n1_n2'] = (df['ca_n1'] - df['ca_n2']) / (df['ca_n2'].abs() + EPS)", code))
elements.append(Paragraph("df['intensite_cap'] = df['actif_ct'] / (df['ca_n1'] + EPS)", code))
elements.append(Paragraph("df['ratio_dette_fp'] = df['dette'] / (df['fonds_propres'] + EPS)", code))
elements.append(Paragraph("df['tresorerie_ca'] = df['tresorerie'] / (df['ca_n1'] + EPS)", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 4. AJOUT DES 5 FEATURES MACRO ----", code))
elements.append(Paragraph("macro = yf.download(['^IRX','^VIX','^GSPC'], period='5d')['Close']", code))
elements.append(Paragraph("df['taux_fed'] = macro['^IRX'].iloc[-1]", code))
elements.append(Paragraph("df['vix'] = macro['^VIX'].iloc[-1]", code))
elements.append(Paragraph("df['sp500'] = macro['^GSPC'].iloc[-1]", code))
elements.append(Paragraph("df['pib'] = 2.5  # Valeur approx. PIB US 2026", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# Indice sectoriel", code))
elements.append(Paragraph("map_sec = {'Technology':'^XLK','Healthcare':'^XLV','Financial Services':'^XLF',", code))
elements.append(Paragraph("    'Energy':'^XLE','Consumer Cyclical':'^XLY','Consumer Defensive':'^XLP',", code))
elements.append(Paragraph("    'Industrials':'^XLI','Basic Materials':'^XLB','Utilities':'^XLU',", code))
elements.append(Paragraph("    'Real Estate':'^XLRE','Communication':'^XLC'}", code))
elements.append(Paragraph("def get_ind_sec(s):", code))
elements.append(Paragraph("    try:", code))
elements.append(Paragraph("        return yf.download(map_sec.get(s,'^SPY'), period='5d')['Close'].iloc[-1]", code))
elements.append(Paragraph("    except:", code))
elements.append(Paragraph("        return None", code))
elements.append(Paragraph("df['indice_sectoriel'] = df['secteur'].apply(get_ind_sec)", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 5. NETTOYAGE ----", code))
elements.append(Paragraph("features = [", code))
elements.append(Paragraph("    'marge_nette','cagr_ca','ratio_liquidite','log_ca','roa','age','effectif',", code))
elements.append(Paragraph("    'bfr','var_ca_n1_n2','intensite_cap','ratio_dette_fp','tresorerie_ca',", code))
elements.append(Paragraph("    'taux_fed','vix','sp500','pib','indice_sectoriel'", code))
elements.append(Paragraph("]", code))
elements.append(Paragraph("df[features] = df[features].replace([np.inf, -np.inf], np.nan)", code))
elements.append(Paragraph("for col in features:", code))
elements.append(Paragraph("    df[col] = df[col].fillna(df[col].median())", code))
elements.append(Paragraph("print('NaN restants :', df[features].isna().sum().sum())", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 6. SEPARATION X / y ----", code))
elements.append(Paragraph("X = df[features]", code))
elements.append(Paragraph("y = df['hausse_j90']", code))
elements.append(Paragraph("print(f'X: {X.shape}, y: {y.shape}')", code))
elements.append(Paragraph("print(f'hausse_j90: {y.value_counts().to_dict()}')", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 7. NORMALISATION + SPLIT ----", code))
elements.append(Paragraph("scaler = StandardScaler()", code))
elements.append(Paragraph("X_scaled = scaler.fit_transform(X)", code))
elements.append(Paragraph("X_train, X_test, y_train, y_test = train_test_split(", code))
elements.append(Paragraph("    X_scaled, y, test_size=0.2, random_state=42, stratify=y)", code))
elements.append(Paragraph("", code))
elements.append(Paragraph("# ---- 8. SAUVEGARDE ----", code))
elements.append(Paragraph("np.save('X_train.npy', X_train)", code))
elements.append(Paragraph("np.save('X_test.npy', X_test)", code))
elements.append(Paragraph("np.save('y_train.npy', y_train.values)", code))
elements.append(Paragraph("np.save('y_test.npy', y_test.values)", code))
elements.append(Paragraph("joblib.dump(scaler, 'scaler.pkl')", code))
elements.append(Paragraph("print(f'X_train: {X_train.shape}, X_test: {X_test.shape}')", code))
elements.append(Paragraph("print('Termine !')", code))
elements.append(Spacer(1, 10))

# 5. LIVRABLES
elements.append(Paragraph("5. Livrables attendus", h1))
liv = [
    ["Fichier", "Shape", "Description"],
    ["features_binome2.py", "-", "Script complet"],
    ["X_train.npy", "(~8000, 17)", "Features entrainement normalisees"],
    ["X_test.npy", "(~2000, 17)", "Features test normalisees"],
    ["y_train.npy", "(~8000,)", "Cibles entrainement (0/1)"],
    ["y_test.npy", "(~2000,)", "Cibles test (0/1)"],
    ["scaler.pkl", "17 moyennes", "StandardScaler"],
    ["README_Binome2.txt", "-", "Description des 17 features"],
]
elements.append(make_table(liv, [3.5*cm, 4*cm, 6*cm], GREEN))
elements.append(Spacer(1, 10))

# 6. VERIFICATIONS
elements.append(Paragraph("6. Verifications obligatoires", h1))
verif = [
    ["#", "Test", "Attendu"],
    ["1", "X_train.shape", "(~8000, 17)"],
    ["2", "X_test.shape", "(~2000, 17)"],
    ["3", "NaN dans X_train", "0"],
    ["4", "NaN dans X_test", "0"],
    ["5", "Distribution hausse_j90", "~50/50"],
    ["6", "moyenne X_train ~ 0, ecart-type ~ 1", "StandardScaler OK"],
    ["7", "scaler.pkl chargeable", "joblib.load OK"],
]
elements.append(make_table(verif, [0.8*cm, 7.5*cm, 5*cm], BLUE))
elements.append(Spacer(1, 10))

# 7. POINTS
elements.append(Paragraph("7. Points de vigilance", h1))
elements.append(Paragraph("1. <b>17 features exactement</b> (7 originales + 5 micro + 5 macro). Ni plus, ni moins.", bb))
elements.append(Paragraph("2. <b>levier, marge_ebitda, PER, PEG supprimes</b> car EBITDA et BPA non disponibles (rate-limit Yahoo Finance).", b))
elements.append(Paragraph("3. <b>ratio_dette_fp</b> remplace avantageusement levier comme mesure d'endettement.", b))
elements.append(Paragraph("4. <b>Ne pas inclure</b> introduction_bourse, entreprise_id, secteur, ebitda, bpa dans les features.", b))
elements.append(Paragraph("5. <b>scaler.pkl indispensable</b> pour Binome 4 (Streamlit).", bb))
elements.append(Paragraph("6. <b>Les 17 features</b> = ce que Binome 3 utilisera pour XGBoost, RF, LR.", bb))
elements.append(Spacer(1, 12))

elements.append(HRFlowable(width="100%", thickness=1, color=BLUE))
elements.append(Paragraph("Document genere le 24 Mai 2026 - Projet IPO IA (17 features, sans EBITDA/BPA) - Tache Binome 2",
    ParagraphStyle("F", parent=b, fontSize=8, textColor=GREY, alignment=TA_CENTER)))

doc.build(elements)
print("PDF Binome 2 cree avec 17 features !")
