import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

# ==============================================================================
# 1. PARAMÈTRES DE L'ÉNONCÉ
# ==============================================================================
z = 0.75  # PROFONDEUR D'ENFOUISSEMENT [m]

L = 5300.0  # Longueur de la conduite [m]
D_i = 0.150  # Diamètre intérieur de la conduite [m]
V_dot_jour = 950.0  # Débit volumique nominal [m^3/jour]
V_dot = V_dot_jour / 86400.0  # Débit volumique [m^3/s]

eta_centrale_diesel = 0.40  # Rendement des génératrices diésel d'Hydro-Québec [-]
eta_chaudiere = 0.82  # Rendement chaudière mazout à la station [-]
PCI_kWh_L = 10.72  # Pouvoir calorifique inférieur du mazout/diesel [kWh/L]

# ==============================================================================
# 2. GÉOMÉTRIE & MATÉRIAUX DE LA CONDUITE
# ==============================================================================
DR = 17.0  # Dimension Ratio [-]
e_tuyau = D_i / (DR - 2.0)  # Épaisseur de paroi = 0.010 m [m]
D_ext_tuyau = D_i + 2.0 * e_tuyau  # Diamètre extérieur du tuyau = 0.170 m [m]
k_pehd = 0.45  # Conductivité thermique du PEHD [W/(m*K)]

e_isol = 0.05  # Épaisseur d'isolant = 50.0 mm [m]
D_ext_isol = D_ext_tuyau + 2.0 * e_isol  # Diamètre extérieur avec isolant = 0.270 m [m]
k_isol = 0.025  # Conductivité thermique mousse PU [W/(m*K)]
k_sol = 2.0  # Conductivité thermique du sol gelé [W/(m*K)]

# ==============================================================================
# 3. PROPRIÉTÉS DE L'EAU & CONVECTION INTERNE
# ==============================================================================
T_eau_out = 1.0  # Température minimale à la sortie [°C]
T_eau_lac = 0.5  # Température MINIMALE de l'eau du lac (hiver) [°C]

Tm = 1.5 + 273.15  # Température moyenne d'évaluation [K] # what is this
P = 101325.0  # Pression de référence [Pa]

rho = PropsSI("D", "T", Tm, "P", P, "Water")
cp = PropsSI("C", "T", Tm, "P", P, "Water")
mu = PropsSI("V", "T", Tm, "P", P, "Water")
k_eau = PropsSI("L", "T", Tm, "P", P, "Water")
Pr = PropsSI("PRANDTL", "T", Tm, "P", P, "Water")

m_dot = rho * V_dot
Re_D = (4.0 * m_dot) / (np.pi * D_i * mu)
Nu = 0.023 * (Re_D**0.8) * (Pr**0.3)
h_eau = (Nu * k_eau) / D_i

# ==============================================================================
# 4. RÉSISTANCES THERMIQUES & CONDUCTANCE GLOBALE UA POUR LA PROFONDEUR z
# ==============================================================================
R_conv_eau = 1.0 / (h_eau * np.pi * D_i * L)
R_cond_HDPE = np.log(D_ext_tuyau / D_i) / (2.0 * np.pi * L * k_pehd)
R_cond_iso = np.log(D_ext_isol / D_ext_tuyau) / (2.0 * np.pi * L * k_isol)

S = (2.0 * np.pi * L) / np.arccosh(2.0 * z / D_ext_isol)
R_sol = 1.0 / (S * k_sol)

R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso + R_sol
UA = 1.0 / R_tot

print(f"Profondeur z = {z:.2f} m | R_tot = {R_tot:.6e} K/W | UA = {UA:.2f} W/K")


# ==============================================================================
# 5. IMPORTATION DES TEMPÉRATURES EXTÉRIEURES
# ==============================================================================
def importer_temperatures(chemin_fichier, nom_colonne=None, feuille=0):
    df = (
        pd.read_csv(chemin_fichier)
        if chemin_fichier.lower().endswith(".csv")
        else pd.read_excel(chemin_fichier, sheet_name=feuille)
    )
    if nom_colonne is None:
        mots_cles = ["temp", "t_air", "t_ext", "dry bulb", "°c", "c)"]
        candidats = [
            col
            for col in df.columns
            if any(mot in str(col).lower() for mot in mots_cles)
        ]
        if not candidats:
            raise ValueError(f"Colonne introuvable. Colonnes : {list(df.columns)}")
        nom_colonne = candidats[0]
    serie_temp = (
        pd.to_numeric(df[nom_colonne], errors="coerce")
        .interpolate(method="linear")
        .bfill()
        .ffill()
    )
    return serie_temp.to_numpy(dtype=float)


T_inf_liste = importer_temperatures("weather_data_52038.xlsx")

# ==============================================================================
# 6. CONFIGURATION 1 : CONDUITE ENFOUIE SANS TRAÇAGE (CHAUFFAGE À LA STATION)
# ==============================================================================
T_eau_in_liste = []
T_lac_liste = []
Q_kW_liste = []
litres_chaudiere_liste = []
litres_diesel_liste = []

for T_inf in T_inf_liste:
    T_lac_h = max(T_eau_lac, T_inf)
    T_eau_in = T_inf + (T_eau_out - T_inf) * np.exp(UA / (m_dot * cp))
    Q_kW = max(0.0, m_dot * cp * (T_eau_in - T_lac_h)) / 1000.0

    T_lac_liste.append(T_lac_h)
    T_eau_in_liste.append(T_eau_in)
    Q_kW_liste.append(Q_kW)
    litres_chaudiere_liste.append(Q_kW / (eta_chaudiere * PCI_kWh_L))
    litres_diesel_liste.append(Q_kW / (eta_centrale_diesel * PCI_kWh_L))

# Chute de température le long des 5,3 km à chaque heure [°C]
delta_T_conduite_liste = [T_eau_in - T_eau_out for T_eau_in in T_eau_in_liste]

# Valeur maximale et index correspondant au pire froid
delta_T_max = max(delta_T_conduite_liste)
idx_pire = delta_T_conduite_liste.index(delta_T_max)

T_inf_pire = T_inf_liste[idx_pire]
T_in_pire = T_eau_in_liste[idx_pire]

print("\n--- VÉRIFICATION CRITÈRE GUIDE T.N.-O. (Cible : 2.5 °C à 5.0 °C) ---")
print(f"Delta T max le long de la conduite : {delta_T_max:.2f} °C")
print(
    f"Survenu à T_inf min                : {T_inf_pire:.2f} °C (T_eau_in = {T_in_pire:.2f} °C -> T_eau_out = {T_eau_out:.1f} °C)"
)

# ==============================================================================
# 7. CONFIGURATION 2 : CONDUITE ENFOUIE AVEC TRAÇAGE THERMIQUE ÉLECTRIQUE
# ==============================================================================
# Le câble est posé entre le tuyau PEHD et l'isolant PU :
R_ext_tracage = R_cond_iso + R_sol
UA_tracage = 1.0 / R_ext_tracage

T_cible_tracage = 1.0  # Température maintenue le long du tuyau [°C]

Q_tracage_kW_liste = []
litres_diesel_tracage_liste = []

for T_inf in T_inf_liste:
    Q_pertes_W = max(0.0, UA_tracage * (T_cible_tracage - T_inf))
    T_lac_h = max(T_eau_lac, T_inf)
    Q_chauff_eau_W = max(0.0, m_dot * cp * (T_eau_out - T_lac_h))

    # Puissance totale que le câble chauffant doit fournir [kW]
    Q_tracage_kW = (Q_pertes_W + Q_chauff_eau_W) / 1000.0

    Q_tracage_kW_liste.append(Q_tracage_kW)
    litres_diesel_tracage_liste.append(Q_tracage_kW / (eta_centrale_diesel * PCI_kWh_L))

# ==============================================================================
# 8. SYNTHÈSE DES RÉSULTATS
# ==============================================================================
nb_heures_2ans = (
    8784 + 8760
)  # 2024 bissextile (366 j * 24 h) + 2025 (365 j * 24 h) = 17 544 h

# 1. Calculs annuels SANS traçage (sur 2024-2025 complet)
E_an_sans = np.sum(Q_kW_liste[:nb_heures_2ans]) / 2000.0
L_chaud_an = np.sum(litres_chaudiere_liste[:nb_heures_2ans]) / 2.0
L_dies_sans_an = np.sum(litres_diesel_liste[:nb_heures_2ans]) / 2.0

# 2. Calculs annuels AVEC traçage (sur 2024-2025 complet)
E_an_trac = np.sum(Q_tracage_kW_liste[:nb_heures_2ans]) / 2000.0
L_dies_trac_an = np.sum(litres_diesel_tracage_liste[:nb_heures_2ans]) / 2.0

# Puissance linéique max du câble [W/m] (calculée sur toute la période 2024-2026)
W_par_m_max = (max(Q_tracage_kW_liste) * 1000.0) / L

print(f"\n=== RÉSULTATS : CONDUITE ENFOUIE SANS TRAÇAGE (z = {z:.2f} m) ===")
print(f"Puissance max requise (pire cas 2024-2026) : {max(Q_kW_liste):.2f} kW")
print(f"Énergie thermique annuelle (2024-2025)     : {E_an_sans:.2f} MWh/an")
print(f"Carburant annuel chaudière (η = 82 %)      : {L_chaud_an:.0f} L/an")
print(f"Carburant annuel centrale diésel (η = 40%) : {L_dies_sans_an:.0f} L/an")

print(f"\n=== RÉSULTATS : CONDUITE ENFOUIE AVEC TRAÇAGE (z = {z:.2f} m) ===")
print(f"UA traçage (isolant + sol)                 : {UA_tracage:.2f} W/K")
print(
    f"Puissance max totale du câble (2024-2026)  : {max(Q_tracage_kW_liste):.2f} kW ({W_par_m_max:.2f} W/m)"
)
print(f"Énergie électrique annuelle (2024-2025)    : {E_an_trac:.2f} MWh/an")
print(f"Carburant annuel centrale diésel (η = 40%) : {L_dies_trac_an:.0f} L/an")

# ==============================================================================
# 9. GRAPHIQUES CHRONOLOGIQUES MOIS PAR MOIS — CAS SANS TRAÇAGE
# ==============================================================================
dates = pd.date_range(start="2024-01-01 00:00:00", periods=len(T_inf_liste), freq="h")

fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 11), sharex=True, dpi=150)

# --- 1. Température extérieure T_inf ---
ax1.plot(
    dates,
    T_inf_liste,
    color="#1f77b4",
    linewidth=0.8,
    label="$T_{\\infty}$ (Air extérieur)",
)
ax1.axhline(
    0.0,
    color="black",
    linestyle=":",
    linewidth=1.0,
    label="Point de congélation (0 °C)",
)
ax1.set_ylabel("$T_{\\infty}$ [°C]", fontweight="bold")
ax1.set_title(
    f"Simulation horaire — Conduite enfouie SANS traçage à z = {z:.2f} m (Puvirnituq, L = 5,3 km)",
    fontweight="bold",
)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right", fontsize=9)

# --- 2. Température d'entrée requise T_eau_in ---
ax2.plot(
    dates, T_eau_in_liste, color="#d62728", linewidth=1.0, label="$T_{eau,in}$ requise"
)
ax2.plot(
    dates,
    T_lac_liste,
    color="gray",
    linestyle="--",
    linewidth=1.1,
    label=f"$T_{{lac}}$ = max({T_eau_lac} °C ; $T_{{\\infty}}$)",
)
ax2.set_ylabel("$T_{eau,in}$ [°C]", fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper right", fontsize=9)

# --- 3. Puissance thermique requise Q ---
ax3.plot(
    dates,
    Q_kW_liste,
    color="#ff7f0e",
    linewidth=1.0,
    label="Puissance thermique $Q$ [kW]",
)
ax3.set_ylabel("Puissance $Q$ [kW]", fontweight="bold")
ax3.grid(True, linestyle="--", alpha=0.5)
ax3.legend(loc="upper right", fontsize=9)

# --- 4. Consommation de carburant [L/h] ---
ax4.plot(
    dates,
    litres_chaudiere_liste,
    color="#2ca02c",
    linewidth=0.9,
    label="Chaudière mazout station (η = 82 %)",
)
ax4.plot(
    dates,
    litres_diesel_liste,
    color="#9467bd",
    linewidth=0.9,
    alpha=0.75,
    label="Centrale diésel (η = 40 %)",
)
ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
ax4.set_xlabel("Mois (2024 - 2026)", fontweight="bold")
ax4.grid(True, linestyle="--", alpha=0.5)
ax4.legend(loc="upper right", fontsize=9)

# Formatage mois par mois sur l'axe des X
ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax4.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("simulation_sans_tracage_mois_par_mois.png", dpi=300)
plt.show(block=False)

# ==============================================================================
# 10. GRAPHIQUES CHRONOLOGIQUES MOIS PAR MOIS — CAS AVEC TRAÇAGE THERMIQUE
# ==============================================================================
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 11), sharex=True, dpi=150)

# --- 1. Température extérieure T_inf ---
ax1.plot(
    dates,
    T_inf_liste,
    color="#1f77b4",
    linewidth=0.8,
    label="$T_{\\infty}$ (Air extérieur)",
)
ax1.axhline(
    0.0,
    color="black",
    linestyle=":",
    linewidth=1.0,
    label="Point de congélation (0 °C)",
)
ax1.set_ylabel("$T_{\\infty}$ [°C]", fontweight="bold")
ax1.set_title(
    f"Simulation horaire — Conduite enfouie AVEC traçage électrique à z = {z:.2f} m (Puvirnituq, L = 5,3 km)",
    fontweight="bold",
)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right", fontsize=9)

# --- 2. Température de l'eau maintenue dans la conduite ---
T_eau_maintenue_liste = [
    max(T_cible_tracage, T_inf) if T_inf > T_cible_tracage else T_cible_tracage
    for T_inf in T_inf_liste
]
ax2.plot(
    dates,
    T_eau_maintenue_liste,
    color="#d62728",
    linewidth=1.0,
    label=f"$T_{{eau}}$ maintenue par le câble (cible = {T_cible_tracage} °C)",
)
ax2.plot(
    dates,
    T_lac_liste,
    color="gray",
    linestyle="--",
    linewidth=1.1,
    label=f"$T_{{lac}}$ = max({T_eau_lac} °C ; $T_{{\\infty}}$)",
)
ax2.set_ylabel("$T_{eau}$ conduite [°C]", fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper right", fontsize=9)

# --- 3. Puissance électrique requise pour le traçage Q_tracage ---
ax3.plot(
    dates,
    Q_tracage_kW_liste,
    color="#ff7f0e",
    linewidth=1.0,
    label="Puissance électrique traçage $Q_{traçage}$ [kW]",
)
ax3.set_ylabel("Puissance $Q$ [kW]", fontweight="bold")
ax3.grid(True, linestyle="--", alpha=0.5)
ax3.legend(loc="upper right", fontsize=9)

# --- 4. Consommation de carburant à la centrale diésel [L/h] ---
ax4.plot(
    dates,
    litres_diesel_tracage_liste,
    color="#9467bd",
    linewidth=0.9,
    label="Centrale diésel Hydro-Québec (η = 40 %)",
)
ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
ax4.set_xlabel("Mois (2024 - 2026)", fontweight="bold")
ax4.grid(True, linestyle="--", alpha=0.5)
ax4.legend(loc="upper right", fontsize=9)

# Formatage mois par mois sur l'axe des X
ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax4.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("simulation_avec_tracage_mois_par_mois.png", dpi=300)
plt.show()
