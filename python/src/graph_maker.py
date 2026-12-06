from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from params import Chauffage, Conduite

CONDUITE = Conduite()
CHAUFFAGE = Chauffage()


def plot_conduite_enfouie(dates, T_air, heat_station_results, heat_tracing_results):
    T_eau_in = heat_station_results["T_inlet"]
    T_riv = heat_station_results["T_river"]
    T_soil = heat_station_results["T_soil"]
    Q_kW = heat_station_results["Q_station"]
    chaud_cons = heat_station_results["fuel_cons_chaudiere"]
    diesel_cons = heat_station_results["fuel_cons_diesel"]
    T_cible = CHAUFFAGE.T_eau_out
    Q_tracage_kW = heat_tracing_results["Q_tracage"]
    T_out_natural = heat_tracing_results["T_out_natural"]
    Q_ext_kW = heat_tracing_results["Q_out"]
    Q_eau_kW = heat_tracing_results["Q_water"]

    diesel_cons_tracage = heat_tracing_results["fuel_consumption"]

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(14, 11), sharex=True, dpi=150
    )
    # --- 1. Température extérieure T_inf ---
    ax1.plot(
        dates,
        T_air,
        color="#1f77b4",
        linewidth=0.8,
        label="$T_{\\infty}$ (Air extérieur)",
    )
    ax1.plot(
        dates,
        T_soil,
        color="#F54927",
        linewidth=0.8,
        label="$T_{soil}$ à z = 0.75 m",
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
        f"Simulation horaire — Conduite enfouie SANS traçage à z = {CONDUITE.z:.2f} m (Puvirnituq, L = 5,3 km)",
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)
    # --- 2. Température d'entrée requise T_eau_in ---
    ax2.plot(dates, T_eau_in, color="#d62728", linewidth=1.0, label="$T_{in,cible}$ ")
    ax2.plot(
        dates,
        T_riv,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"$T_{{riv(in,nat)}}$",
    )
    ax2.set_ylabel("$T_{eau,in}$ [°C]", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)
    # --- 3. Puissance thermique requise Q ---
    ax3.plot(
        dates,
        Q_kW,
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
        chaud_cons,
        color="#2ca02c",
        linewidth=0.9,
        label="Chaudière mazout station (η = 82 %)",
    )
    ax4.plot(
        dates,
        diesel_cons,
        color="#9467bd",
        linewidth=0.9,
        alpha=0.75,
        label="Centrale diésel (η = 40 %)",
    )
    ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
    ax4.set_xlabel("Mois (2023 - 2026)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=9)

    # Formatage mois par mois sur l'axe des X
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax4.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    output_dir = Path(__file__).resolve().parents[1] / "results" / "burried"
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "simulation_sans_tracage_mois_par_mois.png", dpi=300)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(14, 11), sharex=True, dpi=150
    )

    # --- 1. Température extérieure T_inf ---
    ax1.plot(
        dates,
        T_air,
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
        f"Simulation horaire — Conduite enfouie AVEC traçage électrique à z = {CONDUITE.z:.2f} m (Puvirnituq, L = 5,3 km)",
        fontweight="bold",
    )
    ax1.plot(
        dates,
        T_soil,
        color="#F54927",
        linewidth=0.8,
        label="$T_{soil}$ à z = 0.75 m",
    )
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # --- 2. Température de l'eau maintenue dans la conduite ---
    ax2.plot(
        dates,
        np.ones(len(T_riv)) * T_cible,
        color="#d62728",
        linewidth=1.0,
        label=f"$T_{{out\\,,cible}}$",
    )
    ax2.plot(
        dates,
        T_out_natural,
        color="#133470",
        linewidth=1.0,
        label=f"$T_{{out\\,,nat}}$",
    )
    ax2.plot(
        dates,
        T_riv,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"$T_{{riv(in)}}$",
    )
    ax2.set_ylabel("$T_{eau}$ conduite [°C]", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)

    # --- 3. Puissance électrique requise pour le traçage Q_tracage ---
    ax3.plot(
        dates,
        Q_tracage_kW,
        color="#ff7f0e",
        linewidth=1.0,
        label="Puissance thermique traçage $Q_{traçage}$ [kW]",
    )
    ax3.set_ylabel("Puissance $Q$ [kW]", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=9)

    # --- 4. Consommation de carburant à la centrale diésel [L/h] ---
    ax4.plot(
        dates,
        diesel_cons_tracage,
        color="#9467bd",
        linewidth=0.9,
        label="Centrale diésel Hydro-Québec (η = 40 %)",
    )
    ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
    ax4.set_xlabel("Mois (2023 - 2026)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=9)

    # Formatage mois par mois sur l'axe des X
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax4.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "simulation_avec_tracage_mois_par_mois.png", dpi=300)


def plot_conduite_hors_terre(dates, T_air, heat_station_results, heat_tracing_results):
    T_eau_in = heat_station_results["T_inlet"]
    T_riv = heat_station_results["T_river"]
    Q_kW = heat_station_results["Q_station"]
    chaud_cons = heat_station_results["fuel_cons_chaudiere"]
    diesel_cons = heat_station_results["fuel_cons_diesel"]
    T_cible = CHAUFFAGE.T_eau_out
    Q_tracage_kW = heat_tracing_results["Q_tracage"]
    T_out_natural = heat_tracing_results["T_out_natural"]

    diesel_cons_tracage = heat_tracing_results["fuel_consumption"]

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(14, 11), sharex=True, dpi=150
    )
    # --- 1. Température extérieure T_inf ---
    ax1.plot(
        dates,
        T_air,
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
        f"Simulation horaire — Conduite enfouie SANS traçage à z = {CONDUITE.z:.2f} m (Puvirnituq, L = 5,3 km)",
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)
    # --- 2. Température d'entrée requise T_eau_in ---
    ax2.plot(dates, T_eau_in, color="#d62728", linewidth=1.0, label="$T_{in,cible}$ ")
    ax2.plot(
        dates,
        T_riv,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"$T_{{riv(in,nat)}}$",
    )
    ax2.set_ylabel("$T_{eau,in}$ [°C]", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)
    # --- 3. Puissance thermique requise Q ---
    ax3.plot(
        dates,
        Q_kW,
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
        chaud_cons,
        color="#2ca02c",
        linewidth=0.9,
        label="Chaudière mazout station (η = 82 %)",
    )
    ax4.plot(
        dates,
        diesel_cons,
        color="#9467bd",
        linewidth=0.9,
        alpha=0.75,
        label="Centrale diésel (η = 40 %)",
    )
    ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
    ax4.set_xlabel("Mois (2023 - 2026)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=9)

    # Formatage mois par mois sur l'axe des X
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax4.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    output_dir = Path(__file__).resolve().parents[1] / "results" / "above_ground"
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "simulation_sans_tracage_mois_par_mois.png", dpi=300)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4, 1, figsize=(14, 11), sharex=True, dpi=150
    )

    # --- 1. Température extérieure T_inf ---
    ax1.plot(
        dates,
        T_air,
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
        f"Simulation horaire — Conduite enfouie AVEC traçage électrique à z = {CONDUITE.z:.2f} m (Puvirnituq, L = 5,3 km)",
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # --- 2. Température de l'eau maintenue dans la conduite ---
    ax2.plot(
        dates,
        np.ones(len(T_riv)) * T_cible,
        color="#d62728",
        linewidth=1.0,
        label=f"$T_{{out\\,,cible}}$",
    )
    ax2.plot(
        dates,
        T_out_natural,
        color="#133470",
        linewidth=1.0,
        label=f"$T_{{out\\,,nat}}$",
    )
    ax2.plot(
        dates,
        T_riv,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"$T_{{riv(in)}}$",
    )
    ax2.set_ylabel("$T_{eau}$ conduite [°C]", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)

    # --- 3. Puissance électrique requise pour le traçage Q_tracage ---
    ax3.plot(
        dates,
        Q_tracage_kW,
        color="#ff7f0e",
        linewidth=1.0,
        label="Puissance thermique traçage $Q_{traçage}$ [kW]",
    )
    ax3.set_ylabel("Puissance $Q$ [kW]", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=9)

    # --- 4. Consommation de carburant à la centrale diésel [L/h] ---
    ax4.plot(
        dates,
        diesel_cons_tracage,
        color="#9467bd",
        linewidth=0.9,
        label="Centrale diésel Hydro-Québec (η = 40 %)",
    )
    ax4.set_ylabel("Carburant [L/h]", fontweight="bold")
    ax4.set_xlabel("Mois (2023 - 2026)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=9)

    # Formatage mois par mois sur l'axe des X
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax4.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "simulation_avec_tracage_mois_par_mois.png", dpi=300)
