from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import units
from params import WIND_DIRECTIONALITY_TRESHOLD


def load_data():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    data_path = PROJECT_ROOT.parent / "data" / "weather_data_52038.xlsx"
    df = pd.read_excel(data_path)
    return df


def get_time(weather_df):
    t = weather_df["Date/Time (LST)"]
    return t


def get_air_temp(weather_df):
    T_air = weather_df["Temp (°C)"]
    t = get_time(weather_df)
    # Pour combler les trous dans la prise de mesure, on met la moyenne de la même heure les autres années
    T_mean = weather_df.groupby([t.dt.month, t.dt.day, t.dt.hour])[
        "Temp (°C)"
    ].transform("mean")
    T_filled = T_air.fillna(T_mean)
    return T_filled


def get_wind_speed(weather_df):
    V_inf = weather_df["Wind Spd (km/h)"]
    t = get_time(weather_df)
    # Pour combler les trous dans la prise de mesure, on met la moyenne de la même heure les autres années
    V_mean = weather_df.groupby([t.dt.month, t.dt.day, t.dt.hour])[
        "Wind Spd (km/h)"
    ].transform("mean")
    V_filled = V_inf.fillna(V_mean)
    kmh_to_ms = units.conversion_factor("km/hour", "meter/second")
    V_filled = V_filled * kmh_to_ms
    # interpolation pour les heures sans aucune donnés de vent
    V_filled = V_filled.interpolate(method="linear")
    return V_filled


def get_air_pressure(weather_df):
    p_atm = weather_df["Stn Press (kPa)"]
    t = get_time(weather_df)
    # Pour combler les trous dans la prise de mesure, on met la moyenne de la même heure les autres années
    p_mean = weather_df.groupby([t.dt.month, t.dt.day, t.dt.hour])[
        "Stn Press (kPa)"
    ].transform("mean")
    p_atm_filled = p_atm.fillna(p_mean)
    kpa_to_pa = 1_000.0
    p_atm_filled = p_atm_filled * kpa_to_pa
    # interpolation pour les heures sans aucune donnés de pression
    p_atm_filled = p_atm_filled.interpolate(method="linear")
    return p_atm_filled


def get_wind_direction(weather_df):
    theta = weather_df["Wind Dir (10s deg)"] * 10
    t = get_time(weather_df)

    # Convert historical directions to Cartesian components
    theta_rad = np.deg2rad(theta)
    sin_theta = np.sin(theta_rad)
    cos_theta = np.cos(theta_rad)

    # Historical circular means for the same month/day/hour
    groups = [t.dt.month, t.dt.day, t.dt.hour]

    sin_mean = sin_theta.groupby(groups).transform("mean")
    cos_mean = cos_theta.groupby(groups).transform("mean")

    # Resultant length: measures directional consistency
    R = np.sqrt(sin_mean**2 + cos_mean**2)

    # Reconstruct historical circular mean
    theta_mean = np.rad2deg(np.arctan2(sin_mean, cos_mean)) % 360

    # Fill missing directions
    theta_filled = theta.copy()

    missing = theta_filled.isna()
    reliable = R > WIND_DIRECTIONALITY_TRESHOLD

    # for unreliable mean direction, we assume theta = 90 deg
    theta_filled.loc[missing & reliable] = theta_mean.loc[missing & reliable]
    theta_filled.loc[missing & ~reliable] = 90.0

    # Circular interpolation for any remaining missing values
    theta_rad = np.deg2rad(theta_filled)

    sin_filled = np.sin(theta_rad).interpolate(method="linear")
    cos_filled = np.cos(theta_rad).interpolate(method="linear")

    theta_filled = np.arctan2(sin_filled, cos_filled) % (2 * np.pi)

    return theta_filled
