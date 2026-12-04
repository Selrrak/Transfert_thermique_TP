from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import units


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
