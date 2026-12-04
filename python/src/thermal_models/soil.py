from pathlib import Path

import numpy as np
import pandas as pd

from params import Snow, Soil
from units import ureg


def compute_convection_coefficient(v):
    h = 10.45 - v + 10 * v ** (1 / 2)  # kcal / (m² · hour · °C)
    h_si = h * ureg.kilocalorie / ureg.meter**2 / ureg.hour / ureg.delta_degC
    h = h_si.to("watt / meter**2 / kelvin").magnitude
    return h


def effective_convection(h, snow_depth, snow_k=0.2):
    R_air = 1 / h
    R_snow = snow_depth / snow_k

    return 1 / (R_air + R_snow)


import numpy as np

from units import ureg


def calculate_soil_temperature(
    T_air,
    wind_speed,
    T_initial=-15.0,
    depth=5.0,
    dz=0.05,
    dt_weather=3600.0,
):
    """
    Calculate transient soil temperatures using 1D explicit finite differences.

    Parameters
    ----------
    T_air : array
        Hourly air temperatures [°C].
    wind_speed : array
        Hourly wind speeds [m/s].
    T_initial : float
        Initial uniform soil temperature [°C].
    depth : float
        Total simulated soil depth [m].
    dz : float
        Spatial discretization [m].
    dt_weather : float
        Weather data timestep [s].
    k_soil : float
        Soil thermal conductivity [W/(m K)].
    rho_soil : float
        Soil density [kg/m³].
    cp_soil : float
        Soil specific heat [J/(kg K)].

    Returns
    -------
    z : ndarray
        Depth coordinates [m].
    T_history : ndarray
        Soil temperature at every depth and weather timestep [°C].
    """

    T_air = np.asarray(T_air, dtype=float)
    wind_speed = np.asarray(wind_speed, dtype=float)

    if T_air.shape != wind_speed.shape:
        raise ValueError("Air temperature and wind arrays must have equal lengths.")

    if not np.all(np.isfinite(T_air)) or not np.all(np.isfinite(wind_speed)):
        raise ValueError("Weather arrays must not contain NaN or infinite values.")

    if np.any(wind_speed < 0):
        raise ValueError("Wind speed cannot be negative.")
    soil = Soil()
    snow = Snow()
    # Soil properties
    alpha = Soil.k / (Soil.rho * Soil.cp)

    # Spatial discretization
    n_nodes = round(depth / dz) + 1
    z = np.linspace(0, depth, n_nodes)
    dz = z[1] - z[0]

    # Initial temperature profile
    T = np.full(n_nodes, T_initial, dtype=float)

    # Engineering Toolbox convection correlation
    h1 = compute_convection_coefficient(wind_speed)
    h = effective_convection(h1, snow.depth, snow.k)
    # Determine stable internal timestep
    h_max = np.max(h)

    dt_diffusion = 0.45 * 0.5 * dz**2 / alpha

    dt_surface = 0.8 * soil.rho * soil.cp * dz / (2 * (h_max + soil.k / dz))

    dt_max = min(dt_diffusion, dt_surface)

    # Store temperature profile at every weather timestep
    T_history = np.empty((len(T_air) + 1, n_nodes))
    T_history[0] = T

    # Time integration
    for n in range(len(T_air)):

        n_substeps = int(np.ceil(dt_weather / dt_max))
        dt = dt_weather / n_substeps

        Fo = alpha * dt / dz**2

        for _ in range(n_substeps):

            T_new = T.copy()

            # Interior nodes
            T_new[1:-1] = T[1:-1] + Fo * (T[2:] - 2 * T[1:-1] + T[:-2])

            # Surface node: convection + conduction
            T_new[0] = T[0] + (2 * dt / (soil.rho * soil.cp * dz)) * (
                h[n] * (T_air[n] - T[0]) + soil.k / dz * (T[1] - T[0])
            )

            # Bottom node: insulated boundary (zero heat flux)
            T_new[-1] = T[-1] + 2 * Fo * (T[-2] - T[-1])

            T = T_new

        T_history[n + 1] = T

    return z, T_history


def export_soil_profile(z, T_history, time):
    depth_columns = {
        f"Temperature at {depth:.2f} m (°C)": T_history[1:, i]
        for i, depth in enumerate(z)
    }

    df_profile = pd.DataFrame(
        {
            "Date": time,
            **depth_columns,
        }
    )

    output_dir = Path(__file__).resolve().parents[2] / "results"
    output_dir.mkdir(exist_ok=True)
    df_profile.to_csv(output_dir / "soil_temperature_profile.csv", index=False)
