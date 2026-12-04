from dataclasses import dataclass

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from units import ureg


def get_river_temperature(dates):
    dates = pd.Series(dates)

    # Reference dates and temperatures
    reference_dates = pd.to_datetime(
        [
            "2024-01-15",
            "2024-07-15",
            "2025-01-15",
            "2025-07-15",
            "2026-01-15",
            "2026-07-15",
            "2027-01-15",
        ]
    )
    # température de 0.5 degré au plus froid en hiver, et 7 degré l'été
    reference_temps = np.array([0.5, 7.0, 0.5, 7.0, 0.5, 7.0, 0.5])

    # Convert timestamps to numerical values
    x = dates.astype("int64").to_numpy()
    xp = reference_dates.astype("int64").to_numpy()

    # interpolation
    return np.interp(x, xp, reference_temps)


def get_water_props(T_C, P=101325):
    T_C = T_C * ureg.degC
    T_K = T_C.to("kelvin")
    Tm = T_K.magnitude
    rho_eau = PropsSI("D", "T", Tm, "P", P, "Water")
    cp_eau = PropsSI("C", "T", Tm, "P", P, "Water")
    mu_eau = PropsSI("V", "T", Tm, "P", P, "Water")
    k_eau = PropsSI("L", "T", Tm, "P", P, "Water")
    Pr_eau = PropsSI("PRANDTL", "T", Tm, "P", P, "Water")

    @dataclass(frozen=True)
    class props:
        rho: float = rho_eau
        cp: float = cp_eau
        mu: float = mu_eau
        k: float = k_eau
        Pr: float = Pr_eau

    return props
