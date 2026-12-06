from dataclasses import dataclass

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from params import TEMP_RIV_SUMMER, TEMP_RIV_WINTER
from units import ureg


def get_river_temperature(dates):
    T_mean = (TEMP_RIV_SUMMER + TEMP_RIV_WINTER) / 2
    T_amplitude = (TEMP_RIV_SUMMER - TEMP_RIV_WINTER) / 2
    period = 365.25
    day_of_year = dates.dt.dayofyear.to_numpy()
    minimum_day = 59  # February 28, non-leap year

    T_river = T_mean - T_amplitude * np.cos(
        2 * np.pi * (day_of_year - minimum_day) / period
    )

    return T_river


def get_water_props(T_C, P=101325):
    T_C = ureg.Quantity(T_C, ureg.degC)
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
