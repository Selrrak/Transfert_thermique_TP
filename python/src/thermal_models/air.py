from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI
from numpy.typing import NDArray

from units import ureg


@dataclass(frozen=True)
class AirProps:
    rho: float | NDArray
    cp: float | NDArray
    mu: float | NDArray
    k: float | NDArray
    Pr: float | NDArray


def get_air_props(T_C: float, P_pa: float) -> AirProps:
    T_K = ureg.Quantity(T_C, ureg.degC).to("kelvin").magnitude

    return AirProps(
        rho=PropsSI("D", "T", T_K, "P", P_pa, "Air"),
        cp=PropsSI("C", "T", T_K, "P", P_pa, "Air"),
        mu=PropsSI("V", "T", T_K, "P", P_pa, "Air"),
        k=PropsSI("L", "T", T_K, "P", P_pa, "Air"),
        Pr=PropsSI("PRANDTL", "T", T_K, "P", P_pa, "Air"),
    )


def get_air_props_vectorized(T_C, P_pa):
    props = [get_air_props(T, P) for T, P in zip(T_C, P_pa)]

    return AirProps(
        rho=np.array([p.rho for p in props]),
        cp=np.array([p.cp for p in props]),
        mu=np.array([p.mu for p in props]),
        k=np.array([p.k for p in props]),
        Pr=np.array([p.Pr for p in props]),
    )
