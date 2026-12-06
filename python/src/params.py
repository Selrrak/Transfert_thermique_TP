from dataclasses import dataclass, field

HOURS_PER_YEAR = 365 * 24
TEMP_RIV_WINTER = 0.5  # deg C
TEMP_RIV_SUMMER = 7  # deg C
WIND_DIRECTIONALITY_TRESHOLD = 0.2  # [-]


@dataclass(frozen=True)
class Soil:
    k: float = 2.0  # W/(m K)
    rho: float = 1_800.0  # kg/m³
    cp: float = 1_000.0  # J/(kg K)


@dataclass(frozen=True)
class Conduite:
    z: float = 0.75  # m
    L: float = 5_300  # m
    Di: float = 0.15  # m
    DR: float = 17.0  # Dimension ratio
    V_dot_jour: float = 950.0  # m3/jour
    k_pehd: float = 0.45  # w/mK
    k_isol: float = 0.025  # w/mK
    e_isol: float = 0.05  # m
    Do_isol: float = field(init=False)  # m
    e: float = field(init=False)  # m
    Do: float = field(init=False)  # m
    V_dot: float = field(init=False)  # m^3/s

    def __post_init__(self):
        object.__setattr__(self, "e", self.Di / (self.DR - 2.0))
        object.__setattr__(self, "Do", self.Di + 2 * self.e)
        object.__setattr__(self, "Do_isol", self.Do + 2 * self.e_isol)
        object.__setattr__(self, "V_dot", self.V_dot_jour / 86_400.0)


@dataclass(frozen=True)
class Snow:
    rho: float = 0.6  # g/cm^3
    k: float = 10 ** (2.652 * (0.6) - 1.65)  # W/(m K)
    depth: float = 0.1  # m


@dataclass(frozen=True)
class Chauffage:
    eta_centrale_diesel: float = 0.4
    eta_chaudiere: float = 0.82
    PCI: float = 10.72  # KWh/L
    T_eau_out = 1.0  # C
    T_m = 1.5  # C
