import numpy as np

from params import Chauffage, Conduite
from thermal_models import water


def Compute_ua():
    conduite = Conduite()
    chauffage = Chauffage()
    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    Re_D = (4.0 * m_dot) / (np.pi * conduite.Di * eau.mu)
    Nu = 0.023 * (Re_D**0.8) * (eau.Pr**0.3)
    h_eau = (Nu * eau.k) / conduite.Di

    R_conv_eau = 1.0 / (h_eau * np.pi * conduite.Di * conduite.L)
    R_cond_HDPE = np.log(conduite.Do / conduite.Di) / (
        2.0 * np.pi * conduite.L * conduite.k_pehd
    )
    R_cond_iso = np.log(conduite.Do_isol / conduite.Do) / (
        2.0 * np.pi * conduite.L * conduite.k_isol
    )

    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso
    UA = 1.0 / R_tot
    return UA
