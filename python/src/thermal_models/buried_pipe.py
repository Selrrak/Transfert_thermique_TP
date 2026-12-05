import numpy as np

from params import Chauffage, Conduite
from thermal_models import water


def compute_resistances(conduite: Conduite, m_dot, eau):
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

    return R_conv_eau, R_cond_HDPE, R_cond_iso


def compute_ua(conduite: Conduite, m_dot, eau):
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


def compute_heater_cons(T_eau_in, T_riv, m_dot, eau, etas, PCI):
    eta_chaudiere, eta_centrale_diesel = etas
    Q_kW = np.maximum(0.0, m_dot * eau.cp * (T_eau_in - T_riv)) / 1000.0
    boiler_fuel_rate_lh = Q_kW / (eta_chaudiere * PCI)
    diesel_fuel_rate_lh = Q_kW / (eta_centrale_diesel * PCI)
    return (boiler_fuel_rate_lh, diesel_fuel_rate_lh)


def compute_inlet_temp(T_soil, T_eau_out, UA, m_dot, eau_cp):
    T_eau_in = T_soil + (T_eau_out - T_soil) * np.exp(UA / (m_dot * eau_cp))
    return T_eau_in


def find_worse_temp_drop(T_in, T_out):
    delta_T = np.asarray(T_in) - np.asarray(T_out)
    idx = np.argmax(delta_T)
    return delta_T[idx], idx


def station_heating_sim(
    conduite: Conduite, chauffage: Chauffage, soil_depth, T_soil_profile, dates
):
    T_riv = water.get_river_temperature(dates)
    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    R_conv_eau, R_cond_HDPE, R_cond_iso = compute_resistances(conduite, m_dot, eau)
    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso
    ua = 1.0 / R_tot

    soil_idx = np.argmin(np.abs(soil_depth - conduite.z))
    T_soil = T_soil_profile[:, soil_idx]
    T_in = compute_inlet_temp(T_soil, chauffage.T_eau_out, ua, m_dot, eau.cp)
    etas = (chauffage.eta_chaudiere, chauffage.eta_centrale_diesel)
    fuel_cons = compute_heater_cons(T_in, T_riv, m_dot, eau, etas, chauffage.PCI)
    delta_T_max = find_worse_temp_drop(T_in, chauffage.T_eau_out)
    return {
        "T_river": T_riv,
        "T_soil": T_soil,
        "T_inlet": T_in,
        "fuel_consumption": fuel_cons,
        "max_temp_drop": delta_T_max,
    }


def heat_tracing_sim(
    conduite: Conduite, chauffage: Chauffage, soil_depth, T_soil_profile, dates
):
    T_cible = chauffage.T_eau_out

    T_riv = water.get_river_temperature(dates)

    soil_idx = np.argmin(np.abs(soil_depth - conduite.z))
    T_soil = T_soil_profile[:, soil_idx]

    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot

    # Thermal resistances
    R_conv_eau, R_cond_HDPE, R_cond_iso = compute_resistances(conduite, m_dot, eau)

    R_in = R_conv_eau + R_cond_HDPE
    R_out = R_cond_iso

    # Power required to heat incoming water
    Q_water = np.maximum(0.0, m_dot * eau.cp * (T_cible - T_riv))

    # Cable temperature
    T_cable = T_cible + Q_water * R_in

    # Heat losses toward the surrounding soil
    Q_out = np.maximum(0.0, (T_cable - T_soil) / R_out)

    # Total electrical heating power
    Q_cable = Q_water + Q_out

    Q_tracage_kW = Q_cable / 1000.0

    fuel_cons = Q_tracage_kW / (chauffage.eta_centrale_diesel * chauffage.PCI)

    return {
        "T_river": T_riv,
        "T_soil": T_soil,
        "T_cable": T_cable,
        "Q_water": Q_water,
        "Q_out": Q_out,
        "Q_cable": Q_cable,
        "fuel_consumption": fuel_cons,
    }
