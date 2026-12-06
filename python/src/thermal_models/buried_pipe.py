import numpy as np

from params import HOURS_PER_YEAR, Chauffage, Conduite
from thermal_models import soil, water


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


def compute_heater_cons(T_eau_in, T_riv, m_dot, eau, etas, PCI):
    eta_chaudiere, eta_centrale_diesel = etas
    Q_kW = np.maximum(0.0, m_dot * eau.cp * (T_eau_in - T_riv)) / 1000.0
    boiler_fuel_rate_lh = Q_kW / (eta_chaudiere * PCI)
    diesel_fuel_rate_lh = Q_kW / (eta_centrale_diesel * PCI)
    return (Q_kW, boiler_fuel_rate_lh, diesel_fuel_rate_lh)


def compute_inlet_temp(T_soil, T_eau_out, UA, m_dot, eau_cp):
    T_eau_in = T_soil + (T_eau_out - T_soil) * np.exp(UA / (m_dot * eau_cp))
    return T_eau_in


def compute_outlet_temp(T_soil, T_eau_in, UA, m_dot, eau_cp):
    T_eau_out = T_soil + (T_eau_in - T_soil) * np.exp(-UA / (m_dot * eau_cp))

    return T_eau_out


def find_worse_temp_drop(T_in, T_out):
    delta_T = np.asarray(T_in) - np.asarray(T_out)
    idx = np.argmax(delta_T)
    return delta_T[idx], idx


def station_heating_sim(conduite: Conduite, chauffage: Chauffage, T_soil, T_riv):
    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    R_conv_eau, R_cond_HDPE, R_cond_iso = compute_resistances(conduite, m_dot, eau)
    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso
    ua = 1.0 / R_tot

    T_in = compute_inlet_temp(T_soil, chauffage.T_eau_out, ua, m_dot, eau.cp)
    etas = (chauffage.eta_chaudiere, chauffage.eta_centrale_diesel)
    Q_kW, chaud_cons, diesel_cons = compute_heater_cons(
        T_in, T_riv, m_dot, eau, etas, chauffage.PCI
    )
    delta_T_max = find_worse_temp_drop(T_in, chauffage.T_eau_out)
    return {
        "T_river": T_riv,
        "T_soil": T_soil,
        "T_inlet": T_in,
        "Q_station": Q_kW,
        "fuel_cons_chaudiere": chaud_cons,
        "fuel_cons_diesel": diesel_cons,
        "max_temp_drop": delta_T_max,
    }


def heat_tracing_sim(conduite: Conduite, chauffage: Chauffage, T_soil, T_riv):
    T_cible = chauffage.T_eau_out

    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    C_dot = m_dot * eau.cp

    # Thermal resistances
    R_conv_eau, R_cond_HDPE, R_cond_iso = compute_resistances(conduite, m_dot, eau)

    R_in = R_conv_eau + R_cond_HDPE

    R_out = R_cond_iso

    # Calculate heat losses with tracing OFF
    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso
    UA = 1.0 / R_tot

    T_out_natural = compute_outlet_temp(T_soil, T_riv, UA, m_dot, eau.cp)

    # Determine whether tracing is necessary
    heating_required = T_out_natural < T_cible
    # Initialize arrays
    Q_water = np.zeros_like(T_riv, dtype=float)
    Q_out = np.zeros_like(T_riv, dtype=float)
    T_cable = np.full_like(T_riv, np.nan, dtype=float)

    # Calculate cable power only when necessary
    if np.any(heating_required):

        UA_in = 1.0 / R_in
        NTU_in = UA_in / C_dot

        # Cable temperature required to reach target outlet temperature
        T_cable[heating_required] = (
            T_cible - T_riv[heating_required] * np.exp(-NTU_in)
        ) / (1.0 - np.exp(-NTU_in))

        # Net heat transferred to the water
        Q_water[heating_required] = C_dot * (T_cible - T_riv[heating_required])

        # Heat transferred outward through insulation
        Q_out[heating_required] = (
            T_cable[heating_required] - T_soil[heating_required]
        ) / R_out

    # Total electrical heating power
    Q_cable = np.maximum(0.0, Q_water + Q_out)

    Q_tracage_kW = Q_cable / 1000.0

    fuel_cons = Q_tracage_kW / (chauffage.eta_centrale_diesel * chauffage.PCI)

    W_par_m_max = np.max(Q_tracage_kW) * 1000.0 / conduite.L

    return {
        "T_river": T_riv,
        "T_soil": T_soil,
        "T_out_natural": T_out_natural,
        "heating_required": heating_required,
        "T_cable": T_cable,
        "Q_water": Q_water / 1000.0,
        "Q_out": Q_out / 1000.0,
        "Q_tracage": Q_tracage_kW,
        "linear_power": W_par_m_max,
        "fuel_consumption": fuel_cons,
    }


def compute_energy_cons(Q_kW):
    E_MWh_yearly = np.sum(Q_kW) * HOURS_PER_YEAR / (len(Q_kW) * 1_000.0)

    return E_MWh_yearly


def compute_fuel_cons(fuel_rate):
    total_consumption = np.sum(fuel_rate)
    average_hourly_rate = total_consumption / len(fuel_rate)

    average_yearly_consumption = average_hourly_rate * HOURS_PER_YEAR

    return total_consumption, average_yearly_consumption


def burried_pipe_sim(conduite: Conduite, chauffage: Chauffage, data):
    T_air, wind_speed, T_riv = data
    soil_dept, T_soil_profile = soil.calculate_soil_temperature(T_air, wind_speed)
    soil_idx = np.argmin(np.abs(soil_dept - conduite.z))
    T_soil = T_soil_profile[1:, soil_idx]

    heat_station_results = station_heating_sim(conduite, chauffage, T_soil, T_riv)
    fuel_cons_rate_chaudiere = heat_station_results["fuel_cons_chaudiere"]
    fuel_cons_rate_diesel = heat_station_results["fuel_cons_diesel"]
    Q_station = heat_station_results["Q_station"]

    heat_tracing_results = heat_tracing_sim(conduite, chauffage, T_soil, T_riv)
    fuel_cons_rate_diesel_tracing = heat_tracing_results["fuel_consumption"]
    Q_tracing = heat_tracing_results["Q_tracage"]

    E_MWh_yearly_station = compute_energy_cons(Q_station)
    E_MWh_yearly_tracing = compute_energy_cons(Q_tracing)
    fuel_cons_diesel_station = compute_fuel_cons(fuel_cons_rate_diesel)
    fuel_cons_diesel_tracing = compute_fuel_cons(fuel_cons_rate_diesel_tracing)
    fuel_cons_chaudiere_station = compute_fuel_cons(fuel_cons_rate_chaudiere)
    Q_station = heat_station_results["Q_station"]
    Q_tracing = heat_tracing_results["Q_tracage"]
    return {
        "station_heating_results": heat_station_results,
        "tracing_heating_results": heat_tracing_results,
        "station_yearly_energy_demand": E_MWh_yearly_station,
        "tracing_yearly_energy_demand": E_MWh_yearly_tracing,
        "station_fuel_consumption_yearly_boiler": fuel_cons_chaudiere_station,
        "station_fuel_consumption_yearly_diesel": fuel_cons_diesel_station,
        "tracing_fuel_consumption_yearly": fuel_cons_diesel_tracing,
    }
