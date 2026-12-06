import numpy as np

from params import Chauffage, Conduite
from thermal_models import air, water
from thermal_models.buried_pipe import (
    compute_energy_cons,
    compute_fuel_cons,
    compute_heater_cons,
    compute_inlet_temp,
    compute_outlet_temp,
    find_worse_temp_drop,
)


def compute_out_air_convection(
    conduite: Conduite,
    Tm_eau,
    T_air,
    atm_pressure,
    v_perp,
    R_in,
    tol=1e-4,
    max_iter=100,
):
    # Initial guess: surface temperature equals ambient temperature
    T_surface = np.array(T_air, dtype=float, copy=True)

    # Track convergence independently for each observation
    converged = np.zeros(T_surface.shape, dtype=bool)

    for _ in range(max_iter):

        # Film temperature
        T_film = (T_surface + T_air) / 2

        # Air properties at film temperature
        air_props = air.get_air_props_vectorized(T_film, atm_pressure)

        # External forced convection
        Re = air_props.rho * v_perp * conduite.Do_isol / air_props.mu
        Pr = air_props.Pr

        Nu = 0.3 + (
            0.62 * Re**0.5 * Pr ** (1 / 3) / (1 + (0.4 / Pr) ** (2 / 3)) ** 0.25
        ) * (1 + (Re / 282000) ** (5 / 8)) ** (4 / 5)

        h_air = Nu * air_props.k / conduite.Do_isol

        # External convection resistance
        R_out = 1 / (h_air * np.pi * conduite.Do_isol)

        # Heat transfer per unit length (W/m)
        Q = (Tm_eau - T_air) / (R_in + R_out)

        # Updated surface temperature
        T_new = T_air + Q * R_out

        # Check convergence independently
        newly_converged = np.abs(T_new - T_surface) < tol
        converged |= newly_converged

        if np.all(converged):
            return h_air

        # Only update observations that haven't converged
        T_surface = np.where(converged, T_surface, T_new)

    raise RuntimeError(
        f"Surface temperature iteration did not converge for "
        f"{np.count_nonzero(~converged)} observations"
    )


def compute_resistances(conduite: Conduite, chauffage: Chauffage, m_dot, eau, weather):
    # Internal convection
    Re_D_eau = (4.0 * m_dot) / (np.pi * conduite.Di * eau.mu)
    Nu_eau = 0.023 * Re_D_eau**0.8 * eau.Pr**0.3
    h_eau = Nu_eau * eau.k / conduite.Di

    # Internal resistances (per unit length)
    R_conv_eau = 1.0 / (h_eau * np.pi * conduite.Di)

    R_cond_HDPE = np.log(conduite.Do / conduite.Di) / (2.0 * np.pi * conduite.k_pehd)

    R_cond_iso = np.log(conduite.Do_isol / conduite.Do) / (
        2.0 * np.pi * conduite.k_isol
    )

    R_in = R_conv_eau + R_cond_HDPE + R_cond_iso

    # Weather data
    T_air, atm_pressure, wind_dir, wind_speed = weather

    # Pipe assumed to run north-south
    # v_perp = np.ones(len(wind_speed)) * wind_speed[0]
    v_perp = wind_speed * np.abs(np.sin(wind_dir))

    # External convection
    h_air = compute_out_air_convection(
        conduite,
        chauffage.T_m,
        T_air,
        atm_pressure,
        v_perp,
        R_in,
    )
    R_conv_air = 1 / (h_air * np.pi * conduite.Do_isol)

    return (
        R_conv_eau / conduite.L,
        R_cond_HDPE / conduite.L,
        R_cond_iso / conduite.L,
        R_conv_air / conduite.L,
    )


def station_heating_sim(conduite: Conduite, chauffage: Chauffage, weather, T_riv):
    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    R_conv_eau, R_cond_HDPE, R_cond_iso, R_conv_air = compute_resistances(
        conduite, chauffage, m_dot, eau, weather
    )
    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso + R_conv_air
    ua = 1.0 / R_tot
    T_air, _, _, _ = weather
    T_in = compute_inlet_temp(T_air, chauffage.T_eau_out, ua, m_dot, eau.cp)
    etas = (chauffage.eta_chaudiere, chauffage.eta_centrale_diesel)
    Q_kW, chaud_cons, diesel_cons = compute_heater_cons(
        T_in, T_riv, m_dot, eau, etas, chauffage.PCI
    )
    delta_T_max = find_worse_temp_drop(T_in, chauffage.T_eau_out)
    return {
        "T_river": T_riv,
        "T_inlet": T_in,
        "Q_station": Q_kW,
        "fuel_cons_chaudiere": chaud_cons,
        "fuel_cons_diesel": diesel_cons,
        "max_temp_drop": delta_T_max,
    }


def heat_tracing_sim(conduite: Conduite, chauffage: Chauffage, weather, T_riv):
    T_cible = chauffage.T_eau_out

    eau = water.get_water_props(chauffage.T_m)
    m_dot = eau.rho * conduite.V_dot
    C_dot = m_dot * eau.cp

    # Thermal resistances
    R_conv_eau, R_cond_HDPE, R_cond_iso, R_conv_air = compute_resistances(
        conduite, chauffage, m_dot, eau, weather
    )

    R_in = R_conv_eau + R_cond_HDPE

    R_out = R_cond_iso + R_conv_air

    # Calculate heat losses with tracing OFF
    R_tot = R_conv_eau + R_cond_HDPE + R_cond_iso + R_conv_air
    UA = 1.0 / R_tot
    T_air, _, _, _ = weather
    T_out_natural = compute_outlet_temp(T_air, T_riv, UA, m_dot, eau.cp)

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
            T_cable[heating_required] - T_air[heating_required]
        ) / R_out[heating_required]

    # Total electrical heating power
    Q_cable = np.maximum(0.0, Q_water + Q_out)

    Q_tracage_kW = Q_cable / 1000.0

    fuel_cons = Q_tracage_kW / (chauffage.eta_centrale_diesel * chauffage.PCI)

    W_par_m_max = np.max(Q_tracage_kW) * 1000.0 / conduite.L

    return {
        "T_river": T_riv,
        "T_out_natural": T_out_natural,
        "heating_required": heating_required,
        "T_cable": T_cable,
        "Q_water": Q_water / 1000.0,
        "Q_out": Q_out / 1000.0,
        "Q_tracage": Q_tracage_kW,
        "linear_power": W_par_m_max,
        "fuel_consumption": fuel_cons,
    }


def above_pipe_sim(conduite: Conduite, chauffage: Chauffage, data, weather):
    _, _, T_riv = data

    heat_station_results = station_heating_sim(conduite, chauffage, weather, T_riv)
    fuel_cons_rate_chaudiere = heat_station_results["fuel_cons_chaudiere"]
    fuel_cons_rate_diesel = heat_station_results["fuel_cons_diesel"]
    Q_station = heat_station_results["Q_station"]

    heat_tracing_results = heat_tracing_sim(conduite, chauffage, weather, T_riv)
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
