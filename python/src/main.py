import matplotlib.pyplot as plt

import data_parser.weather as weather
import graph_maker
from params import Chauffage, Conduite
from thermal_models import buried_pipe, ground_pipe, soil, water


def main():
    df = weather.load_data()
    t = weather.get_time(df)
    T_air = weather.get_air_temp(df)
    v = weather.get_wind_speed(df)
    T_riv = water.get_river_temperature(t)
    wind_dir = weather.get_wind_direction(df)
    atm_pressure = weather.get_air_pressure(df)
    air_tuple = T_air, atm_pressure, wind_dir, v
    data = T_air, v, T_riv
    CONDUITE = Conduite()
    CHAUFFAGE = Chauffage()

    burried_pipe_results = buried_pipe.burried_pipe_sim(CONDUITE, CHAUFFAGE, data)
    heat_station_burried = burried_pipe_results["station_heating_results"]
    heat_tracing_burried = burried_pipe_results["tracing_heating_results"]
    above_pipe_results = ground_pipe.above_pipe_sim(
        CONDUITE, CHAUFFAGE, data, air_tuple
    )
    heat_station_above = above_pipe_results["station_heating_results"]
    heat_tracing_above = above_pipe_results["tracing_heating_results"]
    graph_maker.plot_conduite_enfouie(
        t, T_air, heat_station_burried, heat_tracing_burried
    )
    graph_maker.plot_conduite_hors_terre(
        t, T_air, heat_station_above, heat_tracing_above
    )
    return None


if __name__ == "__main__":
    main()
