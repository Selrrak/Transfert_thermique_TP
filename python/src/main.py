import matplotlib.pyplot as plt
import numpy as np

import data_parser.weather as weather
from thermal_models import soil, water


def main():
    df = weather.load_data()
    t = weather.get_time(df)
    T_air = weather.get_air_temp(df)
    v = weather.get_wind_speed(df)
    T_riv = water.get_river_temperature(t)
    z, T_history = soil.calculate_soil_temperature(T_air, v)
    soil.export_soil_profile(z, T_history, t)

    plt.show()
    return None


if __name__ == "__main__":
    main()
