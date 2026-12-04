import numpy as np
import pandas as pd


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
