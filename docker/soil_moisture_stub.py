"""Takes the place of Simulator/simulator/soil_moisture.py of master inside the images.

The original file is for the real garden: it reads the soil sensors over the internet and writes maps to disk. The simulation
imports it, but needs none of its results while SOIL_MOISTURE_SENSOR_ACTIVE is False for all sensors (the default).
"""


def save_water_grid(*args, **kwargs):
    """The original writes a map of the soil water to a file."""


def save_sectors(*args, **kwargs):
    """The original writes the watered sectors to a file."""


def _needs_sensors(*args, **kwargs):
    raise RuntimeError('only available with the soil sensors of the real garden')


augment_soil_moisture_map = determine_avg_gain = determine_evap_rate = initial_water_value = _needs_sensors
