#!python
"""
Defines the (climate) events, associated classes and data structures, and functionalities.
"""
from __future__ import annotations

from climada.hazard import Hazard
from enum import Enum
from glob import glob
import pandas as pd
import numpy as np
import os
import pickle
import random
from scipy.stats import gumbel_r
import xarray as xr

from maat.config import *


class EventType(Enum):
    """
    Event types.
    """
    RAINFALL = "rainfall"
    """
    Rainfall event type.
    """
    STORM_SURGE = "storm_surge"
    """
    Storm surge event type.

        .. attention::
            `EventType.STORM_SURGE` is currently being developed and is not yet available in the environment currently.
    """


class RainfallSampling(Enum):
    """
    Rainfall event sampling method.
    """
    EURO_CORDEX = "euro_cordex"
    """
    Rainfall event sampling follows a bias-corrected Euro-CORDEX sampling distribution.
    """
    KLIMAATLAS = "klimaatlas"
    """
    Rainfall event sampling follows a KLIMAATLAS sampling distribution. This is to be used together with a RCP scenario 
    specified in :attr:`maat.events.RainfallEvent._properties` `["klimaatlas_rcp"]`.
    """
    DETERMINISTIC = "deterministic"
    """
    The same rainfall event intensity is the same for all time steps. This is defined using :attr:`maat.events.RainfallEvent._properties` `["deterministic_intensity"]`.
    """
    LINEAR_INCREASE = "linear_increase"
    """
    Rainfall events' intensities increase linearly over time.
    """
    LINEAR_DECREASE = "linear_decrease"
    """
    Rainfall events' intensities decrease linearly over time.
    """
    CUSTOM_ARRAY = "custom_array"
    """
    Hazards are sampled from a custom array set in :attr:`maat.events.RainfallEvent._properties` `["custom_intensity_array"]`.
    """


class StormsurgeSampling(Enum):
    """
    Coastal event sampling method.
    """
    EURO_CORDEX = "euro_cordex"
    """
    Rainfall event sampling follows a Euro-CORDEX sampling distribution.

    .. attention::
            
            This is not a real sampling distribution, but a placeholder for a future sampling distribution.
    """
    KLIMAATLAS = "klimaatlas"
    """
    Rainfall event sampling follows a KLIMAATLAS sampling distribution. This is to be used together with a RCP scenario 
    specified in :attr:`maat.events.RainfallEvent._properties` `["klimaatlas_rcp"]`.
    """
    DETERMINISTIC = "deterministic"
    """
    The same rainfall event intensity is the same for all time steps. This is defined using :attr:`maat.events.RainfallEvent._properties` `["deterministic_intensity"]`.
    """
    LINEAR_INCREASE = "linear_increase"
    """
    Rainfall events' intensities increase linearly over time.
    """
    #LINEAR_DECREASE = "linear_decrease"
    """
    Rainfall events' intensities decrease linearly over time.
    """
    #CUSTOM_ARRAY = "custom_array"
    """
    Hazards are sampled from a custom array set in :attr:`maat.events.RainfallEvent._properties` `["custom_intensity_array"]`.
    """


class Event(object):
    """
    It defines a top-level climate event.

    Attributes:
        _episode_length (int): Length of the episode in years.
        _n_periods_per_timestep (int): Number of periods per timestep.
        _case_study_area (str): Case study area for the event.
        _properties (dict): Properties of the event, such as sampling scheme, events disk location, etc.
        _preload_events_to_memory
        _preloaded_events (dict): Preloaded events from disk. If :attr:`_properties["preload_to_memory"]` is set to True, it will preload the events from disk and store them in this dict.
        intensity (int): Intensity of the event. It is set to 0 by default and should be sampled using the :meth:`sample` method.
        event (climada.hazard.Hazard): Event raster map of the event. It is set to None by default and should be sampled using the :meth:`sample` method.
    """
    def __init__(
            self,
            name: str,
            episode_length: int,
            periods_per_timestep: int,
            case_study_area: str,
            case_study: str,
            properties: dict,):
        """
        Initialize a Event object.

        Args:
            name (str): Name of the event.
            episode_length (int): Length of the episode in years.
            periods_per_timestep (int): Number of periods per timestep.
            case_study_area (str): Case study area for the event.
            case_study (str): Case study for the event.
            properties (dict): Properties of the event, such as sampling scheme, events disk location, etc.
        """
        self._name = name
        self._episode_length = episode_length
        self._n_periods_per_timestep = periods_per_timestep
        self._case_study_area = case_study_area
        self._case_study = case_study
        self._properties = properties
        self._preload_events_to_memory = self._properties.get("preload_to_memory", False)
        self._preloaded_events = {}

        self.intensity = 0
        self.event = None
        
        # Initialize the intensity path
        self._intensity_path = np.array([[None] * periods_per_timestep] * episode_length)

    def sample(
            self: object,
            year: int,
            period: int,
            **kwargs
            ):
        """
        Sample an event for a given year and period. It samples the intensity of the event based on the intensity path and loads the event map from file based on the sampled intensity.
        Sets the :attr:`intensity` attribute to the sampled intensity and the :attr:`event` attribute to the loaded event map.

        Args:
            year (int): Year of the event to sample. It is used to index the intensity path.
            period (int): Period of the event to sample. It is used to index the intensity path.
            **kwargs: Additional keyword arguments to pass to the :meth:`load_event_map_from_file` method.
        
        Returns:
            event (climada.hazard.Hazard): Event raster map of the event.
        """
        assert year < self._episode_length, f"Year {year} is out of range. Maximum year is {self._episode_length - 1}."
        assert period < self._n_periods_per_timestep, f"Period {period} is out of range. Maximum period is {self._n_periods_per_timestep - 1}."

        # Sample the intensity of the event
        self.intensity = self._intensity_path[year, period]

        # Load the event map from file based on the sampled intensity.
        # If the events are preloaded to memory, it will load the event from the preloaded events dictionary.
        if self._preload_events_to_memory and self.intensity in self._preloaded_events.keys():
            
            if "hazard_load_barrier" in kwargs.keys():
                self.event = self._preloaded_events[self.intensity][kwargs["hazard_load_barrier"]]
                return self.event
            
            else:
                self.event = self._preloaded_events[self.intensity]
                return self.event

        # If the events are not preloaded to memory, it will load the event from file based on the sampled intensity.
        self.event = self.load_event_map_from_file(sample=self.intensity, **kwargs)

        return self.event


class RainfallEvent(Event):
    """
    It defines a rainfall event. For each timestep/period, it samples a rainfall intensity based on the sampling scheme defined in the properties.

    Attributes:
        _episode_length (int): Length of the episode in years.
        _n_periods_per_timestep (int): Number of periods per timestep.
        _case_study_area (str): Case study area for the event.
        _case_study (str): Case study for the event.
        _properties (dict): Properties of the rainfall event, such as sampling scheme, events disk location, etc. It can contain the following key-value pairs

            - `sampling_scheme` : Sampling scheme to be used for the events. Please see :class:`maat.events.RainfallSampling` for the available options.
            - `events_disk_location` : Path suffix for the disk location where events are stored in the disk. 
            - `preload_to_memory` : Whether to preload the events to memory. If set to True, it will preload the events from disk and store them in the :attr:`_preloaded_events` attribute.
            - `custom_intensity_array` : Custom intensity array to be used for the events. 
            - `custom_array_add_noise` : Whether to add noise to the custom intensity array.
            - `deterministic_intensity` : Intensity to be used for the events if the sampling scheme is set to DETERMINISTIC.
            - `klimaatlas_rcp` : RCP scenario to be used for the events if the sampling scheme is set to KLIMAATLAS. Available options are "RCP2.6", "RCP4.5", and "RCP8.5".
            - `eurocordex_rcp` : RCP scenario to be used for the events if the sampling scheme is set to EURO_CORDEX. Available options are "RCP4.5", and "RCP8.5".
            - `eurocordex_trajectory` : Path to the Euro-CORDEX data file to be used for the events if the sampling scheme is set to EURO_CORDEX. If not specified a random file will be selected from the Euro-CORDEX data files in the disk.
    """

    def __init__(
            self,
            episode_length: int, 
            periods_per_timestep: int=1,
            case_study_area: str="Copenhagen",
            case_study: str = None,
            properties: dict={},
            ):
        """
        Initialize a Rainfall event object.
        """
                
        # Initialize the parent Event class
        super().__init__("Rainfall", episode_length, periods_per_timestep, case_study_area, case_study, properties)

        # Set the required properties for the Rainfall event:
        # sampling scheme and disk location path suffix properties
        assert "sampling_scheme" in self._properties.keys(), "Sampling scheme must be defined in the properties dictionary for the RainfallEvent class."
        assert "events_disk_location" in self._properties.keys(), "Path suffix for the disk location where events are stored must be defined in the properties dictionary for the RainfallEvent class."

        self._sampling_scheme = self._properties["sampling_scheme"]
        self._events_disk_location = self._properties["events_disk_location"]
        self._preload_events_to_memory = self._properties.get("preload_to_memory", False)
        
        # Initialize other optional properties if they were defined, otherwise set to default values        
        custom_intensity_array = self._properties.get("custom_intensity_array", [])
        custom_array_add_noise = self._properties.get("custom_array_add_noise", True)
        deterministic_intensity = self._properties.get("deterministic_intensity", 160)
        klimaatlas_rcp = self._properties.get("klimaatlas_rcp", None)
        eurocordex_rcp = self._properties.get("eurocordex_rcp", None)
        eurocordex_trajectory = self._properties.get("eurocordex_trajectory", None)
        
        # Initialize the intensity path based on the sampling scheme
        if self._sampling_scheme == RainfallSampling.KLIMAATLAS:
            self.initialize_klimaatlas(klimaatlas_rcp)
        elif self._sampling_scheme == RainfallSampling.EURO_CORDEX:
            self.initialize_eurocordex(eurocordex_rcp, eurocordex_trajectory)
        elif self._sampling_scheme == RainfallSampling.LINEAR_INCREASE:
            self.initialize_linear_increase()
        elif self._sampling_scheme == RainfallSampling.LINEAR_DECREASE:
            self.initialize_linear_decrease()
        elif self._sampling_scheme == RainfallSampling.DETERMINISTIC:
            self.initialize_deterministic(deterministic_intensity)
        elif self._sampling_scheme == RainfallSampling.CUSTOM_ARRAY:
            self.initialize_custom_array(custom_intensity_array, custom_array_add_noise)
        else:
            raise ValueError(f"Unknown sampling scheme: {self._sampling_scheme}. Choose from {list(RainfallSampling)}.")

        # Check if events are to be preloaded to memory. If so, preload the events.
        if self._preload_events_to_memory:
            self.preload_events()

    def preload_events(self: object):
        """
        Preload the events to memory if the `preload_to_memory` property is set to True in the properties dictionary.
        It loads the events from disk and stores them in the :attr:`_preloaded_events` attribute.
        """
        if self._preload_events_to_memory:
            self._preloaded_events = {}

            # Initialize the preloaded events dictionary
            for intensity in np.unique(self._intensity_path):
                # preload the event map from file based on the intensity    
                self._preloaded_events[intensity] = self.load_event_map_from_file(sample=intensity)

        return self._preloaded_events

    def initialize_klimaatlas(
            self: object,
            rcp: str):
        """
        Initialize :attr:`_intensity_path` based on the RCP scenario and the Gumbel distribution parameters derived from the rainfall data from Klimaatlas. 
        It starts by creating a dataframe with the rainfall data for different return periods and RCP scenarios and respective Gumbel distribution parameters.
        Then, it sets the intensity path based on the RCP scenario by sampling rainfall events following the created distributions.
        """

        assert rcp in ["RCP2.6", "RCP4.5", "RCP8.5"], "RCP not defined. Choose between RCP2.6, RCP4.5, or RCP8.5."

        def _fit_gumbel_from_percentiles(p10, mean, p90):
            """Fit Gumbel distribution parameters from 10 and 90 percentiles and mean."""
            def objective(params):
                loc, scale = params
                est_p10 = gumbel_r.ppf(0.1, loc=loc, scale=scale)
                est_p90 = gumbel_r.ppf(0.9, loc=loc, scale=scale)
                est_mean = gumbel_r.mean(loc=loc, scale=scale)
                return (est_p10 - p10)**2 + (est_p90 - p90)**2 + (est_mean - mean)**2

            from scipy.optimize import minimize
            res = minimize(objective, x0=[mean, 10], bounds=[(0, None), (0.1, None)])
            return res.x

        def _initialize_klimaatlas_data():
            """
            Initialize the Klimaatlas data.
            """
            # Klimaatlas data for RCP2.6, RCP4.5, and RCP8.5
            data = [ 
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 1,   "mean":  34.74, "p10": 30.58, "p90":  40.68},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 1,   "mean":  34.51, "p10": 30.79, "p90":  40.89},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 1,   "mean":  35.46, "p10": 30.65, "p90":  40.93},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 2,   "mean":  43.55, "p10": 36.96, "p90":  52.32},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 2,   "mean":  43.01, "p10": 38.06, "p90":  53.42},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 2,   "mean":  43.98, "p10": 37.56, "p90":  53.01},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 5,   "mean":  55.88, "p10": 45.53, "p90":  69.60},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 5,   "mean":  54.76, "p10": 46.63, "p90":  70.70},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 5,   "mean":  56.32, "p10": 46.18, "p90":  70.34},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 10,  "mean":  66.09, "p10": 52.41, "p90":  84.88},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 10,  "mean":  64.91, "p10": 53.48, "p90":  85.95},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 10,  "mean":  66.63, "p10": 52.83, "p90":  85.38},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 20,  "mean":  77.16, "p10": 59.83, "p90": 101.88},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 20,  "mean":  76.20, "p10": 61.06, "p90": 103.12},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 20,  "mean":  77.82, "p10": 59.84, "p90": 102.03},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 50,  "mean":  93.17, "p10": 70.15, "p90": 127.75},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 50,  "mean":  92.64, "p10": 72.23, "p90": 129.82},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 50,  "mean":  94.49, "p10": 69.74, "p90": 127.43},
                {"rcp": "RCP2.6", "period": "2011-2040", "rp": 100, "mean": 106.37, "p10": 78.24, "p90": 151.75},
                {"rcp": "RCP2.6", "period": "2041-2070", "rp": 100, "mean": 106.34, "p10": 81.08, "p90": 154.59},
                {"rcp": "RCP2.6", "period": "2071-2100", "rp": 100, "mean": 108.43, "p10": 77.38, "p90": 150.94},

                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 1,   "mean":  34.86, "p10": 30.42, "p90":  40.56},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 1,   "mean":  36.20, "p10": 31.81, "p90":  41.96},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 1,   "mean":  36.76, "p10": 30.93, "p90":  42.68},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 2,   "mean":  42.76, "p10": 37.06, "p90":  51.95},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 2,   "mean":  43.37, "p10": 36.87, "p90":  51.76},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 2,   "mean":  45.67, "p10": 38.45, "p90":  54.65},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 5,   "mean":  54.26, "p10": 45.15, "p90":  68.34},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 5,   "mean":  55.40, "p10": 44.60, "p90":  67.79},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 5,   "mean":  58.16, "p10": 47.08, "p90":  71.81},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 10,  "mean":  63.84, "p10": 52.09, "p90":  82.13},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 10,  "mean":  65.27, "p10": 51.25, "p90":  81.29},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 10,  "mean":  68.79, "p10": 54.20, "p90":  86.57},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 20,  "mean":  74.30, "p10": 59.37, "p90":  97.48},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 20,  "mean":  75.96, "p10": 58.34, "p90":  96.44},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 20,  "mean":  80.26, "p10": 61.54, "p90": 103.13},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 50,  "mean":  89.58, "p10": 69.51, "p90": 120.39},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 50,  "mean":  91.32, "p10": 68.70, "p90": 119.57},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 50,  "mean":  96.58, "p10": 71.98, "p90": 128.26},
                {"rcp": "RCP4.5", "period": "2011-2040", "rp": 100, "mean": 102.52, "p10": 77.77, "p90": 140.27},
                {"rcp": "RCP4.5", "period": "2041-2070", "rp": 100, "mean": 104.35, "p10": 76.83, "p90": 139.33},
                {"rcp": "RCP4.5", "period": "2071-2100", "rp": 100, "mean": 110.51, "p10": 80.39, "p90": 149.73},

                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 1,   "mean":  35.15, "p10": 31.51, "p90":  40.04},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 1,   "mean":  37.39, "p10": 33.06, "p90":  43.72},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 1,   "mean":  40.65, "p10": 33.42, "p90":  49.82},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 2,   "mean":  43.37, "p10": 37.97, "p90":  50.58},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 2,   "mean":  45.05, "p10": 39.70, "p90":  54.27},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 2,   "mean":  48.72, "p10": 41.40, "p90":  59.97},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 5,   "mean":  55.67, "p10": 46.94, "p90":  66.99},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 5,   "mean":  57.26, "p10": 48.93, "p90":  71.53},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 5,   "mean":  62.17, "p10": 51.02, "p90":  79.54},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 10,  "mean":  65.85, "p10": 54.34, "p90":  80.94},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 10,  "mean":  67.63, "p10": 56.71, "p90":  86.08},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 10,  "mean":  73.64, "p10": 59.19, "p90":  96.83},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 20,  "mean":  77.15, "p10": 62.15, "p90":  96.42},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 20,  "mean":  78.89, "p10": 64.87, "p90": 102.45},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 20,  "mean":  86.23, "p10": 68.22, "p90": 116.31},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 50,  "mean":  93.72, "p10": 73.15, "p90": 120.42},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 50,  "mean":  95.59, "p10": 76.24, "p90": 127.86},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 50,  "mean": 104.56, "p10": 81.40, "p90": 145.71},
                {"rcp": "RCP8.5", "period": "2011-2040", "rp": 100, "mean": 107.50, "p10": 81.87, "p90": 141.51},
                {"rcp": "RCP8.5", "period": "2041-2070", "rp": 100, "mean": 109.30, "p10": 85.41, "p90": 151.30},
                {"rcp": "RCP8.5", "period": "2071-2100", "rp": 100, "mean": 119.95, "p10": 92.09, "p90": 171.94},
            ]
            df = pd.DataFrame(data)

            for i, row in df.iterrows():
                # Fit Gumbel distribution parameters from percentiles
                loc, scale = _fit_gumbel_from_percentiles(row["p10"], row["mean"], row["p90"])
                df.at[i, "gumbel_loc"] = loc
                df.at[i, "gumbel_scale"] = scale

            return df
        
        def _sample_klimaatlas(
                klimaatlas_data: pd.DataFrame,
                year: int,
                rcp: str):
            """Sample a rainfall event from the klimaatlas data.  
            """

            # Define return periods and their probabilities (discrete)
            return_periods = np.array([1, 2, 5, 10, 20, 50, 100])
            rp_probabilities = 1 / return_periods
            rp_probabilities /= rp_probabilities.sum()  # normalize to sum to 1
            # Sample a return period based on the defined probabilities
            rp = np.random.choice(return_periods, p=rp_probabilities)

            # Check current year and select the corresponding rainfall amounts
            if year >= 0 and year <= 18: # 2011 - 2040
                period = "2011-2040"
            elif year >= 19 and year <= 48: # 2041 - 2070
                period = "2041-2070"
            elif year >= 48 and year <= 77: # 2071 - 2100
                period = "2071-2100"
            else:
                raise ValueError("Year out of range defined.")

            assert rcp in ["RCP2.6", "RCP4.5", "RCP8.5"], "RCP not defined. Choose between RCP2.6, RCP4.5, or RCP8.5."
                
            match = klimaatlas_data[(klimaatlas_data["rcp"] == rcp) & (klimaatlas_data["period"] == period) & (klimaatlas_data["rp"] == rp)]
            if not match.empty:
                row = match.iloc[0]
                rainfall_sampled = gumbel_r.rvs(loc=row["gumbel_loc"], scale=row["gumbel_scale"])

                # Round the rainfall amount to the nearest 4 mm since thats how we got the data
                sampled_rainfall_rounded = round(rainfall_sampled / 4) * 4
                sampled_rainfall_rounded = max(4, min(160, sampled_rainfall_rounded))  # Ensure it's within the valid range
            
            return sampled_rainfall_rounded

        # Initialize the data
        data = _initialize_klimaatlas_data()

        # Initialize the intensity path based on the RCP scenario
        self._intensity_path = np.zeros((self._episode_length, self._n_periods_per_timestep), dtype=int)
        for year_i in range(self._episode_length):
            for period_i in range(self._n_periods_per_timestep):
                self._intensity_path[year_i, period_i] = _sample_klimaatlas(data, year_i, rcp=rcp)

    def initialize_eurocordex(
            self: object,
            rcp: str = "RCP8.5",
            trajectory: str = None
            ):
        """
        Initialize :attr:`_intensity_path` based on the RCP scenario and the trajectory from Euro Cordex. 
        If no trajectory is provided, it will randomly select one from the available Euro-CORDEX data files in the disk. 
        It starts by creating a dataframe with the rainfall data and RCP scenarios.
        Then, it sets the intensity path based on the RCP scenario by sampling rainfall events following the created distributions.
        """

        assert rcp in ["RCP4.5", "RCP8.5"], "RCP not defined. Choose between RCP4.5 or RCP8.5."

        def _initialize_eurocordex_data(rcp, trajectory):

            # If no trajectory is provided, randomly select one from the available Euro-CORDEX data files in the disk
            if trajectory is None:
                # Search for Euro-CORDEX trajectory files in the specified directory
                if self._case_study_area == "Copenhagen":
                    trajectory_files = glob(os.path.join(DATA_LOCATION_LOCAL, "15.cordex", "EUR-11_Copenhagen", "*.nc"))
                elif self._case_study_area == "Esbjerg":
                    trajectory_files = glob(os.path.join(DATA_LOCATION_LOCAL, "15.cordex", "EUR-11_Esbjerg", "*.nc"))
                else:
                    raise ValueError(f"Unknown case study area: {self._case_study_area}. Choose from Copenhagen or Esbjerg.")

                # Based on the RCP scenario, filter the files
                if rcp == "RCP4.5":
                    trajectory_files = [f for f in trajectory_files if 'rcp45' in f]
                elif rcp == "RCP8.5":
                    trajectory_files = [f for f in trajectory_files if 'rcp85' in f]
                else:
                    raise ValueError(f"Unknown RCP scenario: {rcp}. Choose from RCP4.5 or RCP8.5.")

                # Select a random trajectory file
                trajectory_file = np.random.choice(trajectory_files)

            # If a trajectory is provided, use it directly
            else:
                trajectory_file = os.path.join(DATA_LOCATION_LOCAL, "15.cordex", "EUR-11_Copenhagen", trajectory)

            # Load the Euro-CORDEX dataset
            dataset = xr.open_dataset(trajectory_file)

            # Convert to a pandas DataFrame
            df = pd.DataFrame({'time': dataset['time'].values, 'pr': dataset['pr'].values})
            df.set_index('time', inplace=True)

            # Filter entries after 2023
            df = df[df.index >= '2023-01-01']
            
            return df
        
        # Initialize the data
        data = _initialize_eurocordex_data(rcp, trajectory)

        # Initialize the intensity path based on the loaded Euro-CORDEX data
        self._intensity_path = np.zeros((self._episode_length, self._n_periods_per_timestep), dtype=int)
        for year_i in range(self._episode_length):
            data_year = data[data.index.year == 2023 + year_i]
            periods_data = np.array_split(data_year, self._n_periods_per_timestep)
            for period_i, data_period in enumerate(periods_data):
                # Get the rainfall intensity from the period data. Use the maximum rainfall intensity in the period as the sampled rainfall intensity.
                rainfall_intensity = data_period['pr'].max()
                
                # Some projections only go to 2099, while we need to sample until 2100. If the rainfall intensity is NaN, we will set it to the previous one.
                if np.isnan(rainfall_intensity) and year_i == 76:
                    rainfall_intensity = self._intensity_path[year_i-1, period_i]

                # Round the rainfall amount to the nearest 4 mm since thats how we got the flood map data
                rainfall_rounded = round(rainfall_intensity / 4) * 4
                rainfall_rounded = max(4, min(160, rainfall_rounded))  # Ensure it's within the valid range

                # Set the intensity path for the year and period
                self._intensity_path[year_i, period_i] = rainfall_rounded

    def initialize_linear_increase(
            self: object):
        """
        Initialize :attr:`_intensity_path` based on a linear increase sampling scheme.
        The intensity path is created by generating a sequence of intensities that increase linearly from 4 mm to 160 mm, repeated for each period in the episode length.
        """
        # Create a linear increase from 4 mm to 160 mm, with a step of 4 mm
        self._intensity_path = np.arange(4, 161, 4)
        self._intensity_path = np.repeat(self._intensity_path, 2)

        # Ensure the intensity path has the correct length
        indices_to_keep = np.linspace(0, len(self._intensity_path) - 1, self._episode_length, dtype=int)
        self._intensity_path = self._intensity_path[indices_to_keep]

        # Reshape the intensity path to match the episode length and periods per timestep
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)

    def initialize_linear_decrease(
            self: object):
        """
        Initialize :attr:`_intensity_path` based on a linear decrease sampling scheme.
        The intensity path is created by generating a sequence of intensities that decrease linearly from 160 mm to 4 mm, repeated for each period in the episode length.
        """
        # Create a linear decrease from 160 mm to 4 mm, with a step of 4 mm
        self._intensity_path = np.arange(160, 3, -4)
        self._intensity_path = np.repeat(self._intensity_path, 2)
        # Repeat the intensity values for each period in the episode length
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)
    
    def initialize_deterministic(
            self: object,
            intensity: int):
        """
        Initialize :attr:`_intensity_path` based on a deterministic sampling scheme.
        The intensity path is created by filling the entire episode length with the same intensity value, repeated for each period in the episode length.

        Args:
            intensity (int): The intensity value to fill the intensity path with. It should be a multiple of 4 mm and within the range of 4 mm to 160 mm.
        """
        assert intensity % 4 == 0, "Intensity must be a multiple of 4 mm."
        assert 4 <= intensity <= 160, "Intensity must be between 4 mm and 160 mm."
        
        # Fill the intensity path with the same intensity value
        self._intensity_path = np.full(self._episode_length, intensity)
        # Repeat the intensity value for each period in the episode length
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)

    def initialize_custom_array(
            self: object,
            intensity_array: list,
            add_noise: bool=True):
        """
        Initialize :attr:`_intensity_path` based on a custom array.
        The intensity path is created by filling the episode length with the provided intensity array, which should be a list of integers representing rainfall intensities in mm.
        The intensities are rounded to the nearest multiple of 4 mm and clipped to the range of 4 mm to 160 mm. If `add_noise` is True, random noise is added to the intensity values.
        
        Args:
            intensity_array (list): A list of integers representing rainfall intensities in mm. The length of this list must match the episode length.
            add_noise (bool): If True, random noise is added to the intensity values. Noise is set to be -4, 0, or +4 mm.
        """
        assert len(intensity_array) == self._episode_length, "Intensity path length must match episode length."
        
        self._intensity_path = intensity_array
        
        if add_noise:
            # Add noise: choose from -4, 0, +4 mm
            noise = np.random.choice([-4, 0, 4], size=self._episode_length)
            self._intensity_path = np.array(self._intensity_path) + noise.tolist()

        # Round the intensity values to the nearest multiple of 4 mm and clip to the range of 4 mm to 160 mm
        self._intensity_path = [max(4, min(160, round(x / 4) * 4)) for x in self._intensity_path]
        # Repeat the intensity values for each period in the episode length
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)

    def load_event_map_from_file(
            self: object,
            sample: int
            ):
        """
        Load the rainfall event map from file based on the sampled intensity. Allowed file types are 'hdf5', 'pickle', or 'tif'.
        The file type is determined by the :attr:`_events_disk_location` attribute, which is a suffix of the a path to a stored event file.

        Args:
            sample (int): Sampled intensity of the event. It is used to determine the filename of the event map.
        
        Returns:
            climada.hazard.Hazard: The rainfall event map loaded from file.

        Raises:
            ValueError: If the hazard file type is not defined. Allowed types are 'hdf5', 'pickle', or 'tif'.
        """

        if "pickle" in self._events_disk_location:
            if self._case_study_area == "Copenhagen":
                if "resampled_" in self._events_disk_location:
                    filename = "{}mm.pkl".format(sample)
                else:
                    filename = "Terrain_Buildings_København_V_Water_depth_Rain={}_mm.pkl".format(sample)
            elif self._case_study_area == "Esbjerg":
                if "resampled_" in self._events_disk_location:
                    filename = "{}mm.pkl".format(sample)
                else:
                    filename = "Terrain_Buildings_Esbjerg_N_Water_depth_Rain={}_mm.pkl".format(sample)

            event_file = os.path.join(DATA_LOCATION_LOCAL, "04.rain", self._case_study_area, self._events_disk_location, filename)
            rainfall_event = pickle.load(open(event_file, 'rb'))
            rainfall_event.intensity = rainfall_event.intensity.tocsc()

        elif "hdf5" in self._events_disk_location:
            filename = "{}mm.hdf5".format(sample)

            # Check if case_study folder exists, if not default to case_study_area
            case_study_dir = os.path.join(DATA_LOCATION_LOCAL, "04.rain", self._case_study_area, self._case_study)

            if os.path.isdir(case_study_dir):
                event_file = os.path.join(DATA_LOCATION_LOCAL, "04.rain", self._case_study_area, self._case_study, self._events_disk_location, filename)
            else:
                event_file = os.path.join(DATA_LOCATION_LOCAL, "04.rain", self._case_study_area, self._events_disk_location, filename)

            rainfall_event = Hazard().from_hdf5(event_file)
            rainfall_event.intensity = rainfall_event.intensity.tocsc()
        
        elif "tif" in self._events_disk_location:
            if self._case_study_area == "Copenhagen":
                if "resampled_" in self._events_disk_location:
                    filename = "{}mm.tif".format(sample)
                else:
                    filename = "Terrain_Buildings_København_V_Water_depth_Rain={}_mm.pkl".format(sample)
            
            elif self._case_study_area == "Esbjerg":
                if "resampled_" in self._events_disk_location:
                    filename = "{}mm.tif".format(sample)
                else:
                    filename = "Terrain_Buildings_Esbjerg_N_Water_depth_Rain={}_mm.tif".format(sample)

            event_file = os.path.join(DATA_LOCATION_LOCAL, "04.rain", self._case_study_area, self._events_disk_location, filename)
            rainfall_event = Hazard().from_raster(event_file,
                                                  attrs={
                                                      'frequency': np.ones(1)/1
                                                      }, 
                                                  haz_type='RainEvent',
                                                  src_crs='EPSG:25832',)
            rainfall_event.intensity = rainfall_event.intensity.tocsc()

        else:
            raise ValueError("Hazard file type not defined. Types allowed are hdf5, pickle, or tif.")
        
        return rainfall_event
        
    def reset(
            self: object):
        """
        Reset the event by re-initializing the intensity path based on the sampling scheme.
        """

        # Re-initialize optional properties if they were defined, otherwise set to default values        
        custom_intensity_array = self._properties.get("custom_intensity_array", [])
        custom_array_add_noise = self._properties.get("custom_array_add_noise", True)
        deterministic_intensity = self._properties.get("deterministic_intensity", 160)
        klimaatlas_rcp = self._properties.get("klimaatlas_rcp", "RCP8.5")
        eurocordex_rcp = self._properties.get("eurocordex_rcp", "RCP8.5")
        eurocordex_trajectory = self._properties.get("eurocordex_trajectory", None)

        # Initialize the intensity path based on the sampling scheme
        if self._sampling_scheme == RainfallSampling.KLIMAATLAS:
            self.initialize_klimaatlas(klimaatlas_rcp)
        elif self._sampling_scheme == RainfallSampling.EURO_CORDEX:
            self.initialize_eurocordex(eurocordex_rcp, eurocordex_trajectory)
        elif self._sampling_scheme == RainfallSampling.LINEAR_INCREASE:
            self.initialize_linear_increase()
        elif self._sampling_scheme == RainfallSampling.LINEAR_DECREASE:
            self.initialize_linear_decrease()
        elif self._sampling_scheme == RainfallSampling.DETERMINISTIC:
            self.initialize_deterministic(deterministic_intensity)
        elif self._sampling_scheme == RainfallSampling.CUSTOM_ARRAY:
            self.initialize_custom_array(custom_intensity_array, custom_array_add_noise)
        else:
            raise ValueError(f"Unknown sampling scheme: {self._sampling_scheme}. Choose from {list(RainfallSampling)}.")
        
        # Check if events are to be preloaded to memory. If so, preload the events.
        if self._preload_events_to_memory:
            self.preload_events()

class StormsurgeEvent(Event):
    """
    It defines a storm surge event. 

    Attributes:
        _episode_length (int): Length of the episode in years.
        _n_periods_per_timestep (int): Number of periods per timestep.
        _case_study_area (str): Case study area for the event.
        _case_study (str): Case study for the event.
        _properties (dict): Properties of the rainfall event, such as sampling scheme, events disk location, etc. It can contain the following key-value pairs

            - `sampling_scheme` : Sampling scheme to be used for the events. Please see :class:`maat.events.RainfallSampling` for the available options.
            - `events_disk_location` : Path suffix for the disk location where events are stored in the disk. 
            - `custom_intensity_array` : Custom intensity array to be used for the events. 
            - `custom_array_add_noise` : Whether to add noise to the custom intensity array.
            - `deterministic_intensity` : Intensity to be used for the events if the sampling scheme is set to DETERMINISTIC.
            - `klimaatlas_rcp` : RCP scenario to be used for the events if the sampling scheme is set to KLIMAATLAS.
    """

    def __init__(
            self,
            episode_length: int, 
            periods_per_timestep: int=1,
            case_study_area: str="Esbjerg",
            case_study: str=None,
            properties: dict={},
            ):
        """
        Initialize a Coastal event object.
        """
                
        # Initialize the parent Event class
        super().__init__("StormSurge", episode_length, periods_per_timestep, case_study_area, case_study, properties)

        # Set the required properties for the Rainfall event:
        # sampling scheme and disk location path suffix properties
        assert "sampling_scheme" in self._properties.keys(), "Sampling scheme must be defined in the properties dictionary for the CoastalEvent class."
        assert "events_disk_location" in self._properties.keys(), "Path suffix for the disk location where events are stored must be defined in the properties dictionary for the CoastalEvent class."

        self._sampling_scheme = self._properties["sampling_scheme"]
        self._events_disk_location = self._properties["events_disk_location"]
        
        # Initialize other optional properties if they were defined, otherwise set to default values        
        custom_intensity_array = self._properties.get("custom_intensity_array", [])
        custom_array_add_noise = self._properties.get("custom_array_add_noise", True)
        deterministic_intensity = self._properties.get("deterministic_intensity", 160)
        klimaatlas_rcp = self._properties.get("klimaatlas_rcp", None)
        
        # Initialize the intensity path based on the sampling scheme
        if self._sampling_scheme == StormsurgeSampling.KLIMAATLAS:
            self.initialize_klimaatlas(klimaatlas_rcp)
        elif self._sampling_scheme == StormsurgeSampling.LINEAR_INCREASE:
            self.initialize_linear_increase()
        # elif self._sampling_scheme == StormsurgeSampling.LINEAR_DECREASE:
        #     self.initialize_linear_decrease()
        elif self._sampling_scheme == StormsurgeSampling.DETERMINISTIC:
            self.initialize_deterministic(deterministic_intensity)
        # elif self._sampling_scheme == StormsurgeSampling.CUSTOM_ARRAY:
        #     self.initialize_custom_array(custom_intensity_array, custom_array_add_noise)
        else:
            raise ValueError(f"Unknown sampling scheme: {self._sampling_scheme}. Choose from {list(StormsurgeSampling)}.")

        # Check if events are to be preloaded to memory. If so, preload the events.
        if self._preload_events_to_memory:
            self.preload_events()

    def preload_events(self: object):
        """
        Preload the events to memory if the `preload_to_memory` property is set to True in the properties dictionary.
        It loads the events from disk and stores them in the :attr:`_preloaded_events` attribute.
        """
        if self._preload_events_to_memory:
            self._preloaded_events = {}

            # Initialize the preloaded events dictionary
            for intensity in np.unique(self._intensity_path):
                self._preloaded_events[int(intensity)] = {}

                for barrier_level in range(0, 8): # TODO make barrier level dynamic based on the case study and initialized actions
                    # preload the event map from file based on the intensity    
                    self._preloaded_events[intensity][barrier_level] = self.load_event_map_from_file(sample=intensity, hazard_load_barrier=barrier_level)

        return self._preloaded_events

    def initialize_klimaatlas(
            self: object,
            rcp: str):
        """
        Initialize :attr:`_intensity_path` based on the RCP scenario and the Gumbel distribution parameters derived from the rainfall data from Klimaatlas. 
        It starts by creating a dataframe with the rainfall data for different return periods and RCP scenarios and respective Gumbel distribution parameters.
        Then, it sets the intensity path based on the RCP scenario by sampling rainfall events following the created distributions.
        """

        assert rcp in ["RCP2.6", "RCP4.5", "RCP8.5"], "RCP not defined. Choose between RCP2.6, RCP4.5, or RCP8.5."

        def _fit_gumbel_from_percentiles(p10, mean, p90):
            """Fit Gumbel distribution parameters from 10 and 90 percentiles and mean."""
            def objective(params):
                loc, scale = params
                est_p10 = gumbel_r.ppf(0.1, loc=loc, scale=scale)
                est_p90 = gumbel_r.ppf(0.9, loc=loc, scale=scale)
                est_mean = gumbel_r.mean(loc=loc, scale=scale)
                return (est_p10 - p10)**2 + (est_p90 - p90)**2 + (est_mean - mean)**2

            from scipy.optimize import minimize
            res = minimize(objective, x0=[mean, 10], bounds=[(0, None), (0.1, None)])
            return res.x

        def _initialize_klimaatlas_data():
            """
            Initialize the Klimaatlas data.
            """
            # Klimaatlas data for RCP2.6, RCP4.5, and RCP8.5
            
            if self._case_study_area == "Esbjerg":
                data = [ 
                    {"rcp": "RCP2.6", "period": "2011-2040", "rp": 1,   "mean":  262.65, "p10": 253.56, "p90":  272.4},
                    {"rcp": "RCP2.6", "period": "2041-2070", "rp": 1,   "mean":  276.85, "p10": 276.85, "p90":  296.47},
                    {"rcp": "RCP2.6", "period": "2071-2100", "rp": 1,   "mean":  288.82, "p10": 265.7, "p90":  318.30},
                    {"rcp": "RCP2.6", "period": "2011-2040", "rp": 5,   "mean":  323.36, "p10": 311.12, "p90":  336.46},
                    {"rcp": "RCP2.6", "period": "2041-2070", "rp": 5,   "mean":  337.56, "p10": 318.86, "p90":  359.02},
                    {"rcp": "RCP2.6", "period": "2071-2100", "rp": 5,   "mean":  349.53, "p10": 325.04, "p90":  380.25},
                    {"rcp": "RCP2.6", "period": "2011-2040", "rp": 20,  "mean":  375.65, "p10": 358.01, "p90": 394.5},
                    {"rcp": "RCP2.6", "period": "2041-2070", "rp": 20,  "mean":  389.85, "p10": 367.25, "p90": 415.25},
                    {"rcp": "RCP2.6", "period": "2071-2100", "rp": 20,  "mean":  401.82, "p10": 374.25, "p90": 435.39},
                    {"rcp": "RCP2.6", "period": "2011-2040", "rp": 50,  "mean":  399.65, "p10": 380.28, "p90": 420.23},
                    {"rcp": "RCP2.6", "period": "2041-2070", "rp": 50,  "mean":  413.85, "p10": 389.87, "p90": 440.56},
                    {"rcp": "RCP2.6", "period": "2071-2100", "rp": 50,  "mean":  425.82, "p10": 397.11, "p90": 460.39},
                    {"rcp": "RCP2.6", "period": "2011-2040", "rp": 100, "mean": 413.65, "p10": 391.59, "p90": 436.9},
                    {"rcp": "RCP2.6", "period": "2041-2070", "rp": 100, "mean": 427.85, "p10": 401.65, "p90": 456.68},
                    {"rcp": "RCP2.6", "period": "2071-2100", "rp": 100, "mean": 439.82, "p10": 409.23, "p90": 476.05},

                    {"rcp": "RCP4.5", "period": "2011-2040", "rp": 1,   "mean":  262.89, "p10": 252.8, "p90":  273.43},
                    {"rcp": "RCP4.5", "period": "2041-2070", "rp": 1,   "mean":  279.18, "p10": 262.21, "p90":  298.97},
                    {"rcp": "RCP4.5", "period": "2071-2100", "rp": 1,   "mean":  296.71, "p10": 272.64, "p90":  328.09},
                    {"rcp": "RCP4.5", "period": "2011-2040", "rp": 5,   "mean":  323.6, "p10": 310.59, "p90":  337.3},
                    {"rcp": "RCP4.5", "period": "2041-2070", "rp": 5,   "mean":  339.89, "p10": 321.07, "p90":  361.5},
                    {"rcp": "RCP4.5", "period": "2071-2100", "rp": 5,   "mean":  357.41, "p10": 332.03, "p90":  389.97},
                    {"rcp": "RCP4.5", "period": "2011-2040", "rp": 20,  "mean":  375.89, "p10": 357.7, "p90":  395.17},
                    {"rcp": "RCP4.5", "period": "2041-2070", "rp": 20,  "mean":  392.18, "p10": 369.48, "p90":  417.71},
                    {"rcp": "RCP4.5", "period": "2071-2100", "rp": 20,  "mean":  409.71, "p10": 381.34, "p90": 444.97},
                    {"rcp": "RCP4.5", "period": "2011-2040", "rp": 50,  "mean":  399.89, "p10": 380.02, "p90": 420.86},
                    {"rcp": "RCP4.5", "period": "2041-2070", "rp": 50,  "mean":  416.18, "p10": 392.11, "p90": 443.02},
                    {"rcp": "RCP4.5", "period": "2071-2100", "rp": 50,  "mean":  433.71, "p10": 404.23, "p90": 469.92},
                    {"rcp": "RCP4.5", "period": "2011-2040", "rp": 100, "mean": 413.89, "p10": 391.39, "p90": 437.49},
                    {"rcp": "RCP4.5", "period": "2041-2070", "rp": 100, "mean": 430.18, "p10": 403.89, "p90": 459.13},
                    {"rcp": "RCP4.5", "period": "2071-2100", "rp": 100, "mean": 447.71, "p10": 416.4, "p90": 485.51},

                    {"rcp": "RCP8.5", "period": "2011-2040", "rp": 1,   "mean":  262.24, "p10": 252.1, "p90":  273.52},
                    {"rcp": "RCP8.5", "period": "2041-2070", "rp": 1,   "mean":  281.89, "p10": 263.02, "p90":  309.81},
                    {"rcp": "RCP8.5", "period": "2071-2100", "rp": 1,   "mean":  313.87, "p10": 284.71, "p90":  373.55},
                    {"rcp": "RCP8.5", "period": "2011-2040", "rp": 5,   "mean":  322.95, "p10": 309.91, "p90":  337.25},
                    {"rcp": "RCP8.5", "period": "2041-2070", "rp": 5,   "mean":  342.6, "p10": 342.6, "p90":  371.88},
                    {"rcp": "RCP8.5", "period": "2071-2100", "rp": 5,   "mean":  374.58, "p10": 374.58, "p90":  434.9},
                    {"rcp": "RCP8.5", "period": "2011-2040", "rp": 20,  "mean":  375.24, "p10": 357.03, "p90":  394.97},
                    {"rcp": "RCP8.5", "period": "2041-2070", "rp": 20,  "mean":  394.89, "p10": 370.72, "p90": 427.25},
                    {"rcp": "RCP8.5", "period": "2071-2100", "rp": 20,  "mean":  426.87, "p10": 394.02, "p90": 488.74},
                    {"rcp": "RCP8.5", "period": "2011-2040", "rp": 50,  "mean":  399.24, "p10": 379.35, "p90": 420.64},
                    {"rcp": "RCP8.5", "period": "2041-2070", "rp": 50,  "mean":  418.89, "p10": 393.42, "p90": 452.31},
                    {"rcp": "RCP8.5", "period": "2071-2100", "rp": 50,  "mean": 450.87, "p10": 417.05, "p90": 513.3},
                    {"rcp": "RCP8.5", "period": "2011-2040", "rp": 100, "mean": 413.24, "p10": 390.72, "p90": 437.23},
                    {"rcp": "RCP8.5", "period": "2041-2070", "rp": 100, "mean": 432.89, "p10": 405.32, "p90": 468.06},
                    {"rcp": "RCP8.5", "period": "2071-2100", "rp": 100, "mean": 464.87, "p10": 429.43, "p90": 528.26},
                ]
            else:
                raise ValueError("Error: Case study area not Implemented yet. Only Esbjerg is implemented.")
            df = pd.DataFrame(data)

            for i, row in df.iterrows():
                # Fit Gumbel distribution parameters from percentiles
                loc, scale = _fit_gumbel_from_percentiles(row["p10"], row["mean"], row["p90"])
                df.at[i, "gumbel_loc"] = loc
                df.at[i, "gumbel_scale"] = scale

            return df
        
        def _sample_klimaatlas(
                klimaatlas_data: pd.DataFrame,
                year: int,
                rcp: str):
            """
            Sample an event from the klimaatlas data.
            """

            # Define return periods and their probabilities (discrete)
            return_periods = np.array([1, 5, 20, 50, 100])
            rp_probabilities = 1 / return_periods
            rp_probabilities /= rp_probabilities.sum()  # normalize to sum to 1
            # Sample a return period based on the defined probabilities
            rp = np.random.choice(return_periods, p=rp_probabilities)

            # Check current year and select the corresponding rainfall amounts
            if year >= 0 and year <= 18: # 2011 - 2040
                period = "2011-2040"
            elif year >= 19 and year <= 48: # 2041 - 2070
                period = "2041-2070"
            elif year >= 48 and year <= 77: # 2071 - 2100
                period = "2071-2100"
            else:
                raise ValueError("Year out of range defined.")

            assert rcp in ["RCP2.6", "RCP4.5", "RCP8.5"], "RCP not defined. Choose between RCP2.6, RCP4.5, or RCP8.5."
                
            match = klimaatlas_data[(klimaatlas_data["rcp"] == rcp) & (klimaatlas_data["period"] == period) & (klimaatlas_data["rp"] == rp)]
            if not match.empty:
                row = match.iloc[0]
                coastal_flood_sampled = gumbel_r.rvs(loc=row["gumbel_loc"], scale=row["gumbel_scale"])

                # Round the rainfall amount to the nearest 4 mm since thats how we got the data
                sampled_coastal_flood_rounded = round(coastal_flood_sampled / 10) * 10
                sampled_coastal_flood_rounded = max(0, min(600, sampled_coastal_flood_rounded))  # Ensure it's within the valid range
            
            return sampled_coastal_flood_rounded

        # Initialize the data
        data = _initialize_klimaatlas_data()

        # Initialize the intensity path based on the RCP scenario
        self._intensity_path = np.zeros((self._episode_length, self._n_periods_per_timestep), dtype=int)
        for year_i in range(self._episode_length):
            for period_i in range(self._n_periods_per_timestep):
                self._intensity_path[year_i, period_i] = _sample_klimaatlas(data, year_i, rcp=rcp)

    def initialize_linear_increase(
            self: object):
        """
        Initialize :attr:`_intensity_path` based on a linear increase sampling scheme.
        The intensity path is created by generating a sequence of intensities that increase linearly from 4 mm to 160 mm, repeated for each period in the episode length.
        """
        # Create a linear increase
        self._intensity_path = np.arange(10, 601, 10)
        self._intensity_path = np.pad(self._intensity_path, (0, self._episode_length - self._intensity_path.shape[0]), mode='edge')
        # Reshape the intensity path to match the episode length and periods per timestep
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)

    # def initialize_linear_decrease(
    #         self: object):
    #     """
    #     Initialize :attr:`_intensity_path` based on a linear decrease sampling scheme.
    #     The intensity path is created by generating a sequence of intensities that decrease linearly from 160 mm to 4 mm, repeated for each period in the episode length.
    #     """
    #     # Create a linear decrease from 160 mm to 4 mm, with a step of 4 mm
    #     self._intensity_path = np.arange(160, 3, -4)
    #     self._intensity_path = np.repeat(self._intensity_path, 2)
    #     # Repeat the intensity values for each period in the episode length
    #     self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)
    
    def initialize_deterministic(
            self: object,
            intensity: int):
        """
        Initialize :attr:`_intensity_path` based on a deterministic sampling scheme.
        The intensity path is created by filling the entire episode length with the same intensity value, repeated for each period in the episode length.

        Args:
            intensity (int): The intensity value to fill the intensity path with.
        """
        
        # Fill the intensity path with the same intensity value
        self._intensity_path = np.full(self._episode_length, intensity)
        # Repeat the intensity value for each period in the episode length
        self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)
    
    # def initialize_custom_array(
    #         self: object,
    #         intensity_array: list,
    #         add_noise: bool=True):
    #     """
    #     Initialize :attr:`_intensity_path` based on a custom array.
    #     The intensity path is created by filling the episode length with the provided intensity array, which should be a list of integers representing rainfall intensities in mm.
    #     The intensities are rounded to the nearest multiple of 4 mm and clipped to the range of 4 mm to 160 mm. If `add_noise` is True, random noise is added to the intensity values.
        
    #     Args:
    #         intensity_array (list): A list of integers representing rainfall intensities in mm. The length of this list must match the episode length.
    #         add_noise (bool): If True, random noise is added to the intensity values. Noise is set to be -4, 0, or +4 mm.
    #     """
    #     assert len(intensity_array) == self._episode_length, "Intensity path length must match episode length."
        
    #     self._intensity_path = intensity_array
        
    #     if add_noise:
    #         # Add noise: choose from -4, 0, +4 mm
    #         noise = np.random.choice([-4, 0, 4], size=self._episode_length)
    #         self._intensity_path = np.array(self._intensity_path) + noise.tolist()

    #     # Round the intensity values to the nearest multiple of 4 mm and clip to the range of 4 mm to 160 mm
    #     self._intensity_path = [max(4, min(160, round(x / 4) * 4)) for x in self._intensity_path]
    #     # Repeat the intensity values for each period in the episode length
    #     self._intensity_path = np.vstack([self._intensity_path] * self._n_periods_per_timestep).reshape(self._episode_length, -1)

    def load_event_map_from_file(
            self: object,
            sample: int,
            hazard_load_barrier: int = 0,
            **kwargs):
        """
        Load the stormsurge event map from file based on the sampled intensity. Allowed file types are 'hdf5', 'pickle', or 'tif'.
        The file type is determined by the :attr:`_events_disk_location` attribute, which is a suffix of the a path to a stored event file.

        Args:
            sample (int): Sampled intensity of the event. It is used to determine the filename of the event map.
        
        Returns:
            climada.hazard.Hazard: The rainfall event map loaded from file.

        Raises:
            ValueError: If the hazard file type is not defined. Allowed types are 'hdf5', 'pickle', or 'tif'.
        """

        if "hdf5" in self._events_disk_location:
            if "resampled_" in self._events_disk_location:
                # sample is probably in cm. Filenames are in meters. Let's convert it
                sample = sample / 100
                filename = "WD_{}_m_{}barrier.hdf5".format(sample, hazard_load_barrier)
            else:
                filename = "{}m.hdf5".format(sample)

            # hazard_file = os.path.join(DATA_LOCATION_O_DRIVE, "data", "rain", "hdf5", "{}mm.hdf5".format(rain_event))
            if os.path.exists(os.path.join(DATA_LOCATION_LOCAL, "09.coastal", self._case_study_area, self._case_study_area, self._events_disk_location, filename)):
                event_file = os.path.join(DATA_LOCATION_LOCAL, "09.coastal", self._case_study_area, self._case_study_area, self._events_disk_location, filename)
            else:
                event_file = os.path.join(DATA_LOCATION_LOCAL, "09.coastal", self._case_study_area, self._events_disk_location, filename)
            coastal_event = Hazard().from_hdf5(event_file)
            coastal_event.intensity.data = np.nan_to_num(coastal_event.intensity.data, nan=0)
            coastal_event.intensity.eliminate_zeros()
            coastal_event.intensity = coastal_event.intensity.tocsc()
        
        elif "tif" in self._events_disk_location:
            if self._case_study_area == "Copenhagen":
                raise ValueError("Copenhagen is not implemented yet for CoastalEvent class.")
            
            elif self._case_study_area == "Esbjerg":
                if "resampled_" in self._events_disk_location:

                    filename = "WD_{}_m_{}_m_barrier.tif".format(sample, hazard_load_barrier)
                else:
                    raise ValueError("Esbjerg is not implemented yet for CoastalEvent class with tif files that are not resampled.")

            event_file = os.path.join(DATA_LOCATION_LOCAL, "09.coastal", self._case_study_area, self._events_disk_location, filename)
            coastal_event = Hazard().from_raster(event_file,
                                                 attrs={'frequency': np.ones(1)/1}, 
                                                 haz_type='RainEvent',
                                                 src_crs='EPSG:25832',)
            coastal_event.intensity.data = np.nan_to_num(coastal_event.intensity.data, nan=0)
            coastal_event.intensity.eliminate_zeros()
            coastal_event.intensity = coastal_event.intensity.tocsc()

        else:
            raise ValueError("Hazard file type not defined. Types allowed are hdf5, pickle, or tif.")
        
        return coastal_event
        
    def reset(
            self: object):
        """
        Reset the event by re-initializing the intensity path based on the sampling scheme.
        """

        # Re-initialize optional properties if they were defined, otherwise set to default values        
        custom_intensity_array = self._properties.get("custom_intensity_array", [])
        custom_array_add_noise = self._properties.get("custom_array_add_noise", True)
        deterministic_intensity = self._properties.get("deterministic_intensity", 160)
        klimaatlas_rcp = self._properties.get("klimaatlas_rcp", "RCP8.5")
        
        # Initialize the intensity path based on the sampling scheme
        if self._sampling_scheme == StormsurgeSampling.KLIMAATLAS:
            self.initialize_klimaatlas(klimaatlas_rcp)
        elif self._sampling_scheme == StormsurgeSampling.LINEAR_INCREASE:
            self.initialize_linear_increase()
        # elif self._sampling_scheme == StormsurgeSampling.LINEAR_DECREASE:
        #     self.initialize_linear_decrease()
        elif self._sampling_scheme == StormsurgeSampling.DETERMINISTIC:
            self.initialize_deterministic(deterministic_intensity)
        # elif self._sampling_scheme == StormsurgeSampling.CUSTOM_ARRAY:
        #     self.initialize_custom_array(custom_intensity_array, custom_array_add_noise)
        else:
            raise ValueError(f"Unknown sampling scheme: {self._sampling_scheme}. Choose from {list(StormsurgeSampling)}.")