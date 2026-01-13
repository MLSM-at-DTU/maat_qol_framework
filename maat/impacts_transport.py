#!python
"""
Computes direct and indirect impacts on transport.
"""
from __future__ import annotations

# General imports
import numpy as np 
import pandas as pd

# Climada imports
from climada.entity import Exposures


class ImpactsTransportModel(object):
    """
    Model to compute the direct and indirect impacts on transport.

    Attributes:
        world: World object
        days_per_period (float): Number of days per period. It is calculated as 365 divided by the number of periods per time step in the world object.
        direct_damage_infrastructure_mode (dict): Direct damage to infrastructure for each transport mode. 
                                                  Keys are transport modes and values are numpy arrays with the same length as the number of zones.
        direct_damage_infrastructure (np.ndarray): Direct damage to infrastructure aggregated across all transport modes. It has the same size as the number of zones.
        indirect_damage_notravel_mode (dict): Indirect damage due to no travel (trip cancellation) for each transport mode. 
                                              Keys are transport modes and values are numpy arrays with the same length as the number of zones.
        indirect_damage_notravel (np.ndarray): Indirect damage due to no travel (trip cancellation) aggregated across all transport modes. It has the same size as the number of zones.
        indirect_damage_delays_mode (dict): Indirect damage due to delays for each transport mode. 
                                            Keys are transport modes and values are numpy arrays with the same length as the number of zones.
        indirect_damage_delays (np.ndarray): Indirect damage due to delays aggregated across all transport modes. It has the same size as the number of zones.  
    """
    def __init__(self, 
                 world):
        """
        Initialize the module by creating properties that will hold results in the end.
        """
        import maat.transport as transport

        # Save the world object
        self.world = world
        
        # Calculate the number of days per period based on the world object
        self.days_per_period = 365 / self.world.periods_per_time_step

        # To hold results for each transport mode
        self.direct_damage_infrastructure_mode = {str(transport_mode): np.zeros(len(self.world.taz_zones_ids)) for transport_mode in self.world.transport_modes}
        self.indirect_damage_notravel_mode = {str(transport_mode): np.zeros(len(self.world.taz_zones_ids)) for transport_mode in self.world.transport_modes}
        self.indirect_damage_delays_mode = {str(transport_mode): np.zeros(len(self.world.taz_zones_ids)) for transport_mode in self.world.transport_modes}

        # To hold aggregated results across all transport modes
        self.direct_damage_infrastructure = np.zeros(len(self.world.taz_zones_ids))
        self.indirect_damage_notravel = np.zeros(len(self.world.taz_zones_ids))
        self.indirect_damage_delays = np.zeros(len(self.world.taz_zones_ids))

    def compute_impacts_from_predictions(
            self: object,
            predictions: np.ndarray):
        """
        Computes impacts from predictions.
        """
        
        for transport_mode in self.world.transport_modes:
            self.direct_damage_infrastructure_mode[str(transport_mode)] = predictions[str(transport_mode)]["direct_damage_infrastructure"]
            self.indirect_damage_notravel_mode[str(transport_mode)] = predictions[str(transport_mode)]["indirect_damage_notravel"]
            self.indirect_damage_delays_mode[str(transport_mode)] = predictions[str(transport_mode)]["indirect_damage_delays"]
        
        # Aggregate all modes impacts
        self.aggregate_impacts_for_all_transport_modes()
        
    def compute_direct_impact_over_lines(
            self: object,
            network: Exposures):
        """
        Computes the EAI (Expected Annual Impact) over lines (exposures). It uses the "value" and "mdr" columns and sets a new "eai" column in the Exposures. This function is adapted from Climada.
        
        Args:
            network (Exposures): Exposures object containing the network (edges) data.
        """
        
        if "value" not in network.gdf.columns or "mdr" not in network.gdf.columns:
            raise ValueError("MDR or Value not available in network assets to compute EAI.")

        # get eai at each line segment centroid
        network.gdf["eai"] = network.gdf["value"] * network.gdf["mdr"]

    def compute_infrastructure_impacts(
            self: object,
            transport_mode: "transport.TransportMode",
            assets_set: dict):
        """
        Computes direct transport infrastructure impacts for a transport mode. 
        Results are saved in the :attr:`direct_damage_infrastructure_mode` property, 
        which is a dictionary where keys are transport modes and values are numpy arrays with the same length as the number of zones.

        Args:
            transport_mode (transport.TransportMode): Transport mode to compute impacts for.
            assets_set (dict): Dictionary containing the network assets to compute impacts for each transport mode.
        """

        network = assets_set[str(transport_mode) + "_network"]

        # Compute impact (Expected Annual Impact) over network assets
        self.compute_direct_impact_over_lines(network)

        # Group damages by zones
        self.direct_damage_infrastructure_mode[str(transport_mode)] = network.gdf.groupby('region_id')['eai'].sum().reindex(self.world.taz_zones_ids).values

    def compute_travel_impacts(
            self: object,
            transport_mode: "transport.TransportMode",
            trip_distribution: dict,
            trip_duration: dict,
            value_of_time_delay_person_per_hour: dict={"CAR": 213 * 1.03, 
                                                       "BICYCLE": 180 * 1.03, 
                                                       "ON_FOOT": 180 * 1.03},
            value_of_time_no_travel: dict={"CAR": 213 * 1.03 * 0.8,
                                           "BICYCLE": 180 * 1.03 * 0.8,
                                           "ON_FOOT": 180 * 1.03 * 0.8},
            time_threshold_for_trip_cancellation: float=5):
        """
        Computes indirect transport-related impacts, namely travel delays and trip cancellation. 
        Results are saved in the :attr:`indirect_damage_delays_mode` and :attr:`indirect_damage_notravel_mode` properties respectively, 
        which is a dictionary where keys are transport modes and values are numpy arrays with the same length as the number of zones.

        Args:
            transport_mode (transport.TransportMode): Transport mode to compute impacts for.
            trip_distribution (dict): Dictionary containing the trip distribution data for each transport mode.
            trip_duration (dict): Dictionary containing the trip duration data for each transport mode.
            value_of_time_delay_person_per_hour (dict): Dictionary containing the value of time for delays for each transport mode. Default values are set based on TERESA and adjusted to 2023.
            value_of_time_no_travel (dict): Dictionary containing the value of time for no travel (trip cancellation) for each transport mode. Default values are set based on TERESA, adjusted to 2023, and adjusted to 80% of the default trip value.
            time_threshold_for_trip_cancellation (float): Threshold in hours to consider a trip as cancelled. Default is set to 15 hours. Trips longer than this threshold are considered as cancelled.

        Returns:
            delay_matrix (pd.DataFrame): DataFrame containing the delay impacts for each pairs of zones.
            notravel_matrix (pd.DataFrame): DataFrame containing the no travel impacts for each pairs of zones.
        """

        # Values of time for driving from TERESA (https://www.man.dtu.dk/myndighedsbetjening/teresa-og-transportoekonomiske-enhedspriser) for 2022, adjusted to 2023
        # Values of time for cycling from TERESA (https://www.man.dtu.dk/myndighedsbetjening/teresa-og-transportoekonomiske-enhedspriser) for 2022, adjusted to 2023
        # Values of time for walking assumed to be equal to cycling

        # Values for trip cancellation are based on "Travel Costs Associated with Flood Closures of State Highways near Centralia/Chehalis, Washington" and 
        # "Flood immunity for a road or bridge: what benefits it can bring to road users, road authority and broad community?". 
        # We take 80% of the value of time for delays as the value of time for trip cancellations.

        trip_distribution_impacted = trip_distribution[str(transport_mode)]["impacted"]
        trip_distribution_original = trip_distribution[str(transport_mode)]["original"]

        trip_duration_impacted = trip_duration[str(transport_mode)]["impacted"] / 3600  # convert to hours
        trip_duration_original = trip_duration[str(transport_mode)]["original"] / 3600  # convert to hours
        delta_trip_duration = ((trip_duration_impacted - trip_duration_original)).fillna(0.) # in hours 

        # Compute no travel impacts
        notravel_matrix = np.where(trip_duration_impacted >= time_threshold_for_trip_cancellation, # if trip longer than 24 hours # trip_duration_impacted == np.inf, 
                                   trip_duration_original.replace(np.inf, 0.).values * trip_distribution_impacted.values * value_of_time_no_travel[str(transport_mode)], 
                                   0)
        notravel_matrix = pd.DataFrame(notravel_matrix, index=trip_duration_impacted.index, columns=trip_duration_impacted.columns)

        # Compute delay impacts
        delay_matrix = np.where(delta_trip_duration.values < time_threshold_for_trip_cancellation, # if trip longer than 24 hours 
                                delta_trip_duration.values * trip_distribution_impacted.values * value_of_time_delay_person_per_hour[str(transport_mode)], 
                                0)
        delay_matrix = pd.DataFrame(delay_matrix, index=delta_trip_duration.index, columns=delta_trip_duration.columns)

        # Aggregate impacts by zones
        self.indirect_damage_delays_mode[str(transport_mode)] = delay_matrix.sum().values * self.days_per_period
        self.indirect_damage_notravel_mode[str(transport_mode)] = notravel_matrix.sum().values * self.days_per_period

        return delay_matrix, notravel_matrix

    def aggregate_impacts_for_all_transport_modes(
            self: object,
            assets_set: dict):
        """
        Aggregates all impacts over all transport modes. 
        This function sums the direct damage to infrastructure, indirect impacts due to delays, and indirect impacts 
        due to no travel across all transport modes.
        
        The results are stored in the :attr:`direct_damage_infrastructure`, :attr:`indirect_damage_delays`, and 
        :attr:`indirect_damage_notravel` properties, which are numpy arrays with the same size as the number of zones.
        """

        # For direct damage to infrastructure, we need to filter for overlapping assets across modes as, e.g., roads are used by both cars and bicycles
        # Get all networks
        list_of_networks = [assets_set[str(transport_mode) + "_network"].gdf for transport_mode in self.world.transport_modes]
        # Get unique edges across all networks
        edges = pd.concat(list_of_networks).drop_duplicates(subset=["u", "v", "length", "water_depth"])
        # Group damages by zones
        self.direct_damage_infrastructure = edges.groupby('region_id')['eai'].sum().reindex(self.world.taz_zones_ids).values

        #self.direct_damage_infrastructure = np.sum([self.direct_damage_infrastructure_mode[transport_mode] for transport_mode in self.direct_damage_infrastructure_mode.keys()], axis=0)

        # For indirect impacts, we can sum directly because they are independent
        self.indirect_damage_delays = np.sum([self.indirect_damage_delays_mode[transport_mode] for transport_mode in self.indirect_damage_delays_mode.keys()], axis=0)
        self.indirect_damage_notravel = np.sum([self.indirect_damage_notravel_mode[transport_mode] for transport_mode in self.indirect_damage_notravel_mode.keys()], axis=0)

    def compute_impacts_for_transport_mode(
            self: object,
            transport_mode: "transport.TransportMode",
            assets_set: dict,
            trip_distribution: dict,
            trip_length: dict):
        """
        Computes direct and indirect transport-related impacts to a specific transport mode.
        
        Args:
            transport_mode (transport.TransportMode): Transport mode to compute impacts for.
            assets_set (dict): Dictionary containing the network assets to compute impacts for each transport mode.
            trip_distribution (dict): Dictionary containing the trip distribution data for each transport mode.
            trip_length (dict): Dictionary containing the trip length data for each transport mode.
        """

        # Compute infrastructure-related impacts
        self.compute_infrastructure_impacts(transport_mode,
                                            assets_set)

        # Compute travel-related impacts
        self.compute_travel_impacts(transport_mode,
                                    trip_distribution,
                                    trip_length)

    def compute_all_impacts(
            self: object,
            transport_modes: list,
            assets_set: dict,
            trip_distribution: dict,
            trip_length: dict):
        """
        Computes all transport-related impacts for all transport modes and aggregates them.
        
        Args:
            transport_modes (list): List of transport modes to compute impacts for.
            assets_set (dict): Dictionary containing the network assets to compute impacts for each transport mode.
            trip_distribution (dict): Dictionary containing the trip distribution data for each transport mode.
            trip_length (dict): Dictionary containing the trip length data for each transport mode.
        """

        # Compute impacts for each transport mode
        for transport_mode in transport_modes:
            self.compute_impacts_for_transport_mode(
                transport_mode,
                assets_set,
                trip_distribution,
                trip_length)
            
        # Aggregate all modes impacts
        self.aggregate_impacts_for_all_transport_modes(assets_set)

    def reset(self: object):
        """
        Resets the model by reinitializing the properties that hold results.
        This is useful to clear previous results before computing new impacts.
        """

        for transport_mode in self.world.transport_modes:
            # Reset direct damage to infrastructure for each transport mode
            self.direct_damage_infrastructure_mode[str(transport_mode)] = np.zeros(len(self.world.taz_zones_ids))

            # Reset indirect damage for each transport mode
            self.indirect_damage_notravel_mode[str(transport_mode)] = np.zeros(len(self.world.taz_zones_ids))
            self.indirect_damage_delays_mode[str(transport_mode)] = np.zeros(len(self.world.taz_zones_ids))

        # Reset aggregated results
        self.direct_damage_infrastructure = np.zeros(len(self.world.taz_zones_ids))
        self.indirect_damage_notravel = np.zeros(len(self.world.taz_zones_ids))
        self.indirect_damage_delays = np.zeros(len(self.world.taz_zones_ids))


