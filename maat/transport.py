#!python
"""
Defines the transport simulation and associated functionalities.
"""

# General imports
import concurrent.futures
import copy
from enum import Enum
import geopandas as gpd
from haversine import haversine
import igraph as ig
import itertools
import h3
import networkx as nx
import numpy as np 
import os
import osmnx as ox
import pandas as pd
from pathlib import Path
import pickle
import random
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree
import shapely as shp
from shapely.geometry import shape, Point, LineString, Polygon, MultiPolygon
import time

# Filter out warnings from climada, set logger for our own warnings
import logging
logging.getLogger('climada').setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

# Custom imports
from maat.config import *

import sys
sys.path.append(os.path.join(CODE_PATH, "external_packages", "stable_tree_labelling", ""))
import stable_tree_labelling as stl


class TransportNetworkType(Enum):
    """
    Transport network type.
    """
    
    SIMPLIFIED = 0
    """
    Simplified transport network (centroids of TAZ and edges connecting them). 
    
    .. attention::    
        
        Some code may not be compatible with this option.
    """
    FULL = 1
    """
    Full transport network (all roads). All code should be compatible with this option.
    """

    def __str__(self):
        """Return the name of the transport network type."""
        return self.name
    
    def __repr__(self):
        """Return the name of the transport network type."""
        return self.name
    

class TransportMode(Enum):
    """
    Transport mode.
    """

    CAR = "driving"
    """
    Motorized car (passenger or taxi).
    """
    BICYCLE = "cycling"
    """
    Bicycle.
    """
    ON_FOOT = "walking"
    """
    Foot.
    """
    ALL_TRANSIT_FOOT = "all_transit_foot"
    """
    All transit modes (bus, train, metro) combined with foot.
    """
    BUS_FOOT = "bus_foot"
    """
    Bus combined with foot.
    """
    TRAIN_FOOT = "train_foot"
    """
    Train combined with foot.
    """
    METRO_FOOT = "metro_foot"
    """
    Metro combined with foot.
    """

    def __str__(self):
        """Return the name of the transport mode."""
        return self.name
    
    def __repr__(self):
        """Return the name of the transport mode."""
        return self.name
   
   
def max_speed_per_water_depth_walking(
        water_depths: np.ndarray,
        base_speeds: np.ndarray,
        gravitational_aceleration: float = 9.8,
        flood_water_speed: float = 0,
        max_allowed_depth: float=1500,
        min_speed: float=3):
    """
    Computes the maximum speed for walking given water depths. Returns speed in km/h.
    If computed speed is below a threshold ``min_speed``, it is set to 0 to avoid numerical approximation issues.
    This function uses the formula from *Dias et al. (2021). Evacuation under flooded conditions: Experimental investigation of the influence of water depth on walking behaviors*.
    
    Args:
        water_depths (np.ndarray): Water depths in meters.
        base_speeds (np.ndarray): Base speeds in km/h.
        gravitational_aceleration (float): Gravitational acceleration in m/s^2. Default is 9.8.
        flood_water_speed (float): Flood water speed in m/s. Default is 0.
        max_allowed_depth (float): Maximum allowed depth in mm. Default is 1500.
        min_speed (float): Minimum speed in km/h. Speeds below this threshold are set to 0.

    Returns:
        np.ndarray: Maximum speeds in km/h.
    """

    # depth in meters
    depths = water_depths

    # initialize speeds array
    speeds = base_speeds
    
    # if depth larger than 1500mm, we assume segment is untraversable
    speeds[depths > max_allowed_depth] = 0
    
    # compute speeds with impacts
    mask = (depths > 0) & (depths <= max_allowed_depth)
    # formula from https://www.sciencedirect.com/science/article/pii/S2212420921001588
    speeds_with_impacts = .6629 * (((depths[mask] * (flood_water_speed ** 2))/ gravitational_aceleration) + ((depths[mask])/ 2) ** (-.103)) * 3.6
    
    # compare with base speeds and set minimum speed
    speeds[mask] = np.minimum(speeds_with_impacts, base_speeds[mask])

    # Ensure minimum speed is not below a threshold. If so, set to 0.
    speeds[speeds < min_speed] = 0.

    return speeds


def max_speed_per_water_depth_cycling(
        water_depths: np.ndarray,
        base_speeds: np.ndarray,
        max_allowed_depth: float=200,
        min_speed: float=3):
    """
    Computes the maximum speed for cycling given water depths. Returns speed in km/h.
    If computed speed is below a threshold ``min_speed``, it is set to 0 to avoid numerical approximation issues.
    
    Args:
        water_depths (np.ndarray): Water depths in meters.
        base_speeds (np.ndarray): Base speeds in km/h.
        max_allowed_depth (float): Maximum allowed depth in mm.
        min_speed (float): Minimum speed in km/h. Speeds below this threshold are set to 0.
    
    Returns:
        np.ndarray: Maximum speeds in km/h.
    """

    # depths in millimeters
    depths = water_depths * 1000

    # initialize speeds array
    speeds = base_speeds
    
    # if depth larger than 300mm, we assume segment is untraversable
    speeds[depths > max_allowed_depth] = 0
    
    # compute speeds with impacts
    mask = (depths > 0) & (depths <= max_allowed_depth)
    speeds_with_impacts = (16.2 - (16.2 / np.log(2)) * np.log((1/max_allowed_depth) * depths[mask] + 1))
    
    # Compare with base speeds and set minimum speed
    speeds[mask] = np.minimum(speeds_with_impacts, base_speeds[mask])

    # Ensure minimum speed is not below a threshold. If so, set to 0.
    speeds[speeds < min_speed] = 0.
    
    return speeds


def max_speed_per_water_depth_driving(
        water_depths: np.ndarray,
        base_speeds: np.ndarray,
        max_allowed_depth: float=300,
        min_speed: float=3):
    """
    Computes the maximum speed for driving given water depths.  Returns speed in km/h. 
    If computed speed is below a threshold ``min_speed``, it is set to 0 to avoid numerical approximation issues.
    Fuction from *Pregnolato et al. (2017). The impact of flooding on road transport: A depth-disruption function*
    
    Args:
        water_depths (np.ndarray): Water depths in meters.
        base_speeds (np.ndarray): Base speeds in km/h.
        max_allowed_depth (float): Maximum allowed depth in mm.
        min_speed (float): Minimum speed in km/h. Speeds below this threshold are set to 0.

    Returns:
        np.ndarray: Maximum speeds in km/h.
    """

    # depths in millimeters
    depths = water_depths * 1000
    
    # initialize speeds array
    speeds = base_speeds #np.full_like(depths, max_speed_noimpacts)
    
    # if depth larger than 300mm, we assume segment is untraversable
    speeds[depths > max_allowed_depth] = 0
    
    # compute speeds with impacts
    mask = (depths > 0) & (depths <= max_allowed_depth)
    speeds_with_impacts = 0.0009 * (depths[mask] ** 2) - 0.5529 * depths[mask] + 86.9448
    
    # Compare with base speeds
    speeds[mask] = np.minimum(speeds_with_impacts, base_speeds[mask])

    # Ensure minimum speed is not below a threshold. If so, set to 0.
    speeds[speeds < min_speed] = 0.

    return speeds


def max_speed_per_water_depth(
        water_depths: np.ndarray,
        base_speeds: np.ndarray,
        edge_type: np.array,
        transport_mode: TransportMode):
    """
    Computes the travel speed given water depths.
    
    Args:
        water_depths (np.ndarray): Water depths in meters.
        base_speeds (np.ndarray): Base speeds in km/h.
        edge_type (np.array): Edge type (e.g., 'private_car', 'private_bicycle', 'private_walk', 'transit_bus').
        transport_mode (TransportMode): Transport mode.

    Returns:
        np.ndarray: Maximum speeds in km/h.
    """
    
    if transport_mode is TransportMode.CAR:
        return max_speed_per_water_depth_driving(water_depths, base_speeds)
    
    elif transport_mode is TransportMode.BICYCLE:
        return max_speed_per_water_depth_cycling(water_depths, base_speeds)
    
    elif transport_mode is TransportMode.ON_FOOT:
        return max_speed_per_water_depth_walking(water_depths, base_speeds)
    
    elif transport_mode is TransportMode.BUS_FOOT:
        speeds = np.copy(base_speeds)

        mask_walk = edge_type == "private_walk"
        if np.any(mask_walk):
            speeds[mask_walk] = max_speed_per_water_depth_walking(
                water_depths[mask_walk], base_speeds[mask_walk]
            )
        print(speeds[mask_walk])
        # Mask for bus edges (use driving function)
        mask_bus = edge_type == "transit_bus"
        if np.any(mask_bus):
            speeds[mask_bus] = max_speed_per_water_depth_driving(
                water_depths[mask_bus], base_speeds[mask_bus]
            )
        print(speeds[mask_bus])

    else:
        raise TypeError("Transport mode specified not available: {}".format(transport_mode))


def add_speed_to_graph(
        G: nx.MultiDiGraph,
        transport_mode: TransportMode.CAR,
    ):
    """
    Adds speed attributes to graph edges for a given transport mode.
    
    Args:
        G (nx.MultiDiGraph): Graph to add speed attributes to.
        mode (TransportMode): Transport mode.
    
    Returns:
        nx.MultiDiGraph: Graph with speed attributes added.
    """
    if transport_mode is TransportMode.CAR:
        G = _add_speed_to_graph_driving(G)
    elif transport_mode is TransportMode.BICYCLE:
        G = _add_speed_to_graph_cycling(G)
    elif transport_mode is TransportMode.ON_FOOT:
        G = _add_speed_to_graph_walking(G)
    else:
        raise TypeError("Transport mode specified not available: {}".format(transport_mode))

    return G


def _add_speed_to_graph_driving(
        G: nx.MultiDiGraph,
    ):
    """
    Adds default driving speeds to graph edges.
    
    Args:
        G (nx.MultiDiGraph): Graph to add speed attributes to.
    
    Returns:
        nx.MultiDiGraph: Graph with speed attributes added.
    """
    return ox.add_edge_speeds(G)


def _add_custom_speed_to_graph(
        G: nx.MultiDiGraph,
        fallback_speed: int,
        highway_types: list = ['busway', 'disused', 'living_street', 'motorway', 'motorway_link', 'primary', 'primary_link', 'residential', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'trunk', 'trunk_link', 'unclassified']):
    """
    Add custom speeds to graph edges based on highway types.

    Args:
        G (nx.MultiDiGraph): Graph to add speed attributes to.
        fallback_speed (int): Default speed in km/h.
        highway_types (list): List of highway types to assign default speeds to.

    Returns:
        nx.MultiDiGraph: Graph with speed attributes added.
    """

    # assign default highway speeds for all available highway types
    hwy_speeds = dict([(type, fallback_speed) for type in highway_types])

    # get graph edges
    edges = ox.graph_to_gdfs(G, nodes=False, fill_edge_geometry=False)

    hwy_speed_avg = pd.Series(hwy_speeds).dropna()
    edges["highway"] = edges["highway"].map(lambda x: x[0] if isinstance(x, list) else x)
    edges["speed_kph"] = None

    # for each edge missing speed data, assign it the imputed value for itshighway type
    for hwy, group in edges.groupby("highway"):
        if hwy not in hwy_speed_avg:
            hwy_speed_avg.loc[hwy] = np.mean(group["speed_kph"])
    hwy_speed_avg = hwy_speed_avg.fillna(fallback_speed).fillna(np.mean(hwy_speed_avg))

    speed_kph = (
        edges[["highway", "speed_kph"]].set_index("highway").iloc[:, 0].fillna(hwy_speed_avg)
    )

    # add speed kph attribute to graph edges
    edges["speed_kph"] = speed_kph.to_numpy()
    nx.set_edge_attributes(G, values=edges["speed_kph"], name="speed_kph")

    return G


def _add_speed_to_graph_cycling(
        G: nx.MultiDiGraph,
        fallback_speed: int = 16.2):
    """
    Adds custom cycling speeds to graph edges.
    
    Args:
        G (nx.MultiDiGraph): Graph to add speed attributes to.
        fallback_speed (int): Default speed in km/h.
    
    Returns:
        nx.MultiDiGraph: Graph with speed attributes added.
    """
    return _add_custom_speed_to_graph(G, fallback_speed)


def _add_speed_to_graph_walking(
        G: nx.MultiDiGraph,
        fallback_speed: int = 5.65):
    """
    Adds custom walking speeds to graph edges.
    
    Args:
        G (nx.MultiDiGraph): Graph to add speed attributes to.
        fallback_speed (int): Default speed in km/h.
    
    Returns:
        nx.MultiDiGraph: Graph with speed attributes added.
    """

    return _add_custom_speed_to_graph(G, fallback_speed)

class TransportModel(object):
    """
    Transport model component for the MAAT environment.
    
    Attributes:
        world (world): The world object containing the environment.
        transport_network (dict): Dictionary containing transport networks for each mode. Each key is a transport mode and the value is a igraph graph.
        effective_water_depth (dict): Dictionary containing effective water depth for each transport mode. Each key is a transport mode and the value is a numpy array where each position correspond to a network edges' effective water depth.
        stl_directory (str): Directory used to save and load STL graph and index files.
        od_matrix (dict): Dictionary containing origin-destination matrices for each mode. Each key is a transport mode and the value is a dictionary with keys "all", "home", "work", and "other" and values are pandas DataFrames where rows and columns map to available transport zones.
        trip_distribution (dict): Dictionary containing trip distribution metrics. Each key is a transport mode and the value is a dictionary with keys "original" and "impacted" and values are pandas DataFrames where rows and columns map to available transport zones.
        network_volume (dict): Dictionary containing network volume metrics. Each key is a transport mode and the value is a dictionary with keys "original" and "impacted" and values are pandas DataFrames where rows and columns map to available transport zones.
        trip_length (dict): Dictionary containing trip length metrics. Each key is a transport mode and the value is a dictionary with keys "original" and "impacted" and values are pandas DataFrames where rows and columns map to available transport zones.
        g_node_origins (dict): Dictionary containing node origins for each transport mode. Each key is a transport mode and the value is a list of node IDs where trips are originated from.
        g_node_destinations (dict): Dictionary containing node destinations for each transport mode. Each key is a transport mode and the value is a list of node IDs where trips are destined to.
        trips (pd.DataFrame): DataFrame containing trips from TU selected to base the simulation on.
        accessibility_zones (gpd.GeoDataFrame): DataFrame containing accessibility zones.
        accessibility_pois (dict): Dictionary containing transport points of interest to be used for computing accessibility. Keys correspond to POI categories in :attr:`maat.world.BasicEnvironment.transport_pois_in_accessibility` and values are *gpd.GeoDataFrame* of POIs in each category.
        accessibility_zones_and_pois (dict): Dictionary containing the closest 5 points of interest to each accessibility zone for each POI category as defined in :attr:`maat.world.BasicEnvironment.transport_pois_in_accessibility`. For each key (POI category), the value is a *gpd.GeoDataFrame* of accessibility zones and their closest POIs in that category. 
            For example, columns *ON_FOOT_0_poi_dfidx* corresponds to the POI's index in :attr:`accessibility_pois`, *ON_FOOT_0_poi_stlidx* corresponds to the POI's index in STL, *ON_FOOT_0_poi_nodename* corresponds to the POI's nodename in OSM, and *ON_FOOT_0_distance_meters* corresponds to the distance in meters from the accessibility zone's center to the POI. 
        od_pairs (dict): Dictionary containing origin-destination pairs for each transport mode. Each key is a transport mode and the value is a list of tuples where each tuple contains the origin and destination zone IDs. See :meth:`generate_ods` for more details.
        travel_time (dict): Dictionary containing travel time for each transport mode between different ODs. See :meth:`step`, :meth:`compute_accessibility_gravity` and :meth:`compute_accessibility_cumulative` for more details.
        accessibility (dict): Dictionary containing accessibility metrics for each transport mode between different ODs. See :meth:`step`, :meth:`compute_accessibility_gravity` and :meth:`compute_accessibility_cumulative` for more details.
    """

    def __init__(self, 
                 world: object):
        """
        Initialize the transport model. It initializes the transport networks for each transport mode, sets up the STL directory, 
        and initializes metrics, placeholders, and origin-destination parameters for routing and accessibility computations.
        
        Args:
            world (object): The world object containing the environment.
        """
        
        # Assert if the required variables exist in our world (environment)
        required_attributes = ['taz_zones_ids', 'taz', 'exposures', 
                               'transport_modes', 'transport_network_type', "case_study_area",
                               "transport_pois_in_accessibility", "transport_include_routing"]
        for attr in required_attributes:
            if not hasattr(world, attr):
                raise AttributeError(f"World object is missing required attributes to build the transport module: {attr}")

        # Keep the world object
        self.world = world
        assert self.world.transport_include_routing or self.world.transport_include_cumulative_accessibility or self.world.transport_include_gravity_accessibility, "Impacts do not require transport model components. Please add the relevant components."

        # Create the transport network
        self.transport_network = {}
        self.effective_water_depth = {}

        # For each transport mode, create its own transport network
        for transport_mode in self.world.transport_modes:
            self.transport_network[str(transport_mode)] = self.initialize_transport_network(transport_mode)
        
        # Create STL (Stable Tree Labelling) directory and create directory if it does not exist
        self.stl_directory = os.path.join("data", "graph_tn")
        Path(self.stl_directory).mkdir(parents=True, exist_ok=True)

        # We need to include routing computations
        if self.world.transport_include_routing:
            # Define demand and supply and save on a dict of OD matrices depending on trip purpose
            self.od_matrix = self.define_demand_supply()
            # Initialize overal metrics and placeholders
            self.initialize_routing_metrics()
        
        # We need to include accessibility computations. I'm going to be saving some of these subdivisions as respective flattened lists
        # so that we can use them elsewhere.
        self.pois_to_include = []
        if self.world.transport_include_cumulative_accessibility or self.world.transport_include_gravity_accessibility:
            self.initialize_accessibility_metrics()

            # This is only supposed to fire if we use accessibility.
            self.define_accessibility_demand(pois_to_include=self.pois_to_include)

        # Generate intial set of Origin-Destination pairs
        self.generate_ods(
            self.world.transport_include_routing,
            self.world.transport_include_cumulative_accessibility or self.world.transport_include_gravity_accessibility) 
    
    def initialize_accessibility_metrics(
            self: object):
        """
        Initializes metrics and placeholders for the transport model for the accessibility component.
        """
        # Setup placeholders for the transport model metrics
        self.pois_to_include = []
        
        # Setup cumulative accessibility POIs
        if self.world.transport_include_cumulative_accessibility:
            self.cumulative_pois = []
            for key in ['QOL', 'FGT_cumulative']:
                if key in self.world.transport_pois_in_accessibility:
                    self.pois_to_include.extend(self.world.transport_pois_in_accessibility[key])
                    self.cumulative_pois.extend(self.world.transport_pois_in_accessibility[key])

        # Setup gravity accessibility POIs
        if self.world.transport_include_gravity_accessibility:
            self.gravity_pois = []
            if 'FGT_gravity' in self.world.transport_pois_in_accessibility:
                self.pois_to_include.extend(self.world.transport_pois_in_accessibility["FGT_gravity"])
                self.gravity_pois.extend(self.world.transport_pois_in_accessibility["FGT_gravity"])
        
        # Remove duplicates
        self.pois_to_include = list(set(self.pois_to_include))

        for transport_mode in self.world.transport_modes:
            # Setup STL resources (graph and index)
            self.stl_create_network(transport_mode, weight="travel_time_baseline")

    def initialize_routing_metrics(
            self: object):
        """
        Initializes metrics and placeholders for the transport model for the routing component.
        This includes trip distribution, network volume, and trip length for each transport mode for the baseline (no flooding) scenario.
        It also sets up the STL resources (graph and index) for each transport mode for the baseline (no flooding) scenario.
        """

        # Setup placeholders for the transport model metrics
        self.trip_distribution = {}
        self.network_volume = {}
        self.trip_length = {}
        for transport_mode in self.world.transport_modes:
            self.trip_distribution[str(transport_mode)] = {"original": None, "impacted": None}
            self.network_volume[str(transport_mode)] =  {"original": None, "impacted": None}
            self.trip_length[str(transport_mode)] =  {"original": None, "impacted": None}

            # Setup STL resources (graph and index)
            self.stl_create_network(transport_mode, weight="travel_time_baseline")
            
            # Compute non-affected trip distribution and routing
            self.trip_distribution[str(transport_mode)]["original"] = self.od_matrix[str(transport_mode)]["all"].copy()
            self.network_volume[str(transport_mode)]["original"], self.trip_length[str(transport_mode)]["original"] = self.stl_route_trips(
                self.trip_distribution[str(transport_mode)]["original"], 
                transport_mode=transport_mode,
                weight="travel_time_baseline")
        
    def create_tn_full(
            self: object,
            transport_mode: TransportMode):
        """
        Creates a full transport network graph using the loaded transport infrastructure from the exposure objects.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the network for.

        Returns:
            ig.Graph: Transport network graph.
        """

        if self.world.exposures is None or not isinstance(self.world.exposures[str(transport_mode) + "_network_nodes"], gpd.GeoDataFrame) or not isinstance(self.world.exposures[str(transport_mode) + "_network_edges"], gpd.GeoDataFrame):
            raise ValueError("Exposures not defined or incorrectly defined. It is needed to create the full transport network.")

        G_nodes = self.world.exposures[str(transport_mode) + "_network_nodes"]
        G_edges = self.world.exposures[str(transport_mode) + "_network_edges"]

        # Extract node information
        node_ids = G_nodes.index.tolist()
        node_attrs = G_nodes.to_dict(orient='list')

        # Extract edge information
        edge_list = [(str(u), str(v)) for u, v in zip(G_edges["u"], G_edges["v"])]
        edge_attrs = G_edges.to_dict(orient='list')

        # Create an igraph graph
        G_ig = ig.Graph()

        # Add nodes
        G_ig.add_vertices(len(node_ids))
        G_ig.vs['name'] = [str(node_id) for node_id in node_ids]

        # Add node attributes
        for attr, values in node_attrs.items():
            G_ig.vs[attr] = values

        # Add edges
        G_ig.add_edges(edge_list)

        # Add edge attributes
        for attr, values in edge_attrs.items():
            G_ig.es[attr] = values

        return G_ig

    def create_tn_simplified(
            self: object,
            transport_mode: TransportMode,
            speed_car: float=50,
            speed_bicycle: float=16.2,
            speed_foot: float=5.65):
        """
        Creates a simplified transport network graph using igraph.

        .. note::

            This function was used in a previous version of the code to create a simplified transport network based on TAZ centroids and edges connecting them.
            It is not used in the current version of the code, but it is kept for reference and potential future use.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the network for.
            speed_car (float): Speed for car transport mode in km/h. Default is 50.
            speed_bicycle (float): Speed for bicycle transport mode in km/h. Default is 16.2.
            speed_foot (float): Speed for foot transport mode in km/h. Default is 5.65.

        Returns:
            ig.Graph: Simplified transport network graph.
        """

        if self.world.taz is None or not isinstance(self.world.taz, gpd.GeoDataFrame):
            raise ValueError("TAZ not defined or incorrectly defined. It is needed to create the simplified transport network.")

        def _get_ratio_edge_in_polygons(
                G: ig.Graph,
                zone1: int, 
                zone2: int):
            """
            Get the ratio of the edge in the polygons.
            
            Args:
                G (ig.Graph): Graph object.
                zone1 (int): Zone 1 ID.
                zone2 (int): Zone 2 ID.

            Returns:
                tuple: Ratio of the edge in each polygon.
            """

            # Get the position of nodes
            pos_u = G.vs.find(str(zone1))["centroid"]
            pos_v = G.vs.find(str(zone2))["centroid"]

            # Create a LineString from these positions
            line = LineString([pos_u, pos_v])

            # Get the two polygons
            polygon1 = self.world.taz[self.world.taz["zoneid"].isin([zone1])].iloc[0].geometry
            polygon2 = self.world.taz[self.world.taz["zoneid"].isin([zone2])].iloc[0].geometry

            # Determine the intersection of the edge with each polygon
            intersection1 = line.intersection(polygon1)
            intersection2 = line.intersection(polygon2)

            # Total length of the edge
            total_length = line.length

            # Calculate lengths of the intersections
            ratio1 = intersection1.length / total_length if not intersection1.is_empty else 0
            ratio2 = intersection2.length / total_length if not intersection2.is_empty else 0

            if ratio1 == 0 and ratio2 == 0:
                # no intersection, assume 50% of the edge is in each polygon    
                ratio1, ratio2 = .5, .5

            elif ratio1 == 0:
                ratio1, ratio2 = 1-ratio2, ratio2

            elif ratio2 == 0:
                ratio1, ratio2 = ratio1, 1-ratio1

            else:
                ratio1, ratio2 = ratio1, ratio2

            # Output the ratios
            return ratio1, ratio2   

        # Initialize an igraph graph
        G_ig = ig.Graph()

        # Add nodes
        G_ig.add_vertices(len(self.world.taz))
        G_ig.vs['name'] = self.world.taz['zoneid'].astype(str).tolist()
        G_ig.vs['zoneid'] = self.world.taz['zoneid'].tolist()
        G_ig.vs['centroid'] = self.world.taz['centroid'].tolist()
        G_ig.vs['centroid_4326'] = self.world.taz['centroid_4326'].tolist()
        G_ig.vs['zonenavn'] = self.world.taz['zonenavn'].tolist()
        G_ig.vs['water_depth_modifier'] = [0.0] * len(self.world.taz)

        # Add edges
        edges = []
        names = []
        distances = []
        travel_time = []
        mdr = []
        water_depth = []
        capacity = []
        volume = []
        ratios_1 = []
        ratios_2 = []

        for i in range(self.world.taz.shape[0]):
            for j in range(i + 1, self.world.taz.shape[0]):
                zone1 = self.world.taz.iloc[i]
                zone2 = self.world.taz.iloc[j]

                if zone1['geometry'].touches(zone2['geometry']):
                    distance = haversine(zone1['centroid_4326'], zone2['centroid_4326'], unit='km')
                    
                    # Get the ratio of the edge in each of the TAZ polygons
                    ratio1, ratio2 = _get_ratio_edge_in_polygons(G_ig, zone1["zoneid"], zone2["zoneid"])

                    # calculate edge travel time in seconds 
                    speed = speed_car if transport_mode is TransportMode.CAR else speed_bicycle if transport_mode is TransportMode.BICYCLE else speed_foot
                    speed_km_sec = speed / (60 * 60)

                    # travel time in zone 1
                    distance_km_1 = distance * ratio1
                    travel_time_1 = distance_km_1 / speed_km_sec

                    # travel time in zone 2
                    distance_km_2 = distance * ratio2
                    travel_time_2 = distance_km_2 / speed_km_sec

                    # Add edge to graph
                    edges.append((i, j))
                    names.append(str(zone1["zoneid"]) + "_" + str(zone2["zoneid"]))

                    # Add edge attributes
                    distances.append(distance)
                    travel_time.append(travel_time_1 + travel_time_2)
                    mdr.append(0.)
                    water_depth.append(0.)
                    capacity.append(0.)
                    volume.append(0.)
                    ratios_1.append(ratio1)
                    ratios_2.append(ratio2)

        # Add non touching zones manually
        a = [102111, 102111,102111,102111,102111,102111,103143, 103143,103131,103132,103144, 102331, 102171, 102871, 103121]
        b = [103144, 102224,102121,102122,102131,102171,103131,103144,103132,103133, 103142, 102337, 103192, 103272, 103152]
        for i, j in zip(a, b):
            try:
                zone1, zone2 = self.world.taz[self.world.taz['zoneid'] == i].iloc[0], self.world.taz[self.world.taz['zoneid'] == j].iloc[0]

                # Get the distance between two zones
                distance = haversine(zone1['centroid_4326'], zone2['centroid_4326'], unit='km')

                # Get index of the nodes
                i, j = G_ig.vs.find(str(i)).index, G_ig.vs.find(str(j)).index

                # Get the ratio of the edge in each of the TAZ polygons
                ratio1, ratio2 = _get_ratio_edge_in_polygons(G_ig, zone1["zoneid"], zone2["zoneid"])
                
                # calculate edge travel time in seconds 
                speed = speed_car if transport_mode is TransportMode.CAR else speed_bicycle if transport_mode is TransportMode.BICYCLE else speed_foot
                speed_km_sec = speed / (60 * 60)

                # travel time in zone 1
                distance_km_1 = distance * ratio1
                travel_time_1 = distance_km_1 / speed_km_sec

                # travel time in zone 2
                distance_km_2 = distance * ratio2
                travel_time_2 = distance_km_2 / speed_km_sec

                # Add edge to graph
                edges.append((i, j))
                names.append(str(zone1["zoneid"]) + "_" + str(zone2["zoneid"]))

                # Add edge attributes
                distances.append(distance)
                travel_time.append(travel_time_1 + travel_time_2)
                mdr.append(0.)
                water_depth.append(0.)
                capacity.append(0.)
                volume.append(0.)
                ratios_1.append(ratio1)
                ratios_2.append(ratio2)

            except IndexError:
                pass
            
        # Add edges to the igraph graph
        G_ig.add_edges(edges)
        G_ig.es['name'] = names
        G_ig.es['distance'] = distances
        G_ig.es['travel_time_baseline'] = travel_time
        G_ig.es['travel_time'] = travel_time
        G_ig.es['mdr'] = mdr
        G_ig.es['water_depth'] = water_depth
        G_ig.es['capacity'] = capacity
        G_ig.es['volume'] = volume
        G_ig.es['ratio1'] = ratios_1
        G_ig.es['ratio2'] = ratios_2

        # Remove edges manually
        a = [102121, 102142, 102152, 102171, 102131, 102231, 102151, 102444, 102443, 102431, 
            102433, 102432, 102443, 102441, 102351, 102421, 102343, 102344, 102414, 102411, 
            102324, 102231, 102213, 102445, 103243, 103251, 103142, 103112, 103133, 103141, 
            102454, 147161, 102455, 147233, 147162, 147234, 147252, 147251, 147241, 102732, 
            102724, 147241, 147232, 102723, 102721, 102831, 102821, 147132, 147131, 102721, 
            147114, 147114, 147112, 102731, 102821, 147141, 102722, 102732, 103131, 103152,
            103174, 103191, 103262, 103261, 103272, 103232, 103231, 103214, 103223, 103172,
            103244, 103174, 103162, ]
        b = [102231, 102122, 102161, 102182, 102161, 102445, 102442, 102451, 102453, 102433, 
            102414, 102413, 102432, 102423, 102421, 102342, 102411, 102414, 102412, 102324, 
            102322, 102442, 102441, 102443, 103252, 103233, 103191, 103133, 103152, 103162, 
            147212, 102444, 147121, 147162, 147122, 147251, 147232, 147241, 102732, 102723, 
            102722, 147231, 147142, 102741, 102723, 102183, 147133, 147114, 147122, 102725, 
            147121, 147112, 102152, 147142, 102184, 102725, 102841, 102724, 103152, 103141, 
            103162, 103193, 103244, 103243, 103282, 103241, 103222, 103223, 103222, 103242, 
            103191, 103142, 103172, ]

        for i, j in zip(a, b):
            try:
                G_ig.delete_edges(G_ig.es.find(name="{}_{}".format(i, j)))
            except ValueError:
                pass

        return G_ig

    def initialize_transport_network(
            self: object,
            transport_mode: TransportMode):
        """
        Initialize the transport network (graph). Depending on the transport network type setup in :attr:`maat.world.BasicEnvironment.transport_network_type`, 
        it creates either a simplified or full transport network.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the network for.
            
        Returns:
            ig.Graph: Transport network graph.
        """

        # Create transport network graph simplified where nodes correspond to TAZ centroids and edges connect adjacent TAZs
        if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
            return self.create_tn_simplified(transport_mode)

        # Create transport network graph using real roads
        elif self.world.transport_network_type == TransportNetworkType.FULL:
            return self.create_tn_full(transport_mode)
        
        else:
            raise ValueError(f"Transport network type {self.world.transport_network_type} is not supported. Supported types are: {TransportNetworkType.SIMPLIFIED}, {TransportNetworkType.FULL}.")

    def define_demand_supply(
            self: object):
        """
        Define demand and supply for the transport model by creating an origin-destination (OD) matrix for each transport mode and trip purpose.
        It takes data from the TU data and filters it based on the TAZs defined in the world object.
        Data is selected for the year >=2023 and the trips are filtered by the primary mode used (walking, cycling, or passenger car).
 
        Returns:
            dict: Dictionary containing OD matrices for each transport mode and trip purpose.
        """

        # Read data (TU data)
        sessions = pickle.load(open(os.path.join(DATA_LOCATION_LOCAL, "01.TU", "processed", "sessions.pkl"), 'rb'))
        trips    = pickle.load(open(os.path.join(DATA_LOCATION_LOCAL, "01.TU", "processed", "trips.pkl"), 'rb'))

        # Filter trips by TAZ
        trips = trips[trips["OrigGMMzone"].isin(self.world.taz.zoneid) & trips["DestGMMzone"].isin(self.world.taz.zoneid)]

        # Simplify HomeParkPoss
        sessions["HomeParkPoss_simplified"] = sessions["HomeParkPoss"].replace({111: 6, 112: 6, 113: 6, 122: 6, 123: 6, 131: 6, 132: 6, 133: 6, 212: 211, 213: 211, 222: 211, 223: 211, 231: 211, 232: 211, 233: 211})

        # Filter variables from respondents
        sessions = sessions[[
            "SessionId", 
            "DiaryYear", 
            "DiaryDaytype", # Day type for the trip diary, 11=Mon-Thur, 12=Friday and weekday before public holiday, 13=Special weekdays, 23=Saturday, 32=Sunday and last public holiday, 33=Public holiday
            "SessionWeight",
            "HomeAdrGMMzone", # Home address GMM zone
            "PrimOccGMMzone", # Primary occupation GMM zone
            "GISdistHW", # Distance from home to work as the crow flies
            "HomeParkPoss_simplified", # Home parking possibilities, 4=Carport/garage, 5=Front driveway, 6=Parking space on/next to the property, 211=Only on street/road
            "RespSex", # Gender, 1=Male, 2=Female
            "RespAgeSimple", # Age
            "RespPrimOcc", # Occupation
            "RespEdulevel", # Education level
            "RespHasBicycle", # Has bicycle, 1=Yes, 2=No
            "RespHasSeasonticket", # Has season ticket, 1=Yes, 2=No
            "RespHasRejsekort", # Has public transit card
            "ResphasDrivlic", # Has driving license, 1=Yes, 2=No, never had, 3=No, has had, -18=Under 18 years
            "RespIsmemCarshare", # Is member of car sharing, 1=Yes, 2=No
            "HousehNumcars", # Number of cars in the household
            "HousehCarOwnership", # Number of car ownership
            "Handicap", # Handicap, 1=Yes, 2=No
            "HousehAccomodation", # Accommodation, 1=Detached House, 2=Terraced house, linked house, 3=Block of flats, 4=Farm, 5=Student residence, 6=Other
            "HousehAccOwnorRent", # Accommodation ownership, 1=Own, 2=Rent, 3=Cooperative
            "IncRespondent", # Income of the respondent
            "IncHouseh", # Income of the household
            "NuclFamNumPers", # Number of persons in the nuclear family
            "FamNumPers", # Number of persons in the family
            ]]

        # Add variables to trips
        cph_trips = trips.merge(sessions, on='SessionId', how='left')

        # Filter trips by year
        cph_trips = cph_trips[cph_trips.DiaryYear >= 2023]

        # Add origin and destination zones
        cph_trips = cph_trips.merge(self.world.taz[["zoneid", "zonenavn", "zonedescrip", "geometry"]].add_suffix("_orig"), left_on='OrigGMMzone', right_on="zoneid_orig", how='left')
        cph_trips = cph_trips.merge(self.world.taz[["zoneid", "zonenavn", "zonedescrip", "geometry"]].add_suffix("_dest"), left_on='DestGMMzone', right_on="zoneid_dest", how='left')

        # Filter trips by the primary mode used
        # 1.  walk
        # 2.  bicycle
        # 11. passenger car
        cph_trips = cph_trips[cph_trips["PrimMode"].isin([1, 2, 11])]

        # Save trips
        self.trips = cph_trips

        # Create a templade for a OD matrix given our TAZ
        od_matrix_template = pd.DataFrame(np.zeros((len(self.world.taz_zones_ids), 
                                                    len(self.world.taz_zones_ids))), 
                                          index=self.world.taz_zones_ids, 
                                          columns=self.world.taz_zones_ids)

        # Create OD matrices for each transport mode and trip purpose
        od_matrix = {}
        for mode in self.world.transport_modes:
            od_matrix[str(mode)] = {}

            for i in ["workplace", "educational", "errand", "leisure", "business", "all"]:
                od_matrix[str(mode)][i] = copy.deepcopy(od_matrix_template)

        for mode in self.world.transport_modes:
            mode_trips = cph_trips
            if mode == TransportMode.CAR:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([11, 12, 13, 14, 25])] # Car, Van, Lorry, Motorcycle, Taxi
            elif mode == TransportMode.BICYCLE:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([2])]
            elif mode == TransportMode.ON_FOOT:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([1])]
            elif mode == TransportMode.BUS_FOOT:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([31])]
            elif mode == TransportMode.METRO_FOOT:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([34, 37])] # Metro and Light rail
            elif mode == TransportMode.TRAIN_FOOT:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([32, 33])] # Train and S-train
            elif mode == TransportMode.ALL_TRANSIT_FOOT:
                mode_trips = cph_trips[cph_trips["PrimMode"].isin([31, 34, 37, 32, 33])] # All transit modes
            else:
                raise ValueError("Unknown transport mode.")

            # Assign trips to OD matrices
            for _, trip in mode_trips.iterrows():
                # Define Origin-Destination matrix based on trip purpose
                if trip["TripPurpGroup"] == 11:
                    od_matrix[str(mode)]["workplace"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]
                elif trip["TripPurpGroup"] == 12:
                    od_matrix[str(mode)]["educational"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]
                elif trip["TripPurpGroup"] == 30:
                    od_matrix[str(mode)]["errand"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]
                elif trip["TripPurpGroup"] == 40:
                    od_matrix[str(mode)]["leisure"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]
                elif trip["TripPurpGroup"] == 50:
                    od_matrix[str(mode)]["business"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]
                else:
                    raise ValueError("Unknown trip purpose in TU data.")

                od_matrix[str(mode)]["all"].loc[trip["zoneid_orig"], trip["zoneid_dest"]] += trip["SessionWeight"]

        # Fill NaN values with 0 and round trips to integers
        for mode in self.world.transport_modes:
            for i in ["workplace", "educational", "errand", "leisure", "business", "all"]:
                od_matrix[str(mode)][i] = od_matrix[str(mode)][i].fillna(0).astype(int)

        # Generate the OD nodes according to the ODs per TAZ
        self.g_node_origins = {}
        self.g_node_targets = {}
        for transport_mode in self.world.transport_modes:
            csr = csr_matrix(od_matrix[str(transport_mode)]["all"].to_numpy())
            nonzero_idx = np.array(csr.nonzero())
            origins, targets = od_matrix[str(transport_mode)]["all"].index.to_numpy()[nonzero_idx[0, :]], od_matrix[str(transport_mode)]["all"].index.to_numpy()[nonzero_idx[1, :]]

            self.g_node_origins[str(transport_mode)] = [random.choice(self.transport_network[str(transport_mode)].vs.select(region_id=i).indices) for i in origins]
            self.g_node_targets[str(transport_mode)] = [random.choice(self.transport_network[str(transport_mode)].vs.select(region_id=i).indices) for i in targets]

        return od_matrix
 
    def define_accessibility_demand(
            self: object,
            pois_to_include: list=[],
            zones_zoom_level: int=10,
            load_from_pickle_zones: bool=True):
        """
        Define the accessibility demand (i.e., Points of Interest and zones for accessibility computations).
        For this, it first creates the :attr:`travel_time` and :attr:`accessibility` dictionaries, then it creates the accessibility zones inside the TAZs (hexagons) and saves these in :attr:`accessibility_zones`. 
        Afterwards it loads the POIs given by :attr:`pois_to_include`.
        Finally, it precomputes the closest POIs to each accessibility zone and saves these in :attr:`accessibility_zones_and_pois`.
        
        Args:
            pois_to_include (list): List of Points of Interest to include in the accessibility demand.
            zones_zoom_level (int): Zoom level for the accessibility zones (hexagons). Default is 10.
            load_from_pickle_zones (bool): Whether to load the accessibility zones from a pickle file. Default is True.
        """
        # Initialize travel_time and accessibility as empty dicts
        self.travel_time = {}
        self.accessibility = {}

        # Flag that load_from_pickle_zones is False
        if not load_from_pickle_zones:
            logger.warning(
                "Generating zones from scratch, which will take longer. Set load_from_pickle_zones to False inside define_accessibility_demand() if this is not intentional."
            )

        def fill_hexagons(
                geom_geojson, 
                res: int=10):
            """Fills a geometry given in geojson format with H3 hexagons at specified
            resolution."""
            return list(h3.geo_to_cells(geom_geojson, res))
        
        def create_accessibility_zones(
                zones_zoom_level: int=10):
            """Create accessibility zones inside the TAZs."""

            # Transfom TAZ from multipolygons to polygons
            taz_in_polygons = self.world.taz.explode(index_parts=False).reset_index(drop=True)
            
            # Get its geometry in geojson (needed for H3)
            taz_in_polygons["geom_swap_geojson"] = (taz_in_polygons.to_crs(CRS_4326).geometry.apply(lambda x: x.__geo_interface__))
            
            # Get set of unique hex ids
            taz_in_polygons["hex_fill_initial"] = taz_in_polygons["geom_swap_geojson"].apply(
                lambda x: fill_hexagons(geom_geojson=x, 
                                             res=zones_zoom_level))
            unique_hexagons = list(set([hex for sublist in taz_in_polygons["hex_fill_initial"] for hex in sublist]))

            # Make dataframe with hexagons
            df_fill = pd.DataFrame({"hex_id": unique_hexagons})
            df_fill['geometry'] = df_fill.hex_id.apply(
                lambda x: shape(h3.cells_to_geo([x], tight = False)))
            
            # Transform to GeoDataFrame
            accessibility_zones = gpd.GeoDataFrame(df_fill, geometry = 'geometry')
            accessibility_zones.crs = CRS_4326
            accessibility_zones["id"] = accessibility_zones.index

            # Filter for those hexes within our TAZs
            taz_union = shp.ops.unary_union(self.world.taz.to_crs(CRS_4326).geometry)
            accessibility_zones = accessibility_zones[accessibility_zones.geometry.within(taz_union)]

            # Compute centroids of each zone
            accessibility_zones["centroid"] = accessibility_zones.to_crs(CRS_25832).centroid.to_crs(CRS_4326)
            accessibility_zones["centroid_25832"] = accessibility_zones.to_crs(CRS_25832).centroid

            # Assign each hex to a taz
            # Ensure the geometries are in the same CRS
            accessibility_zones = accessibility_zones.to_crs(self.world.taz.crs)

            # Set a default taz as None
            accessibility_zones["taz_zoneid"] = None

            # Iterate through each zone in taz
            for row_i, hex_i in accessibility_zones.iterrows():
                for zoneid, zone_geometry in zip(self.world.taz['zoneid'], self.world.taz['geometry']):
                    # Check if the zone geometry intersects with the accessibility zone
                    if hex_i['geometry'].intersects(zone_geometry):
                        # Assign the zoneid to the new column
                        accessibility_zones.at[row_i, 'taz_zoneid'] = zoneid

            # Assign crs back to EPSG:4326
            accessibility_zones = accessibility_zones.to_crs(CRS_4326)

            # Save the accessibility zones as a module property
            return accessibility_zones

        def link_locations_with_transport_networks(
                gdf: gpd.GeoDataFrame):
            """Link the accessibility zones with the transport network."""

            for transport_mode in self.world.transport_modes:
                # Create a KDTree for fast spatial search
                x = self.transport_network[str(transport_mode)].vs["x"]
                y = self.transport_network[str(transport_mode)].vs["y"]
                tree = KDTree(np.array([x, y]).T)
                
                # Extract centroids from accessibility_zones
                if "hex_id" in gdf.columns: # gdf is accessibility zones
                    locations = np.array(list(gdf['centroid'].apply(lambda point: (point.x, point.y))))
                else: # gdf is accessibility POIs
                    locations = np.array(list(gdf.to_crs(CRS_4326)['geometry'].apply(lambda point: (point.x, point.y))))

                # Query the tree to find the index of the closest point in coords for each centroid
                distances, indices = tree.query(locations)

                gdf[f"{transport_mode}_stlidx"] = np.add(indices, 1)
                gdf[f"{transport_mode}_nodename"] = [self.transport_network[str(transport_mode)].vs["name"][i] for i in indices]
        
            return gdf

        def link_zones_with_pois(
                zones_data: gpd.GeoDataFrame,
                poi_data: gpd.GeoDataFrame,
                max_items: int=5,
                n_cpus: int=12):
            """Link the accessibility zones with the closest n POIs."""

            gdf = zones_data.copy()

            for transport_mode in self.world.transport_modes:
                # Create a KDTree for fast spatial search from the POIs
                tree = KDTree(np.array(list(poi_data.to_crs(CRS_25832)["geometry"].apply(lambda point: (point.x, point.y)))))

                # Extract centroids from accessibility_zones
                locations = np.array(list(zones_data['centroid_25832'].apply(lambda point: (point.x, point.y))))
                
                # Query the tree to find the index of the closest point in coords for each centroid
                distances, indices = tree.query(locations, k=max_items, workers=n_cpus)

                for item_i in range(max_items):
                    # Add poi index
                    gdf[f"{transport_mode}_{item_i}_poi_dfidx"] = indices[:, item_i]

                    stlidx, nodename, distance = [], [], []
                    for i, indice in enumerate(indices[:, item_i]):
                        if indice >= len(poi_data):
                            stlidx.append(np.nan)
                            nodename.append(np.nan)
                            distance.append(np.nan)
                        else:
                            stlidx.append(poi_data.iloc[indice][f"{transport_mode}_stlidx"])
                            nodename.append(poi_data.iloc[indice][f"{transport_mode}_nodename"])
                            distance.append(distances[i, item_i])

                    # Add poi corresponding node in stl index
                    gdf[f"{transport_mode}_{item_i}_poi_stlidx"] = stlidx
                    # # Add poi node name in transport network
                    gdf[f"{transport_mode}_{item_i}_poi_nodename"] = nodename
                    # # Add straight line distance in meters to poi
                    gdf[f"{transport_mode}_{item_i}_distance_meters"] = distance
        
            return gdf

        def clean_pois(
                poi_category,
                radius=20):
            # TODO: Want to change pathing for where POI data is downloaded from and where they are saved.
            # Probably want this to be automatic based on the 'experiment name' (corresponding to the directory)
            # where POI data are saved. But then need to have a place where this can be specified for the 
            # env init - because right now this is only used when conducting RL experiments based on .yaml
            # config files without a clear equivalent in CLI implementations (like I do in qol_test.ipynb)
            # I think what we want to do is for the code that calls this function to be brought into the function.
            # The input then is a directory (in this case it'd be the experiment name), and then this function
            # iterates through the various POI files in the directory and cleans them, and then returns a
            # clean poi pickle file in a subdirectory.
            """Clean previously downloaded POIs data and filter for elements inside our area of interest."""
            # Filter for elements inside our area of interest
            area_of_interest = self.world.taz.buffer(50).to_crs(CRS_4326).unary_union
            poi_category = poi_category[poi_category.apply(lambda row: Polygon(area_of_interest).contains(Point(row['lon'], row['lat'])), axis=1)]
            if poi_category.empty:
                raise ValueError(f"No POIs found within the area of interest for chosen POI category.")
            # Create a GeoDataFrame from the sports DataFrame
            poi_category_gdf = gpd.GeoDataFrame(poi_category, geometry=gpd.points_from_xy(poi_category.lon, poi_category.lat), crs=CRS_4326).to_crs(CRS_25832)

            # Buffer the points by a given radius meters
            poi_category_gdf['buffer'] = poi_category_gdf.geometry.buffer(radius)

            # Perform a unary union to merge overlapping buffers
            merged_buffers = shp.ops.unary_union(poi_category_gdf['buffer'])
            # Create a new GeoDataFrame to store the filtered points
            filtered_poi_category_gdf = gpd.GeoDataFrame(columns=poi_category_gdf.columns)
            # Check if merged_buffers is a MultiPolygon or a single Polygon
            if isinstance(merged_buffers, Polygon):
                merged_buffers = [merged_buffers]
            elif isinstance(merged_buffers, MultiPolygon):
                merged_buffers = list(merged_buffers.geoms)

            # Iterate through the merged buffers and keep only the first point within each buffer
            for buffer in merged_buffers:
                points_within_buffer = poi_category_gdf[poi_category_gdf['buffer'].apply(lambda x: x.intersects(buffer))]
                filtered_poi_category_gdf = pd.concat([filtered_poi_category_gdf, points_within_buffer.iloc[[0]]])

            # Drop the buffer column
            filtered_poi_category_gdf = filtered_poi_category_gdf.drop(columns=['buffer'])

            return filtered_poi_category_gdf

        assert len(pois_to_include) > 0, "At least one POI category must be provided to define accessibility demand."

        accessibility_zones_file = os.path.join(DATA_LOCATION_LOCAL, "08.accessibility", self.world.case_study_area, f"zones_{self.world.case_study}.pkl")
        preprocessed_pois_file = os.path.join(DATA_LOCATION_LOCAL, "07.osm_pois", self.world.case_study_area, f"pois_clean_{self.world.case_study}.pkl")
        preprocessed_zones_pois_file = os.path.join(DATA_LOCATION_LOCAL, "08.accessibility", self.world.case_study_area, f"zones_pois_{self.world.case_study}.pkl")

        # Define accessibility zones
        # =======================================================
        # if we want to load the accessibility zones from file
        if load_from_pickle_zones and os.path.exists(accessibility_zones_file):
            # Load the accessibility zones
            self.accessibility_zones = pickle.load(open(accessibility_zones_file, 'rb'))
        
        # if we want to create the accessibility zones
        else:
            # Create the accessibility zones
            self.accessibility_zones = create_accessibility_zones(zones_zoom_level)
            
            # Link the accessibility zones with the transport networks
            self.accessibility_zones = link_locations_with_transport_networks(self.accessibility_zones)
            
            # Save the accessibility zones to file
            pickle.dump(self.accessibility_zones, open(accessibility_zones_file, 'wb'))

        # Define POIs to compute accessibility to
        # =======================================================
        # if we want to load the preprocessed pois data from file   
        if load_from_pickle_zones and os.path.exists(preprocessed_pois_file):
            # Load the POIs
            self.accessibility_pois = pickle.load(open(preprocessed_pois_file, 'rb'))
        
        # if we want to create the pois data again
        else:
            self.accessibility_pois = {} # to hold pois data

            # iterate over the POIs to include
            for poi in pois_to_include:
                # Load the POI data
                poi_file = os.path.join(DATA_LOCATION_LOCAL, "07.osm_pois", self.world.case_study_area, "pickle", f"{poi}.pkl")
                assert os.path.exists(poi_file), f"POI file {poi_file} does not exist and was expected to be included in the accessibility analysis."
                
                # Read the individual POI file and clean it
                pois_raw = pd.read_pickle(poi_file)
                assert pois_raw.shape[0] > 0, f"POI file {poi_file} is empty and was expected to be included in the accessibility analysis."
                
                self.accessibility_pois[poi] = clean_pois(pois_raw, radius=50).to_crs(CRS_4326)
                
                # Link the POIs locations zones with the transport networks
                self.accessibility_pois[poi] = link_locations_with_transport_networks(self.accessibility_pois[poi])

            # Save the POIs to file
            pickle.dump(self.accessibility_pois, open(preprocessed_pois_file, 'wb'))

        # Precompute closest POIs to each accessibility zone
        # =======================================================
        # TODO this may not be needed. this link zones with the closest POI per straight line distance. We are more interested in closest POI per travel time
        # Nevertheless, keep for now...
        
        if load_from_pickle_zones and os.path.exists(preprocessed_zones_pois_file):
            # Load the POIs
            self.accessibility_zones_and_pois = pickle.load(open(preprocessed_zones_pois_file, 'rb'))
        
        # if we want to create the lin between zones and pois data again
        else:
            self.accessibility_zones_and_pois = {}
            
            for poi in pois_to_include:
                self.accessibility_zones_and_pois[poi] = link_zones_with_pois(self.accessibility_zones, self.accessibility_pois[poi])
                
            # Save to file
            pickle.dump(self.accessibility_zones_and_pois, open(preprocessed_zones_pois_file, 'wb'))

    def generate_ods(
            self: object,
            generate_for_routing: bool = False,
            generate_for_accessibility: bool = False
            ):
        """
        Generate Origin-Destination (OD) pairs for all transport modes for simulating trips at a later stage. It generates ODs for routing and accessibility computations.

        The ODs for accessibility are generated based on the accessibility zones and POIs defined in :attr:`accessibility_zones` and :attr:`accessibility_pois`.

        Results are stored in :attr:`od_pairs` as a dictionary with the following structure:
        
        .. code-block:: python

            {
                {transport_mode}: {
                    "routing": {},
                    "accessibility": {
                        "all": [],
                        {poi_name}: {
                            "origins_zones": [],
                            "destination_pois": [],
                            "n_estimates": 0
                        }
                    }
                },
            }
        
        where {transport_mode} is the transport mode (e.g., "CAR") and "routing" and "accessibility" are the types of ODs generated. 
        The "all" key contains all OD pairs to be computed, while each POI name (defined in :attr:`maat.world.BasicEnvironment.accessibility_pois`) contains the relevant origin zones and destination POIs. *n_estimates* is the number of estimates for each POI.
                    
        .. attention::
            
            The ODs for routing are not implemented yet and a different system for generating ODs is used. For this see :meth:`define_demand_supply`.

        Args:
            routing (bool): Whether to generate ODs for routing computation. Default is False.
            accessibility (bool): Whether to generate ODs for accessibility computation. Default is False.
        
        Raises:
            AssertionError: If neither routing nor accessibility is set to True.
        """

        assert generate_for_routing or generate_for_accessibility, "At least one of routing or accessibility must be set to True to generate ODs."

        def generate_ods_routing(
                transport_mode: TransportMode):
            """Generate the ODs for the routing computation."""
            
            # TODO: implement the routing ODs generation
            self.od_pairs[str(transport_mode)]["routing"] = {}
            pass

        def generate_ods_accessibility(
                transport_mode: TransportMode):
            """Generate the ODs for the accessibility computation."""

            # check if we have all the necessary inputs
            reserved_names = {"all", "all_reduced", "inverse_mapping"}

            # Check group keys
            for reserved in reserved_names:
                assert reserved not in self.world.transport_pois_in_accessibility, \
                    f"generate_ods: '{reserved}' is a reserved keyword and cannot be used as a POI group key."

            # Check POI names in all groups
            for group in self.world.transport_pois_in_accessibility.values():
                for poi_name in group:
                    assert poi_name not in reserved_names, \
                        f"generate_ods: '{poi_name}' is a reserved keyword and cannot be used as a POI name."
                    
            assert self.world.transport_pois_in_accessibility, "generate_ods: No POIs were defined for accessibility computation."
            assert self.world.transport_modes, "generate_ods: No transport modes were defined for accessibility computation."
            assert self.accessibility_zones is not None, "generate_ods: Accessibility zones are not defined."
            assert self.accessibility_pois is not None, "generate_ods: Accessibility POIs are not defined."
            assert self.accessibility_zones[f"{transport_mode}_stlidx"].notnull().all(), f"generate_ods: Accessibility zones are not linked with the transport network for mode {transport_mode}. This might mean that you should run define_accessibility_demand() again with load_from_pickle_zones = False."

            self.od_pairs[str(transport_mode)]["accessibility"] = {}

            # We will compute the accessibility  between each zone and each POI
            self.od_pairs[str(transport_mode)]["accessibility"]["all"] = []

            for accessibility_type in self.world.transport_pois_in_accessibility:
                for poi_name in self.world.transport_pois_in_accessibility[accessibility_type]:
                    # Get the relevant zones and POIs for the accessibility computation
                    origins_zones = self.accessibility_zones[f"{transport_mode}_stlidx"]
                    destination_pois = self.accessibility_pois[poi_name][f"{transport_mode}_stlidx"]
                    
                    # Keep record of the OD pairs for each POI
                    self.od_pairs[str(transport_mode)]["accessibility"][poi_name] = {}
                    self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["origins_zones"] = origins_zones
                    self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["destination_pois"] = destination_pois
                    self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["n_estimates"] = len(origins_zones) * len(destination_pois)

                    # Keep record of all OD pairs
                    self.od_pairs[str(transport_mode)]["accessibility"]["all"] = \
                        self.od_pairs[str(transport_mode)]["accessibility"]["all"] \
                        + list(itertools.product(origins_zones, destination_pois))

            # Remove duplicates but save the inverse mapping
            self.od_pairs[str(transport_mode)]["accessibility"]["all_reduced"], self.od_pairs[str(transport_mode)]["accessibility"]["inverse_mapping"] = \
                np.unique(self.od_pairs[str(transport_mode)]["accessibility"]["all"], axis=0, return_inverse=True) 
            
        self.od_pairs = {}

        for transport_mode in self.world.transport_modes:
            self.od_pairs[str(transport_mode)] = {}

            # Generate ODs for routing computation
            if generate_for_routing:
                generate_ods_routing(transport_mode)
            
            # Generate ODs for accessibility computation
            if generate_for_accessibility:
                generate_ods_accessibility(transport_mode)    

    def stl_create_graph(
            self: object,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Create the STL graph file. The graph is written to a file in :attr:`stl_directory` with the name `{case_study}_{transport_mode}_{weight}_{rank}.gr`.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the graph for.
            weight (str): Weight to use for the graph. Default is 'travel_time_baseline', which is used for the baseline (no flooding) scenario. When using the flooding scenario, use 'travel_time'.
        """
        sys.path.append(os.path.join(CODE_PATH, "external_packages", "generate_fast_lines_cython", ""))
        import fast_lines as fl

        max_edge_value = 60 * 60 * 24  # 24 hours in seconds

        # Get current graph
        G = self.transport_network[str(transport_mode)]

        # Precompute vertex name-to-index mapping
        vertex_name_to_index = {int(v["name"]): str(idx + 1) for idx, v in enumerate(G.vs)}

        # Accumulate lines to write in a list
        lines = []
        lines.append("p sp {} {}\n".format(G.vcount(), G.ecount() * 2))

        # Convert G.es["u"] to a NumPy array for faster indexing. Use NumPy's vectorized operations to map vertex names to indices
        u_array = np.array(G.es["u"]).astype(int)
        u_indices = np.vectorize(vertex_name_to_index.get)(u_array)

        # Convert G.es["v"] to a NumPy array for faster indexing. Use NumPy's vectorized operations to map vertex names to indices
        v_array = np.array(G.es["v"]).astype(int)
        v_indices = np.vectorize(vertex_name_to_index.get)(v_array)
 
        # Convert G.es[weight] to a NumPy array for faster processing. Replace infinite values with max_edge_value
        weights_array = np.array(G.es[weight])
        weights_array = np.where(weights_array == np.inf, max_edge_value, np.ceil(weights_array))
        weights_array = weights_array.astype(str)

        # Concatenate lists of strings to form the lines. Use Cython for faster processing
        lines += fl.generate_lines_cython(
            u_indices.tolist(), v_indices.tolist(), weights_array.tolist()
        )

        # Write all lines to the file at once
        output_file = os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.gr")
        with open(output_file, "w") as f:
            f.writelines(lines)

    def stl_create_index(
            self: object,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Create the STL index for the transport network. The index is written to a file in :attr:`stl_directory` with the name `{case_study}_{transport_mode}_{weight}_{rank}.idx`.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the index for.
            weight (str): Weight to use for the index. Default is 'travel_time_baseline', which is used for the baseline (no flooding) scenario. When using the flooding scenario, use 'travel_time'.
        """

        stl.create_index(
            os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.gr"),
            os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.idx"))

    def stl_create_network(
            self: object,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Create the STL network (graph and index) for the transport mode and weight.
        
        Args:
            transport_mode (TransportMode): Transport mode to create the network for.
            weight (str): Weight to use for the network. Default is 'travel_time_baseline', which is used for the baseline (no flooding) scenario. When using the flooding scenario, use 'travel_time'.
        """

        # Prepare the graph
        self.stl_create_graph(transport_mode, weight)

        # Prepare the index from the graph
        self.stl_create_index(transport_mode, weight)

    def stl_route_trips(
            self: object,
            trip_distribution: pd.DataFrame,
            transport_mode: TransportMode,
            weight: str='travel_time',
            max_edge_value = 86400):
        """
        Route trips according to the trip distribution and available network using the STL indices.
        
        Args:
            trip_distribution (pd.DataFrame): Trip distribution to route. The index and columns should be the zone IDs.
            transport_mode (TransportMode): Transport mode to use for routing.
            weight (str): Weight to use for the routing. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.
            max_edge_value (int): Maximum edge value to use for the routing. Default is 24 hours in seconds (60 * 60 * 24).
        
        Returns:
            tuple: A tuple with two elements:
                - None: Placeholder for the trip weight (not used).
                - pd.DataFrame: Trip duration matrix with the same shape as the input trip distribution. The values are the travel times between origins and destinations.
        """

        trip_duration = trip_distribution.copy() # placeholder for trip weight
        trip_duration.loc[:, :] = np.inf

        if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
            raise NotImplementedError("stl_route_trips: STL routing is not implemented for simplified transport networks.")

        elif self.world.transport_network_type == TransportNetworkType.FULL:

            # Compute the shortest path (travel time) between origins and destinations using the index
            results = stl.shortest_path_ch(
                os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.idx"),
                np.add(self.g_node_origins[str(transport_mode)], 1).tolist(),
                np.add(self.g_node_targets[str(transport_mode)], 1).tolist())
            
            results = [float('inf') if x > max_edge_value else x for x in results]

            # Digest the results to compute the trip duration
            csr = csr_matrix(trip_distribution.to_numpy())
            nonzero_idx = np.array(csr.nonzero())
            trip_duration_np = np.ones(trip_distribution.shape) * np.inf
            trip_duration_np[nonzero_idx[0], nonzero_idx[1]] = results
            trip_duration = pd.DataFrame(trip_duration_np, index=trip_distribution.index, columns=trip_distribution.columns)
            
        else:
            raise ValueError("stl_route_trips: Unknown transport network type")

        return None, trip_duration

    def stl_compute_accessibility_gravity(
            self: object,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Compute gravity-based accessibility. It computes the travel times between origins (POIs) and destinations (accessibility zones) and then computes the accessibility from the travel times.
        
        Attrs:
            transport_mode (TransportMode): Transport mode to compute accessibility for.
            weight (str): Weight to use for the accessibility computation. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.

        Returns:
            dict: Dict with the accessibility results for each POI. Each value is a pd.DataFrame with the accessibility measures for each zone.
        """
        def compute_travel_times(
                transport_mode: TransportMode,
                weight: str):
            """
            Compute the travel times between origins and destinations using the index.
            
            Args:
                transport_mode (TransportMode): Transport mode to compute travel times for.
                weight (str): Weight to use for the travel time computation. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.

            Returns:
                dict: Dict with the travel times for each POI. Each value is a pd.DataFrame with the travel times for each poi to each accessibility zone.            
            """
            
            travel_times = {}

            if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
                raise NotImplementedError("stl_compute_accessibility: STL accessibility computation is not implemented for simplified transport networks.")

            elif self.world.transport_network_type == TransportNetworkType.FULL:
                # Retrieve the OD pairs
                queries = self.od_pairs[str(transport_mode)]["accessibility"]["all_reduced"]

                # Compute the shortest path (in travel time) between origins and destinations using the index
                results = stl.shortest_path_ch(
                        os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.idx"),
                        queries[:, 0].tolist(),
                        queries[:, 1].tolist())
                
                # Reconstruct the results to match the original/full OD pairs
                results = (np.array(results)[self.od_pairs[str(transport_mode)]["accessibility"]["inverse_mapping"]]).tolist()

                # Digest the results to compute the accessibility after
                for poi_name in self.gravity_pois:
                    # Get relevant results for the poi
                    results_poi = np.array(results[0:self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["n_estimates"]]
                                           ).reshape(len(self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["origins_zones"]), 
                                                     len(self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["destination_pois"]))

                    # Create a DataFrame with origins_zones as rows and destination_pois as columns
                    travel_times[poi_name] = pd.DataFrame(
                        results_poi, 
                        index=self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["origins_zones"], 
                        columns=self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["destination_pois"])
                
                    # Remove the results for the POI
                    del results[:self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["n_estimates"]]       


            return travel_times
        
        def compute_accessibility_from_travel_times(
                transport_mode: TransportMode):
            """
            Compute the accessibility from the travel times.

            Args:
                transport_mode (TransportMode): Transport mode to compute accessibility for.
                
            Returns:
                dict: Dict with the accessibility results for each POI. Each value is a pd.DataFrame with the accessibility measures for each zone.    
            """

            accessibility = {}

            alpha = {
                "CAR": .5,
                "BICYCLE": 1,
                "ON_FOOT": 2,
                "TRANSIT_FOOT": 2,
            }
            beta = {
                "CAR": .1,
                "BICYCLE": .2,
                "ON_FOOT": .4,
                "TRANSIT_FOOT": .4,
            }
            v = {
                "CAR": 160,
                "BICYCLE": 40,
                "ON_FOOT": 10,
                "TRANSIT_FOOT": 10,
            }
            
            for poi_name in self.gravity_pois:
                # Start a dataframe to hold the accessibility
                acc = self.accessibility_zones.copy()

                # get the travel time for each zone to its closest POI (ie. the minimum travel time)
                tt_minutes = self.travel_time[str(transport_mode)][poi_name].min(axis=1).to_numpy() / 60
                acc["traveltimeminutes"] = tt_minutes

                # Compute the accessibility measures (we use 3 functions from https://www.sciencedirect.com/science/article/pii/S0143622818302716)
                with np.errstate(divide='ignore'):
                    acc["acc_POW"] = np.power(tt_minutes, -1*alpha[str(transport_mode)])
                acc["acc_POW"][np.isnan(acc["acc_POW"])] = 0
                acc["acc_POW"].loc[acc["acc_POW"]>1] = 1 # set the maximum limit as 1
                acc["acc_EXP"] = np.exp(-1*beta[str(transport_mode)] * tt_minutes)
                acc["acc_GAUS"] = np.exp(-1*np.power(tt_minutes, 2)/v[str(transport_mode)])
                # Compute the average of the three accessibility measures
                acc["acc_AVG"] = np.mean(
                    np.stack((
                        acc["acc_POW"],
                        acc["acc_EXP"],
                        acc["acc_GAUS"]),axis=-1
                    ), 
                    axis=-1)
                
                accessibility[poi_name] = acc

            return accessibility
        
        self.travel_time[str(transport_mode)] = compute_travel_times(transport_mode, weight)
        self.accessibility['gravity'][str(transport_mode)] = compute_accessibility_from_travel_times(transport_mode)
        
        return self.accessibility['gravity'][str(transport_mode)]

    def stl_compute_accessibility_cumulative(
            self: object,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Compute cumulative-based accessibility. It computes the travel times between origins (POIs) and destinations (accessibility zones) and then computes the accessibility from the travel times.
        The accessibility is computed as the count of accessible POIs within a threshold for each transport mode.
        
        Travel times are computed using the index and the results are stored in :attr:`travel_time`. This is structured as:

        .. code-block:: python

            {
                {transport_mode}: {
                    {poi_name}: pd.DataFrame
                }
            }

        where {transport_mode} is the transport mode (e.g., "CAR") and {poi_name} is the name of the POI as defined in :attr:`maat.world.BasicEnvironment.accessibility_pois`. Each value is a pd.DataFrame with the travel times for each POI to each accessibility zone in seconds.

        Accessibility is computed as the count of accessible POIs within a threshold for each transport mode. The results are stored in :attr:`accessibility` as:

        .. code-block:: python

            {
                {transport_mode}: {
                    {poi_name}: pd.DataFrame
                }
            }   

        where {transport_mode} is the transport mode (e.g., "CAR") and {poi_name} is the name of the POI as defined in :attr:`maat.world.BasicEnvironment.accessibility_pois`. 
        Each value is a pd.DataFrame with the accessibility measures for each zone. The accessibility measures are defined in column *acc_COUNT* with the Count of reachable POIs within the threshold.

        Args:
            transport_mode (TransportMode): Transport mode to compute accessibility for.
            weight (str): Weight to use for the accessibility computation. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.
        
        Returns:
            dict: Dict with the accessibility results for each POI. Each value is a pd.DataFrame with the accessibility measures for each zone.
        """
        def compute_travel_times(
                transport_mode: TransportMode,
                weight: str):
            """
            Compute the travel times between origins and destinations using the index.
            
            Args:
                transport_mode (TransportMode): Transport mode to compute travel times for.
                weight (str): Weight to use for the travel time computation. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.

            Returns:
                dict: Dict with the travel times for each POI. Each value is a pd.DataFrame with the travel times for each poi to each accessibility zone.            
            """
            
            travel_times = {}
            
            if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
                raise NotImplementedError("stl_compute_accessibility: STL accessibility computation is not implemented for simplified transport networks.")

            elif self.world.transport_network_type == TransportNetworkType.FULL:
                # Retrieve the OD pairs
                queries = np.array(self.od_pairs[str(transport_mode)]["accessibility"]["all_reduced"])

                # Compute the shortest path (in travel time) between origins and destinations using the index
                results = stl.shortest_path_ch(
                        os.path.join(self.stl_directory, f"{self.world.case_study}_{transport_mode}_{weight}_{self.world.rank}.idx"),
                        queries[:, 0].tolist(),
                        queries[:, 1].tolist())
                
                # Reconstruct the results to match the original/full OD pairs
                results = (np.array(results)[self.od_pairs[str(transport_mode)]["accessibility"]["inverse_mapping"]]).tolist()
                
                # Digest the results to compute the accessibility after
                # We're going to combine the POI lists of the QOL and FGT_cumulative keys in the dictionary here.
                for poi_name in self.cumulative_pois:
                    # Get relevant results for the poi
                    results_poi = np.array(results[0:self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["n_estimates"]]
                                           ).reshape(len(self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["origins_zones"]), 
                                                     len(self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["destination_pois"]))

                    # Create a DataFrame with origins_zones as rows and destination_pois as columns
                    travel_times[poi_name] = pd.DataFrame(
                        results_poi, 
                        index=self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["origins_zones"], 
                        columns=self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["destination_pois"])
                
                    # Remove the results for the POI
                    del results[:self.od_pairs[str(transport_mode)]["accessibility"][poi_name]["n_estimates"]]

            return travel_times
        
        def count_accessible_pois_from_travel_times(
                transport_mode: TransportMode):
            """
            Compute the accessibility from the travel times (i.e., count of accessible POIs within a threshold for each transport mode).
            
            Args:
                transport_mode (TransportMode): Transport mode to compute accessibility for.
            
            Returns:
                dict: Dict with the accessibility results for each POI. Each value is a pd.DataFrame with the accessibility measures for each zone.    
            """

            accessibility = {}

            threshold = {
                "CAR": 60 * 30,
                "BICYCLE": 60 * 15,
                "ON_FOOT": 60 * 10,
                "TRANSIT_FOOT": 60 * 30,
            }
            
            for poi_name in self.cumulative_pois:
                # Start a dataframe to hold the accessibility
                acc = self.accessibility_zones.copy()

                # get the travel time for each zone to all POIs 
                tt_seconds = self.travel_time[str(transport_mode)][poi_name]

                # Count the amount of reachable POIs within the threshold
                count_reachable_pois = (tt_seconds <= threshold[str(transport_mode)]).sum(axis=1).to_numpy()

                # Add the count of reachable POIs to the temporary accessibility dataframe
                acc["acc_COUNT"] = count_reachable_pois

                # Set the accessibility computation for the current POI
                accessibility[poi_name] = acc

            return accessibility

        transport_mode = str(transport_mode)

        self.travel_time[str(transport_mode)] = compute_travel_times(transport_mode, weight)
        self.accessibility['cumulative'][str(transport_mode)] = count_accessible_pois_from_travel_times(transport_mode)
        return self.accessibility['cumulative'][str(transport_mode)]

    def route_trips(
            self: object,
            trip_distribution: pd.DataFrame,
            transport_mode: TransportMode,
            weight: str='travel_time'):
        """
        Route trips according to the trip distribution and available network.

        .. note::

            This method is deprecated and may not work anymore. It has been replaced by :meth:`stl_route_trips` for much faster computation.

        Args:
            trip_distribution (pd.DataFrame): Trip distribution to route.
            transport_mode (TransportMode): Transport mode to use for routing.
            weight (str): Weight to use for routing. Default is 'travel_time'. Use 'travel_time_baseline' for the baseline scenario.
        
        Returns:
            tuple: Tuple with the volume of trips and the trip duration.

        .. attention::
            This method is old and may not work anymore. It has been replaced by :meth:`stl_route_trips` for much faster computation.

        """

        trip_duration = trip_distribution.copy() # placeholder for trip weight
        trip_duration.loc[:, :] = np.inf

        if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
            for _, od_pair in trip_distribution.melt(ignore_index=False, var_name='destination', value_name='volume', ).reset_index().rename(columns={'index': 'origin'}).iterrows():
                # If there are no trips between origin and destination, continue
                if od_pair.volume == 0:
                    continue

                g_node_origin = self.transport_network[str(transport_mode)].vs.find(str(od_pair.origin))
                g_node_destination = self.transport_network[str(transport_mode)].vs.find(str(od_pair.destination))

                # Compute the shortest path between origin and destination (edges traversed)
                path = self.transport_network[str(transport_mode)].get_shortest_path(g_node_origin, 
                                                           g_node_destination, 
                                                           weights=weight, 
                                                           output="epath")
                
                # If there is no path between origin and destination, continue
                if len(path) == 0:
                    continue

                # Compute the total length of the path
                path_length = self.transport_network[str(transport_mode)].distances(g_node_origin, 
                                                          g_node_destination, 
                                                          weights=weight)

                trip_duration.loc[od_pair.origin, od_pair.destination] = path_length[0][0]

                # Update the volume of the edges
                for edge in path:
                    self.transport_network[str(transport_mode)].es[edge]['volume'] += od_pair.volume

                volume = np.array(self.transport_network[str(transport_mode)].es["volume"])

        elif self.world.transport_network_type == TransportNetworkType.FULL:
            csr = csr_matrix(trip_distribution.to_numpy())
            nonzero_idx = np.array(csr.nonzero())
            
            def compute_paths(a, b, transport_network, weight):
                """Compute the lenght and path of shortest path between two nodes using some weight."""

                # Initialize the distance to default (infinity)
                distance = np.inf

                # Compute the shortest path between origin and destination (edges traversed)
                path = transport_network.get_shortest_paths(a, to=b, weights=weight, output="epath")

                if path[0]:
                    # Sum the weights along the path if it exists
                    distance = sum(transport_network.es[e][weight] for e in path[0])
                    
                return [distance, (path[0], )]
   
            results_routes = None
            # Function to run in parallel
            def parallel_compute(inputs):
                return compute_paths(*inputs)

            args1 = ((a, b, self.transport_network[str(transport_mode)], weight) 
                     for a, b in zip(self.g_node_origins[str(transport_mode)], self.g_node_targets[str(transport_mode)]))
            
            # Using ThreadPoolExecutor
            with concurrent.futures.ThreadPoolExecutor(max_workers=128) as executor:
                results_routes = list(executor.map(parallel_compute, args1))

            # Workout the routing results
            # Work in NumPy array for faster indexing
            trip_duration_np = np.ones(trip_distribution.shape) * np.inf
            trip_distribution_np = trip_distribution.to_numpy()

            # Extract volumes and path lengths
            volumes = trip_distribution_np[nonzero_idx[0], nonzero_idx[1]]
            path_lengths = np.array([path_length for path_length, _ in results_routes])
            paths = np.array([results_routes[i][1] for i in range(len(results_routes))], dtype=object)

            # Update transport network volumes
            for volume_i, path_i in zip(volumes, paths):
                self.transport_network[str(transport_mode)].es[path_i]["volume"] = np.array(self.transport_network[str(transport_mode)].es[path_i]["volume"]) + volume_i

            # Update trip durations
            trip_duration_np[nonzero_idx[0], nonzero_idx[1]] = path_lengths
            trip_duration = pd.DataFrame(trip_duration_np, index=trip_distribution.index, columns=trip_distribution.columns)

            # Set the volume per edge
            volume = np.array(self.transport_network[str(transport_mode)].es["volume"])
        
        return volume, trip_duration

    def update_travel_time(
            self: object,
            transport_mode: TransportMode):
        """
        Update transport network travel time.
        It begins by checking the transport network type.
        If it is ``full``, it starts by computing the effective water depth and storing the result in :attr:`effective_water_depth`.
        Then, it computes the travel speed based on the effective water depth. 
        Finally, it computes the travel time based on the trvel speed and distance. The travel time is then stored in the transport network in parameter *travel_time* in the edges of :attr:`transport_network`.
        
        Args:
            transport_mode (TransportMode): Transport mode to update.
        
        Raises:
            ValueError: If the transport network type is not available.
        """

        if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
            raise NotImplementedError("update_travel_time: Travel time update is not implemented for simplified transport networks.")
        
        elif self.world.transport_network_type == TransportNetworkType.FULL:
            # Length of edges in km and base speeds in kph
            distance_km = np.array(self.transport_network[str(transport_mode)].es["length"]) * 1e-3
            base_speeds = np.array(self.transport_network[str(transport_mode)].es["speed_kph"])
            if transport_mode not in [TransportMode.BICYCLE, TransportMode.ON_FOOT, TransportMode.CAR]:
                edge_types = np.array(self.transport_network[str(transport_mode)].es["edge_type"])
            else:
                edge_types = None

            # Compute the maximum speed in km per second given water depth levels
            speed_km_sec = max_speed_per_water_depth(self.effective_water_depth[str(transport_mode)], 
                                                     base_speeds, 
                                                     edge_types,
                                                     transport_mode,) / (60 * 60)

            # Compute the travel time in seconds
            with np.errstate(divide='ignore'):
                travel_time = np.round(distance_km / speed_km_sec, 1)
                
            # Update the travel time and reset the volume
            self.transport_network[str(transport_mode)].es["travel_time"] = travel_time
            self.transport_network[str(transport_mode)].es["volume"] = 0.

    def update_water_depth(
            self: object,
            transport_mode: TransportMode,
            water_depths: np.ndarray):
        """
        Update the water depth on the transport network edges. Given the *transport_mode*, it updates the water depth on the edges of the associated transport network :attr:`transport_network`.
        
        Args:
            transport_mode (TransportMode): Transport mode to update.
            water_depths (np.ndarray): Water depths to set on the transport network edges.
        
        Raises:
            ValueError: If the transport network type is not available.
        """
        
        if self.world.transport_network_type == TransportNetworkType.SIMPLIFIED:
            self.transport_network[str(transport_mode)].vs["water_depth"] = water_depths

        elif self.world.transport_network_type == TransportNetworkType.FULL:
            self.transport_network[str(transport_mode)].es["water_depth"] = water_depths

        else:
            raise ValueError("Transport network type not available: {}".format(self.world.transport_network_type))

    def update_effective_water_depth(
            self: object,
            transport_mode: TransportMode):
        """
        Update the effective water depth on the transport network edges. It computes the effective water depth as the sum of the water depth and the water depth modifier, 
        and stores it in :attr:`effective_water_depth`.
        
        Args:
            transport_mode (TransportMode): Transport mode to update the its network.
        """
        # Compute the effective water depth
        self.effective_water_depth[str(transport_mode)] = np.maximum(np.array(self.transport_network[str(transport_mode)].es["water_depth"]) + np.array(self.transport_network[str(transport_mode)].es["water_depth_modifier"]), 0)
        
        # Update the effective water depth in the transport network edges
        self.transport_network[str(transport_mode)].es["effective_water_depth"] = self.effective_water_depth[str(transport_mode)]

    def update_transport_network(
            self: object,
            transport_mode: TransportMode,
            water_depths: np.ndarray):
        """
        Update transport network based on new water depths. It first updates the water depth using :meth:`update_water_depth` and then updates the travel time using :meth:`update_travel_time` based on the new water depths.
        
        Args:
            transport_mode (TransportMode): Transport mode to update.
            water_depths (np.ndarray): Water depths to set on the transport network edges.
        """

        # Update the water depth
        self.update_water_depth(transport_mode, water_depths)

        # Update the effective water depth
        self.update_effective_water_depth(transport_mode)

        # Update the travel time
        self.update_travel_time(transport_mode)

    def set_water_depth(
            self: object,
            water_depths: dict):
        """
        Set the water depth on the transport network edges and then updates the effective water depth. 
        
        Args:
            water_depths (np.ndarray): Water depths to set on the transport network edges.
        """

        for transport_mode in self.world.transport_modes:
            # Update the water depth for the transport mode
            self.update_water_depth(transport_mode, water_depths[str(transport_mode)]) 

            # Update the effective water depth for the transport mode
            self.update_effective_water_depth(transport_mode)
       
    def step(
            self: object,
            water_depths: dict):
        """
        Step function to update the transport network and simulate trips' routing and accessibility. 
        It starts by updating the transport network for each transport mode using :meth:`update_transport_network` and updating the STL network using :meth:`stl_create_network`.
        Then, it routes trips using :meth:`stl_route_trips` if :attr:`maat.world.BasicEnvironment.transport_include_routing` is set to True and computes 
        accessibility using :meth:`stl_compute_accessibility_gravity` and :meth:`stl_compute_accessibility_cumulative` if :attr:`maat.world.BasicEnvironment.transport_include_accessibility` is set to True.
        
        Args:
            water_depths (dict): Dictionary with water depths for each transport mode. The keys are the transport modes and the values are the np.ndarrays water depths.
        """

        # Update the transport networks for the different transport modes
        for transport_mode in self.world.transport_modes:
            self.update_transport_network(transport_mode, water_depths[str(transport_mode)])

            # Setup STL resources (graph and index)
            self.stl_create_network(transport_mode, weight="travel_time")

        # Normal OD routing simulation
        if self.world.transport_include_routing:
            # Update ODs/Trip distributions
            # TODO: implement this
            for transport_mode in self.world.transport_modes:
                self.trip_distribution[str(transport_mode)]["impacted"] = self.trip_distribution[str(transport_mode)]["original"]

            # Route trips
            for transport_mode in self.world.transport_modes:
                self.network_volume[str(transport_mode)]["impacted"], self.trip_length[str(transport_mode)]["impacted"] = self.stl_route_trips(
                    self.trip_distribution[str(transport_mode)]["impacted"], 
                    transport_mode=transport_mode,
                    weight="travel_time")

        # Compute accessibility if required
        # Initialize accessibility dict if not present
        if not hasattr(self, "accessibility") or self.accessibility is None:
            self.accessibility = {}

        # Cumulative accessibility
        if self.world.transport_include_cumulative_accessibility:
            if "cumulative" not in self.accessibility:
                self.accessibility["cumulative"] = {}
            for transport_mode in self.world.transport_modes:
                # Compute and store cumulative accessibility for each mode
                self.accessibility["cumulative"][str(transport_mode)] = self.stl_compute_accessibility_cumulative(
                    transport_mode=transport_mode, weight = "travel_time" # set this to travel_time_baseline for a 0mm scenario
                )

        # Gravity accessibility
        if self.world.transport_include_gravity_accessibility:
            if "gravity" not in self.accessibility:
                self.accessibility["gravity"] = {}
            for transport_mode in self.world.transport_modes:
                # Compute and store gravity accessibility for each mode
                self.accessibility["gravity"][str(transport_mode)] = self.stl_compute_accessibility_gravity(
                    transport_mode=transport_mode, weight = "travel_time"
                )
  
    def reset(
            self: object):
        """
        Reset the transport model.
        """

        for transport_mode in self.world.transport_modes:
            # Reset the water depth modifiers for the transport network
            self.transport_network[str(transport_mode)].es["water_depth_modifier"] = 0.0

            #  Reset the action-specific water depth modifiers for the transport network
            for action_name in self.world.action_set.types: 
                self.transport_network[str(transport_mode)].es["water_depth_modifier_action_" + str(action_name)] = 0.0

            # Reset the travel time
            self.transport_network[str(transport_mode)].es["travel_time"] = self.transport_network[str(transport_mode)].es["travel_time_baseline"]

            # Reset the transport network volume on the edges
            self.transport_network[str(transport_mode)].es["volume"]=0

