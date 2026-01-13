#!python
"""
MAAT main module. It contains the environment class and the main functions to run the environment.
"""
from __future__ import annotations

# General imports
import branca.colormap as cm
import copy
from enum import Enum
import fiona
import folium
import geopandas as gpd
import matplotlib
import numpy as np 
import os, sys
import osmnx as ox
import pandas as pd
from pathlib import Path
import pickle
import random 
import scipy
from scipy.stats import gumbel_r
from sklearn.preprocessing import MultiLabelBinarizer
import shapely as shp
from collections.abc import Iterable

# Climada imports
from climada.hazard import Hazard
from climada.entity import Exposures
from climada.entity import ImpactFunc, ImpactFuncSet
import climada.util.lines_polys_handler as u_lp

# Filter out warnings from climada
import logging
import warnings
logging.getLogger('climada').setLevel(logging.ERROR)
warnings.simplefilter(action='ignore', category=FutureWarning)

import random
random.seed(42)
np.random.seed(42)

# Reinforcement learning imports
import gymnasium as gym
from gymnasium import spaces

import maat.actions as actions
import maat.transport as transport
import maat.render as render
import maat.events as events
import maat.reward as reward
from maat.config import *

sys.path.append(os.path.join(CODE_PATH, "external_packages"))
from gp.src.gp_data import load_data_single, load_scalers, get_feature_names, split_data, process_data, scale_data
from gp.src.gp_models import CollectedGP


class SurrogateGPHighVariance(Exception):
    pass
class SurrogateGPDoNotRun(Exception):
    pass

class ExperimentLocation(Enum):
    """
    Case study location. Each case study is identifiable by a tuple of (*case_study_area*, *case_study*).
    """

    # Copenhagen
    IndreBy = ("Copenhagen", "IndreBy")
    """
    Indre By case study in Copenhagen, Denmark.
    """
    IndreNord = ("Copenhagen", "IndreNord")
    """
    Indre By, Norebro, and Osterbro case study in Copenhagen, Denmark.
    """
    IndreNordFredAma = ("Copenhagen", "IndreNordFredAma")
    """
    Indre By, Norebro, Osterbro, Frederiksberg, and Amager case study in Copenhagen, Denmark.
    """

    Copenhagen = ("Copenhagen", "Copenhagen")
    """
    Full Copenhagen case.
    """
    
    # Esbjerg
    Esbjerg = ("Esbjerg", "Esbjerg")
    """
    Esbjerg case study in Esbjerg, Denmark.
    """
    Fano = ("Esbjerg", "Fano")
    """
    Fano case study in Esbjerg, Denmark.
    """
    EsbjergFano = ("Esbjerg", "EsbjergFano")
    """
    Esbjerg and Fano case study in Esbjerg, Denmark.
    """

    def __str__(self):
        return self.case_study_area + ", " + self.case_study
    
    def __repr__(self):
        return self.case_study_area + ", " + self.case_study
    
    def __new__(cls,
                case_study_area: str, 
                case_study: str):
        """
        Create a new CaseStudy instance.
        
        Args:
            cls: The class itself.
            case_study_area (str): Name of the outermost municipal case study area (e.g., "Copenhagen", "Esbjerg").
            case_study (str): Name of the case study (e.g., "IndreBy", "Copenhagen", "Esbjerg").
        """
        obj = object.__new__(cls)
        obj._cls = cls
        obj._case_study_area = case_study_area
        obj._case_study = case_study

        return obj

    @property
    def case_study_area(self):
        """Returns the case study area."""
        return self._case_study_area

    @property
    def case_study(self):
        """Returns the case study."""
        return self._case_study
    
    @property
    def cls(self):
        """Returns the object type."""
        return self._cls


class BasicEnvironment(gym.Env):
    """
    MAAT environment.

    Attributes:
        observation_year (int): Current year in the environment.
        period (int): Current period in the environment.
        max_time_steps (int): Maximum number of time steps in the environment.
        periods_per_time_step (int): Number of periods per time step in the environment.
    
        experiment_location (ExperimentLocation): Experiment location. Each experiment location is identifiable by a tuple of (*case_study_area*, *case_study*).
        case_study_area_limits (shp.Polygon): Municipal geographic limits of the case study area.
        case_study_limits (shp.Polygon): Limits of the TAZ.
        taz_zones_ids (list): List of Traffic Assignment Zones (TAZ) IDs to be used in the environment.
        taz (gpd.GeoDataFrame): Traffic Assignment Zones (TAZ) GeoDataFrame containing the TAZ zones defined by :attr:`taz_zones_ids` and all their properties.
        assets_types (list): List of asset types to be considered in the environment. It can contain the following values:
            
            - `network`: Transport network assets.
            - `network_dis`: Disaggregated transport network assets.

        exposures (dict): Dictionary of exposures in the environment. It contains the following keys depending on the selected `transport_mode`:
            
            - `{transport_mode}_network`: Exposures for the transport mode's network.
            - `{transport_mode}_network_nodes`: Nodes of the transport mode's network.
            - `{transport_mode}_network_edges`: Edges of the transport mode's network.
            - `{transport_mode}_network_dis`: Disaggregated exposures for transport mode's network.
            
        model_transp (transport.TransportModel): Transport model for the environment.
        transport_network_type (transport.TransportNetworkType): Transport network type.
        transport_modes (list[transport.TransportMode]): List of transport modes to be used in the environment.
        # TODO: Further expand wb_parameters docstring - or is this even the right place to explain this in this depth?
        wb_parameters (dict): Nested dictionary containing parameters used for wellbeing calculations. Contains three components (corresponding to three keys): "QOL", "FGT_gravity", and "FGT_cumulative". These dictionaries respectively contain the parameters for the quality of life, FGT gravity and FGT cumulative computations, which can be separated by group.

                Example structure:
        "QOL": {
        "weights": {"health": 1, "sports": 0.8, "cultural": 1.2},
        },
        "FGT_gravity": {
                "groups": [
                    {"pois": ["public_transportation"],
                    "params": {"gravity_function": "acc_EXP", "z": 0.6, "alpha": 1}},
                    {"pois": ["health", "sports"],
                    "params": {"gravity_function": "acc_POW", "z": 0.4, "alpha": 1}},
                ]},
        "FGT_cumulative": {
                "groups": [
                    {"pois": ["public_spaces", "education"],
                    "params": {"z": 3, "alpha": 1}},
                ]}
                }

        transport_include_routing (bool): Whether to include routing in the transport model.
        transport_include_cumulative_accessibility (bool): Whether to include cumulative accessibility in the transport model.
        transport_include_gravity_accessibility (bool): Whether to include gravity-based accessibility in the transport model.
        model_qol (maat.quality_of_life.QualityOfLifeModel): Quality of life model for the environment.
        
        model_impacts_transport (maat.impacts_transport.ImpactsTransportModel): Impacts transport model for the environment.

        model_reward (reward.RewardModel): Reward model for the environment.
        impacts (dict): Dictionary of impacts in the environment. It contains the following keys depending on the selected reward components:
            
            - `actions_direct_cost`: Direct costs of actions.
            - `actions_maintenance_cost`: Maintenance costs of actions.
            - `transport_direct_infrastructure`: Direct infrastructure impacts of transport.
            - `transport_indirect_notravel`: Indirect impacts of transport without travel.
            - `transport_indirect_delays`: Indirect delays of transport.
            - `wellbeing_quality_of_life`: Wellbeing and quality of life impacts.
        
        model_events (events.Event): Event model for the environment.
        impact_functions (ImpactFuncSet): Set of impact functions to be used in the environment.

        action_set (maat.actions.ActionSet): Set of actions available in the environment. 
        active_actions (list): List of currently active actions in the environment.
        action_taken (int): Current action taken in the environment.
        previous_actions (list): List of previous actions taken in the environment.
        action_space (gym.spaces.MultiDiscrete): Action space of the environment.
        observation_space (gym.spaces.Box): Observation space of the environment.
        edge_index: TODO: NEED DOCUMENTATION
        steps_global: TODO: NEED DOCUMENTATION

        _render_mode (str): Render mode for the environment. Can be "human" or "ansi".
        model_render (render.Render): Render model for the environment.
        
    Methods:
        render_ansi(): Render the environment in ANSI mode. This is an alias for :meth:`maat.render.Render.render_ansi()`.
        render_human(): Render the environment in human mode. This is an alias for :meth:`maat.render.Render.render_human()`.
    """

    metadata = {
        "render_modes": ["human", "ansi"],
        }

    # ==================================================================== #
    # INIT
    # ==================================================================== #
    def __init__(
            self: object,
            render_mode="ansi",
            assets_types=["network"],
            event_types: list=[events.EventType.RAINFALL],
            event_properties: dict={
                "sampling_scheme": events.RainfallSampling.DETERMINISTIC,
                "events_disk_location": "hdf5/resampled_10m",
                "custom_intensity_array": [],
                "custom_array_add_noise": True,
                "deterministic_intensity": 160,
                "klimaatlas_rcp": "RCP8.5",
            },
            episode_time_steps: int=77,
            periods_per_time_step: int=1,
            case_study: ExperimentLocation=ExperimentLocation.IndreBy, # One of the following ["IndreBy", "IndreNord", "IndreNordFredAma", "Copenhagen"]
            transport_network_type: transport.TransportNetworkType = transport.TransportNetworkType.FULL,
            transport_modes=["transport.TransportMode.CAR"],
            wb_parameters: dict={},
            rl_reward_components: list=[reward.RewardComponent(beta=1., name=reward.RewardComponentName.ImpactTransportIndirectDelays),],
            rl_actions: list=[actions.DoNothing],
            rank: int=0,
            config_name: str="default",
            use_gp_surrogate: bool=False):
        
        # TODO: Update docstring to include wb_parameters and get rid of transport_pois_in_accessibility docstring and fgt_parameters docstring
        """
        Initialize the MAAT environment.
        
        Args:
            render_mode (str): Render mode for the environment. Can be "human" or "ansi". Defaults to "ansi".
            assets_types (list): List of asset types to be considered in the environment. Defaults to ["network"].
            event_types (list): List of event types to be considered in the environment. Defaults to [events.EventType.RAINFALL].
            event_properties (dict): Dictionary of event properties to be used in the environment. Defaults to a dictionary with properties for rainfall events.
            episode_time_steps (int): Maximum number of time steps in the environment. Defaults to 77.
            periods_per_time_step (int): Number of periods per time step in the environment. Defaults to 1.
            case_study (ExperimentLocation): Case study location. Defaults to ``ExperimentLocation.IndreBy``.
            transport_network_type (transport.TransportNetworkType): Transport network type. Defaults to ``transport.TransportNetworkType.FULL``.
            transport_modes (list[transport.TransportMode]): List of transport modes to be used in the environment. Defaults to [``transport.TransportMode.CAR``].
            transport_pois_in_accessibility (dict): Points of interest to be used in accessibility computations. Defaults to an empty dictionary. Keys should be "QOL", "FGT_gravity", and "FGT_cumulative", and values are lists of POI names.
            fgt_parameters(dict): FGT parameters for the environment. Needs to have keys "gravity" and "cumulative", and contain threshold values (associated with key 'z') and poverty aversion parameters (associated with key 'alpha') for both gravity and cumulative dicts.
            rl_reward_components (list[reward.RewardComponent]): List of reward components to be used in the environment. Defaults to a list with one component for indirect delays.
            rank (int): Rank of the process running the environment, used for distributed training. Defaults to 0.
            config_name (str): Name of the configuration for the environment. Defaults to "default".
            use_gp_surrogate (bool): Whether to use the GP surrogate model for the environment. Defaults to False.
        """
        
        import maat.impacts_transport as impacts_transport
        import maat.quality_of_life as qol
        
        self.use_gp_surrogate = use_gp_surrogate

        # Define maximum episode step size and number of periods per time step
        self.max_time_steps = episode_time_steps
        assert self.max_time_steps > 0, "Episode time steps must be greater than 0."
        self.periods_per_time_step = periods_per_time_step
        assert self.periods_per_time_step > 0, "Periods per time step must be greater than 0."

        # Step tracking
        self.observation_year = 0

        # Action tracking
        self.action_taken = 0
        self.previous_actions = []
        
        self.rank = rank
        self.config_name = config_name
        # Save config transport network type and modes
        self.transport_network_type = transport_network_type
        self.transport_modes = transport_modes

        # ================================================================== #
        # WB MODEL PARAMETERS
        # ================================================================== #
        # save wb_parameters to attribute
        self.wb_parameters = wb_parameters

        # Get list of all accessibility types in use
        self.accessibility_types = list(wb_parameters.keys())

        # Create lists of pois per accessibility type
        transport_pois_in_accessibility = {}
        for key in wb_parameters:
            if key == 'QOL':
                if 'weights' not in wb_parameters.get(key, {}):
                    raise KeyError(f"'weights' dict not found inside {key=} for 'wb_parameters'.")
                transport_pois_in_accessibility[key] = list(wb_parameters[key]['weights'].keys())
            elif key in ('FGT_gravity','FGT_cumulative'):
                poi_list = []
                if 'groups' not in wb_parameters.get(key, {}):
                    raise KeyError(f"'groups' dict not found inside {key=} for 'wb_parameters'.")
                for group in wb_parameters[key]['groups']:
                    poi_list.append(group['pois'])
                    transport_pois_in_accessibility[key] = list(dict.fromkeys(x for sublist in poi_list for x in sublist))

        self.transport_pois_in_accessibility = transport_pois_in_accessibility

        # save fgt parameters
        if any(k in wb_parameters for k in ('FGT_gravity', 'FGT_cumulative')):
            all_alpha = [
                a for k in ('FGT_gravity', 'FGT_cumulative')
                for g in wb_parameters[k]['groups']
                for a in (g['params']['alpha'] if isinstance(g['params']['alpha'], list)
                        else [g['params']['alpha']])
            ]
            if len(set(all_alpha)) > 1:
                raise ValueError("FGT calculations only support one value for alpha at the moment. Please ensure that you have " \
                "not included more than one value in wb_parameters.")
            
        fgt_parameters = {}
        for key in wb_parameters:
            if key in ('FGT_gravity', 'FGT_cumulative'):
                for group in wb_parameters[key]['groups']:
                    alpha = group['params']['alpha']
                    if isinstance(alpha, Iterable) and not isinstance(alpha, (str, bytes)) and len(alpha) > 1:
                        raise ValueError(f"Please only specify one value for alpha inside {key=} for 'wb_parameters'.")
                fgt_parameters[key] = wb_parameters[key]['groups'] # Now we can access different groups of parameters by indexing the fgt_parameters dict (after accessing the accessibility type using the desired key)

        self.fgt_parameters = fgt_parameters
        # =================================================================== #
        # CASE STUDY 
        # =================================================================== #
        # Initialize case study-specific parameters including area limits, city zones, and TAZ
        self.initialize_case_study(case_study)

        # =================================================================== #
        # REWARD 
        # =================================================================== #
        self.model_reward = self.initialize_reward(rl_reward_components, self.max_time_steps, self.periods_per_time_step)
        
        self.transport_include_routing = (reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.model_reward.components_names or \
                                          reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.model_reward.components_names or \
                                          reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.model_reward.components_names)

        self.transport_include_gravity_accessibility = reward.RewardComponentName.WellbeingFGTGravity.value in self.model_reward.components_names or 'FGT_gravity' in self.accessibility_types
        self.transport_include_cumulative_accessibility = (reward.RewardComponentName.WellbeingFGTCumulative.value in self.model_reward.components_names or \
                                                           reward.RewardComponentName.WellbeingQualityOfLife.value in self.model_reward.components_names) or \
                                                            ('FGT_cumulative' in self.accessibility_types or 'QOL' in self.accessibility_types)
        
        # Saving these as attributes because step function uses 'reward' to define dictionary.
        self.WellbeingFGTGravityIsReward = reward.RewardComponentName.WellbeingFGTGravity.value in self.model_reward.components_names
        self.WellbeingFGTCumulativeIsReward = reward.RewardComponentName.WellbeingFGTCumulative.value in self.model_reward.components_names
        self.WellbeingQualityOfLifeIsReward = reward.RewardComponentName.WellbeingQualityOfLife.value in self.model_reward.components_names

        # =================================================================== #
        # HAZARDS
        # =================================================================== #
        # Initialize hazard model
        self.model_events = self.initialize_events(event_types, event_properties)

        # =================================================================== #
        # ASSETS 
        # =================================================================== #
        # Define assets types to consider
        self.assets_types = assets_types
        if "network" in self.assets_types:
            self.assets_types += ["network_dis"]
        assert len(self.assets_types) > 0, "No assets types defined."

        self.exposures = self.get_assets_exposures(self.model_events.event)

        # =================================================================== #
        # IMPACT FUNCTIONS 
        # =================================================================== #
        self.original_impact_function_ids = [1, 3, 5, 7, 99] 
        self.impact_functions = self.define_impact_functions()

        # =================================================================== #
        #  TRANSPORT 
        # =================================================================== #
        # Transport model initialization
        self.model_transp = transport.TransportModel(self)
    
        # =================================================================== #
        # IMPACTS 
        # =================================================================== #
        self.impacts = {}
        self.impacts_episode = []

        # ====================================== #
        # IMPACTS FROM ACTIONS
        self.impacts["actions_direct_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["actions_maintenance_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        # ====================================== #
        # IMPACTS ON TRIPS
        if self.transport_include_routing:
            self.model_impacts_transport = impacts_transport.ImpactsTransportModel(self)

            self.impacts["transport_direct_infrastructure"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
            self.impacts["transport_indirect_notravel"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
            self.impacts["transport_indirect_delays"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        # ====================================== #
        # IMPACTS ON WELLBEING/QUALITY OF LIFE
        # Save fgt parameters to pass on to quality of life model
        self.fgt_parameters = fgt_parameters

        # Initialise qol model
        if self.transport_include_gravity_accessibility or self.transport_include_cumulative_accessibility:
            self.model_qol = qol.QualityOfLifeModel(self)

        # Prepare impacts        
        if self.WellbeingFGTGravityIsReward:
            self.impacts["wellbeing_FGT_gravity"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        if self.WellbeingFGTCumulativeIsReward:
            self.impacts["wellbeing_FGT_cumulative"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        if self.WellbeingQualityOfLifeIsReward:
            self.impacts["wellbeing_quality_of_life"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        # =================================================================== #
        # ACTIONS 
        # =================================================================== #
        self.rl_actions = rl_actions
        self.action_set = actions.ActionSet(
            list_of_actions=self.rl_actions,
            zones=self.taz_zones_ids, 
            assets={str(transport_mode) + "_network": self.exposures[str(transport_mode) + "_network"].gdf for transport_mode in self.transport_modes})
    
        # Action space
        # TODO 
        action_space_size = self.action_set.get_action_space()
        if isinstance(action_space_size, int):
            self.action_space = spaces.Discrete(action_space_size)
        elif isinstance(action_space_size, list):
            self.action_space = spaces.MultiDiscrete(action_space_size)
        
        # if self.case_study in ["Esbjerg", "Fano", "EsbjergFano"] and isinstance(self.model_events, events.StormsurgeEvent):
        #     total_available_actions = 3 # TODO 
        #     self.action_space = spaces.Discrete(total_available_actions)
        # else:
        #     self.action_space = spaces.MultiDiscrete([len(self.action_set.types)] * len(self.taz_zones_ids))


        # =================================================================== #
        # OBSERVATION 
        # =================================================================== #
        # Observation space
        obs_len = (
            1  # year
            + 1 # rain
            + len(self.taz_zones_ids)*len(self.transport_modes) # zone_water_depth
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.model_reward.components_names else 0) # ImpactTransportIndirectDelays
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.model_reward.components_names else 0) # ImpactTransportIndirectNoTravel
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.model_reward.components_names else 0) # ImpactTransportDirectInfrastructure
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.WellbeingQualityOfLife.value in self.model_reward.components_names else 0) # WellbeingQualityOfLife
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.WellbeingFGTCumulative.value in self.model_reward.components_names else 0) # WellbeingFGTCumulative
            + (len(self.taz_zones_ids)*len(self.transport_modes) if reward.RewardComponentName.WellbeingFGTGravity.value in self.model_reward.components_names else 0) # WellbeingFGTGravity
            + (len(self.taz_zones_ids) if reward.RewardComponentName.ActionsDirectCost.value in self.model_reward.components_names else 0) # ActionsDirectCost
            + (len(self.taz_zones_ids) if reward.RewardComponentName.ActionsMaintenanceCost.value in self.model_reward.components_names else 0) # ActionsMaintenanceCost
            + len(self.taz_zones_ids)*len(self.transport_modes)*(len(self.action_set.types)-1) # zone_modifiers
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_len,),
            dtype=np.float64)
         
        self.create_edge_index() #create edge index for the GNN

        # =================================================================== #
        # RENDERING 
        # =================================================================== #
        self.initialize_render(render_mode)
        
        # TODO what is this? why is it nedeed?
        for transport_mode in self.transport_modes:
            graph = self.model_transp.transport_network[str(transport_mode)]
            for action_name in self.action_set.types: 
                graph.es["water_depth_modifier_action_" + str(action_name)] = [0.0] * graph.ecount()
        del graph

        self.buffer = {}
        self.buffer["observation"] = []
        self.buffer["action"] = []
        self.buffer["reward"] = []
        self.buffer["done"] = []
        
        self.steps_global = 0

        # =================================================================== #
        # GP SURROGATE 
        # =================================================================== # 
        if self.use_gp_surrogate:
            self.init_gp_surrogate()

    def init_gp_surrogate(self):

        #### SETUP PATHS
        gp_folder_dir = Path("/mnt/raid1/MAAT/gp_surrogate")
        col_names_dir = gp_folder_dir / "data/col_names.txt"
        geodata_dir = gp_folder_dir / "data/geodata_dict.txt"
        data_dir = gp_folder_dir / "data/maat_dataset_single.pkl"
        model_dir = gp_folder_dir / "pretrained"

        ##### CUDA
        self.device = 'cuda'
        self.gp_surrogate = None

        ##### LOAD CORE DATA TO NAVIGATE OBS VECTOR
        # Load column order
        with open(col_names_dir, "r") as f:
            col_names = [line.strip() for line in f.readlines()]
        self.col_map = {name: i for i, name in enumerate(col_names)}

        self.surrogate_variance_threshold = 0.6

        # Load region order
        with open(geodata_dir, "r") as f:
            regions = [line.split(':')[0] for line in f.read().splitlines()]

        ##### load scalers
        self.x_scaler, self.y_scaler = load_scalers(path = model_dir)

        ### Load data point
        data = load_data_single(data_dir)

        ##### CREATE THE FEATURE LOOKUP FUNCTION
        self.feature_names = get_feature_names(regions)

        ### Process data point
        x_data, y_data, x_col_map, y_col_map = split_data(data, self.col_map)
        val_data_travel, val_data_cancel, val_data_infra = process_data(x_data, y_data, x_col_map, y_col_map, self.feature_names)

        ### Initialize model
        self.gp_surrogate = CollectedGP(val_data_travel, val_data_cancel, val_data_infra, device = self.device)
        self.gp_surrogate.build_model()
        self.gp_surrogate.load_model(model_dir = model_dir)

    def create_edge_index(
            self):
        """
        .. attention::
            NEED DOCUMENTATION
        """
        # 1. Convert your list of zone IDs to a lookup dictionary
        zone_id_to_idx = {zone_id: idx for idx, zone_id in enumerate(self.taz_zones_ids)}

        # 2. Filter TAZ GeoDataFrame to only the selected zones
        taz_filtered = self.taz[self.taz['zoneid'].isin(self.taz_zones_ids)].copy()

        # 3. Compute spatial neighbors using touches/intersects
        BUFFER_RADIUS = 150  # in meters – tweak as needed

        # Ensure data is in a projected CRS for accurate distance
        taz_projected = taz_filtered.to_crs(epsg=25832)  # UTM for Denmark

        neighbors = {}
        for i, zone in taz_projected.iterrows():
            # Create a buffer around the current zone
            buffered = zone.geometry.buffer(BUFFER_RADIUS)

            # Find all zones that intersect with this buffer (i.e., within ~50m)
            nearby = taz_projected[taz_projected.geometry.intersects(buffered)]

            current_idx = zone_id_to_idx[zone['zoneid']]
            neighbors[current_idx] = [
                zone_id_to_idx[row['zoneid']]
                for _, row in nearby.iterrows()
                if row['zoneid'] != zone['zoneid']
            ]
        # 4. Build edge_index as a list of (src, dst) pairs (undirected edges, both directions)
        edges = []
        for src, dst_list in neighbors.items():
            for dst in dst_list:
                edges.append((src, dst))  # src -> dst

        # 5. Convert to PyTorch edge_index tensor
        self.edge_index = np.array(edges, dtype=np.int64).T  # Transpose to get the correct shape

    # ==================================================================== #
    # ASSETS
    # ==================================================================== #
    def get_network_assets(
            self: object,
            transport_mode: transport.TransportMode,
            load_from_pickle: bool,
        ):
        """
        Get transport network assets.

        Args:
            transport_mode (transport.TransportMode): Transport mode to get the network assets for.
            load_from_pickle (bool): Whether to load the network assets from a previously generated pickle file. Set to False to regenerate the network assets.
        
        Returns:
            climada.Exposures: Transport network assets in Climada Exposures format.
            gpd.GeoDataFrame: Transport network edges assets.
            gpd.GeoDataFrame: Transport network nodes assets.
        """
        
        def _add_traffic_signals_to_edges(G_edges, G_nodes):
            """Add traffic signals to edges."""

            G_edges["traffic_signals"] = False

            for (u,v,key), row in G_edges.iterrows():
                if G_nodes.loc[u]["highway"] == "traffic_signals" or G_nodes.loc[v]["highway"] == "traffic_signals":
                    G_edges.loc[(u,v,key), "traffic_signals"] = True
                else:
                    G_edges.loc[(u,v,key), "traffic_signals"] = False # False if no traffic signals or unknown
            
            return G_edges
        
        def _add_impact_functions(G_edges):
            """Add impact functions to edges."""

            # Put all highway attributes in the same format (list)
            G_edges["highway"] = [highway if isinstance(highway, list) else [highway] for highway in G_edges["highway"]]

            # Add default impact function
            G_edges["impf_RainEvent"] = 7 # HZ
            G_edges["original_impf_RainEvent"] = 7 # HZ
            G_edges["road_type"] = 7 # HZ

            # Iterate over edges and add impact functionset
            for (u,v,key), row in G_edges.iterrows():
                motorways_and_trunks = ["motorway", "motorway_link", "motorway_junction", "trunk", "trunk_link"]
                other_roads = ["primary", "primary_link", 
                               "secondary", "secondary_link", 
                               "tertiary", "tertiary_link", 
                               "unclassified", "residential", "living_street", "service", "pedestrian", "bus_guideway", "escape", "raceway", "road", "cycleway", "construction", "bus_stop", "crossing", "mini_roundabout", "passing_place", "rest_area", "turning_circle", "traffic_island", "yes", "emergency_bay"]

                # Check if the edge is a motorway or trunk
                if any([highway in motorways_and_trunks for highway in row["highway"]]):
                    # Check if the edge has traffic signals
                    if row["traffic_signals"] == True:
                        G_edges.loc[(u,v,key), "impf_RainEvent"] = 1 # C1
                        G_edges.loc[(u,v,key), "original_impf_RainEvent"] = 1 # C1
                        G_edges.loc[(u,v,key), "road_type"] = 1 # C1
                   
                    # Check if the edge has no traffic signals
                    else:
                        G_edges.loc[(u,v,key), "impf_RainEvent"] = 3 # C3
                        G_edges.loc[(u,v,key), "original_impf_RainEvent"] = 3 # C3
                        G_edges.loc[(u,v,key), "road_type"] = 3 # C1

                # Check if the edge is another type of road
                elif any([highway in other_roads for highway in row["highway"]]):
                    G_edges.loc[(u,v,key), "impf_RainEvent"] = 5 # C5
                    G_edges.loc[(u,v,key), "original_impf_RainEvent"] = 5 # C5
                    G_edges.loc[(u,v,key), "road_type"] = 5 # C1

                # If unspecified, use the default impact function
                else:
                    pass
            
            return G_edges

        def _add_value_to_edges(
                G_edges: pd.DataFrame,
                euro_to_dkk: float=7.46,
                gdp_dk_2015: float=45500,
                gdp_dk_2023: float=52510,
                gdp_eu_2015: float=26760,
                value_highway_type: pd.DataFrame=pd.DataFrame({"highway": ["motorway", "trunk", "primary", "secondary", "tertiary", "other"], "value": [(35-3.5)/2 * 1e6, (7.5-2.5)/2 * 1e6, (3.0-1.0)/2 * 1e6, (1.5-0.5)/2 * 1e6, (.6-0.2)/2 * 1e6, (0.3-0.1)/2 * 1e6],}).set_index("highway", drop=True),
                factors_lanes: pd.DataFrame=pd.DataFrame({"highway": ["motorway", "trunk", "primary", "secondary", "tertiary", "other"],"1_lane": [.75, .75, .75, .75, .75, 1],"2_lane": [1., 1., 1., 1., 1., 1.25],"3_lane": [1.25, 1.25, 1.25, 1.25, 1.5, 1.5],"4_lane": [1.5, 1.5, 1.5, 1.5, 1.75, 1.75],"5_lane": [1.75, 1.75, 1.75, 1.75, 2., 2.],"6_lane": [2., 2., 2., 2., 2.25, 2.25]}).set_index("highway", drop=True),
                factor_signaling_motorway: float=1.22,
                factor_signaling_trunk: float=1.28,
                ):
            """
            Add value to edges. The value is calculated based on the length of the road and the type of road.
            
            Parameters:
            euro_to_dkk: 1 euro are equivalent to 7.46 dkk
            gdp_dk_2015: GDP per capita in Denmark in 2015, from https://ec.europa.eu/eurostat/databrowser/view/sdg_08_10/default/table?lang=en
            gdp_dk_2023: GDP per capita in Denmark in 2023, from https://ec.europa.eu/eurostat/databrowser/view/sdg_08_10/default/table?lang=en
            gdp_eu_2015: GDP per capita in EU28 in 2015, from https://ec.europa.eu/eurostat/databrowser/view/sdg_08_10/default/table?lang=en
            value_highway_type: Value per kilometer of road per type of road, from https://nhess.copernicus.org/articles/21/1011/2021/nhess-21-1011-2021-discussion.html
            factors_lanes: Factors for the number of lanes, from https://nhess.copernicus.org/articles/21/1011/2021/nhess-21-1011-2021-discussion.html
            factor_signaling_motorway: Factor for traffic signaling in motorways, from https://nhess.copernicus.org/articles/21/1011/2021/nhess-21-1011-2021-discussion.html
            factor_signaling_trunk: Factor for traffic signaling in trunks, from https://nhess.copernicus.org/articles/21/1011/2021/nhess-21-1011-2021-discussion.html
            """

            # Add default value to edges
            G_edges["value"] = 0.

            # Set the number of lanes
            G_edges["lanes"] = [lanes if isinstance(lanes, list) else [lanes] for lanes in G_edges["lanes"]]
            G_edges["lanes"] = G_edges["lanes"].apply(lambda x: max(x))

            # Iterate over edges and add value
            for (u,v,key), row in G_edges.iterrows():
                motorways = ["motorway", "motorway_link", "motorway_junction"]
                trunk = ["trunk", "trunk_link"]
                primary = ["primary", "primary_link"]
                secondary = ["secondary", "secondary_link"]
                tertiary = ["tertiary", "tertiary_link"]
                # other_roads = ["unclassified", "residential", "living_street", "service", "pedestrian", "bus_guideway", "escape", "raceway", "road", "cycleway", "construction", "bus_stop", "crossing", "mini_roundabout", "passing_place", "rest_area", "turning_circle", "traffic_island", "yes", "emergency_bay"]

                # Check if the road is a motorway, trunk, primary, secondary, terciary or other
                if any([highway in motorways for highway in row["highway"]]):
                    highway_type = "motorway"
                
                elif any([highway in trunk for highway in row["highway"]]):
                    highway_type = "trunk"

                elif any([highway in primary for highway in row["highway"]]):
                    highway_type = "primary"
                
                elif any([highway in secondary for highway in row["highway"]]):
                    highway_type = "secondary"

                elif any([highway in tertiary for highway in row["highway"]]):
                    highway_type = "tertiary"

                else:
                    highway_type = "other"

                # Get the length of the road
                length = row["length"] / 1e3 # convert to km

                # Get the number of lanes
                lanes = row["lanes"] if not pd.isna(row["lanes"]) else 2 # get number of lanes, if not specified, assume 2 lanes

                # Get the lane value factor
                factor_lane = factors_lanes.loc[highway_type, f"{lanes}_lane"]

                # Get the value per type of road
                value = value_highway_type.loc[highway_type, "value"] * length

                # Factor if lanes
                value = value * factor_lane
                
                # Factor if signaling
                if highway_type == "motorway":
                    value = value * factor_signaling_motorway
                elif highway_type == "trunk":
                    value = value * factor_signaling_trunk

                # Value in DK in 2023
                value = ( value / (gdp_dk_2015/gdp_dk_2023) / (gdp_eu_2015/gdp_dk_2015) ) * euro_to_dkk

                # Set the value
                G_edges.loc[(u,v,key), "value"] = value

            return G_edges

        def _retrieve_graph(transport_mode):
            """Retrieve transport network graph according to the transport mode."""

            mode_to_string = {
                transport.TransportMode.CAR: ("driving", "drive"),
                transport.TransportMode.BICYCLE: ("cycling", "bike"),
                transport.TransportMode.ON_FOOT: ("walking", "walk"),
            }

            G = ox.graph_from_polygon(self.case_study_limits, network_type=f"{mode_to_string[transport_mode][1]}", retain_all=False)
            
            # Add speed to graph
            G = transport.add_speed_to_graph(G, transport_mode)

            return G

        def _add_region_to_edges(G_edges):
            """Add region id to edges."""

            G_edges = gpd.sjoin(G_edges, self.taz[['zoneid', 'geometry']], how='inner', predicate='intersects')
            G_edges.rename(columns={'zoneid': 'region_id'}, inplace=True)
            G_edges['region_id'] = G_edges['region_id'].fillna(-1).astype(int)
            G_edges = G_edges[G_edges['region_id'] != -1]

            return G_edges

        def _add_region_to_nodes(G_nodes, G_edges):
            """Add region id to nodes."""

            unique_nodes = pd.unique(G_edges[['u', 'v']].values.ravel('K'))
            G_nodes = G_nodes[G_nodes.index.isin(unique_nodes)]
            nodes_within_taz = gpd.sjoin(G_nodes, self.taz[['zoneid', 'geometry']], how='inner', predicate='within').rename(columns={'zoneid': 'region_id'})
            G_nodes["region_id"] = nodes_within_taz["region_id"]
            G_nodes["region_id"] = G_nodes["region_id"].fillna(-1).astype(int)

            return G_nodes

        def _add_road_width_and_surface_area(G_edges, columns_to_impute=["lanes",]):
            """Add estimated road width and surface area to edges."""

            # Function to compute the median based on other highway categories
            def _impute_with_grouped_median(row, col):
                # Get all categories that apply to this row
                relevant_categories = [cat for cat in highway_cols if row[cat] == 1]
                
                # Filter DataFrame to include only rows with at least one matching category
                filtered_df = G_edges[G_edges[relevant_categories].sum(axis=1) > 0]

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    median = filtered_df[col].median()
                    
                    if np.isnan(median):
                        for i in range(len(relevant_categories)):           
                            # Iterate over all categories that apply to this row and return if find a median
                            filtered_df = G_edges[G_edges[[relevant_categories[i]]].sum(axis=1) > 0]
                            median = filtered_df[col].median()
                            
                            if np.isnan(median):
                                continue
                            
                            return filtered_df[col].median()
                        else:
                            # If no median found, return the global median
                            median = G_edges[col].median()
                            return median
                    else:
                        return median

            _width_per_lane_per_roadtype = {
                "motorway": 3.5,
                "motorway_link": 3.5,
                "trunk": 3.5,
                "trunk_link": 3.5,
                "busway": 3.25,
                "primary": 3.0,
                "primary_link": 3.0,
                "secondary": 2.75,
                "secondary_link": 2.75,
                "tertiary": 2.75,
                "tertiary_link": 2.75,
                "road": 2.75,
                "residential": 2.75,
                "living_street": 2.75,
                "service": 2.75,
                "cycleway": 2.0,
                "footway": 2.0,
                "pedestrian": 2.0,
                "path": 2.0,
                "track": 2.0,
                "steps": 2.0,
                "elevator": 2.0,
                "corridor": 2.0,
                "crossing": 2.0,
                "rest_area": 2.0,
                "traffic_island": 1.0,
                "unclassified": 3.0,
            }

            # Reset columns if any of the road categories exist
            G_edges.drop(columns=list(_width_per_lane_per_roadtype.keys()), errors="ignore", inplace=True)

            # Convert list-like entries into categorical indicators
            mlb = MultiLabelBinarizer()

            # Fill NaN with empty lists before transformation
            G_edges['highway'] = G_edges['highway'].apply(lambda x: x if isinstance(x, list) else [])

            # Create a one-hot encoded DataFrame
            highway_encoded = pd.DataFrame(mlb.fit_transform(G_edges['highway']), columns=mlb.classes_)
            highway_cols = mlb.classes_

            # Merge the one-hot encoded columns into the original DataFrame
            G_edges = pd.concat([G_edges, highway_encoded], axis=1).drop(columns=['highway'])         

            # Apply the grouped median imputation
            for col in columns_to_impute:
                G_edges[col] = G_edges.apply(lambda row: int(_impute_with_grouped_median(row, col)) if pd.isnull(row[col]) else row[col], axis=1)

            # Convert the lanes column to integer
            G_edges["lanes"] = G_edges["lanes"].astype(int)

            # Convert one-hot encoding back to list format
            G_edges['highway'] = G_edges[highway_cols].apply(lambda x: list(highway_cols[x.astype(bool)]), axis=1)

            # Drop the individual highway category columns
            G_edges.drop(columns=highway_cols, inplace=True)

            G_edges["number_of_ways"] = G_edges.apply(lambda row: 1 if row["oneway"] else 2, axis=1)
            G_edges["estimated_width"] = G_edges.apply(lambda row: row["lanes"] * _width_per_lane_per_roadtype[row["highway"][0]], axis=1)
            G_edges["surface_area"] = G_edges.apply(lambda row: row["length"] * row["estimated_width"], axis=1)

            return G_edges

        def _add_edge_type(G_edges, transport_mode):
            """Add road type to edges based on transport mode attributes."""

            mode_to_string = {
                transport.TransportMode.CAR: "private_car",
                transport.TransportMode.BICYCLE: "private_bicycle",
                transport.TransportMode.ON_FOOT: "private_walk",
            } 

            G_edges["edge_type"] = mode_to_string[transport_mode]

            return G_edges

        nodes_file = os.path.join(DATA_LOCATION_LOCAL, "network", f"{str(transport_mode)}_nodes_{self.case_study}.pkl")
        edges_file = os.path.join(DATA_LOCATION_LOCAL, "network", f"{str(transport_mode)}_edges_{self.case_study}.pkl")
        
        # Load nodes and edges from pickle files if they exist 
        if load_from_pickle and os.path.exists(nodes_file) and os.path.exists(edges_file):
            try:
                G_nodes = pickle.load(open(nodes_file, 'rb'))
                G_edges = pickle.load(open(edges_file, 'rb'))

            except FileNotFoundError:
                raise FileNotFoundError(f"Nodes and Edges pickle files not found. Need to create them beforehand.")

            # Create exposure object
            G_edges_exposure = Exposures(G_edges)

        elif transport_mode in [transport.TransportMode.ALL_TRANSIT_FOOT, transport.TransportMode.TRAIN_FOOT, transport.TransportMode.METRO_FOOT, transport.TransportMode.BUS_FOOT]:
            raise ValueError(f"Transport mode {transport_mode} is not supported for in-run creation. Please use a different transport mode or pre-compute it using the auxiliary scripts.")

        # Else, Create assets from scratch
        else:
            # Get network graph
            G = _retrieve_graph(transport_mode=transport_mode)

            # Add travel times to graph
            G = ox.add_edge_travel_times(G)

            # Get graph nodes and edges
            G_nodes, G_edges = ox.graph_to_gdfs(G, nodes=True, edges=True)
            geometry_4326 = G_nodes["geometry"]

            # Project to EPSG:25832
            G_edges = G_edges.to_crs(CRS_25832)
            G_nodes = G_nodes.to_crs(CRS_25832)
            G_nodes["geometry_4326"] = geometry_4326

            # Add traffic signals to edges if they exist i adjacent nodes
            G_edges = _add_traffic_signals_to_edges(G_edges, G_nodes)

            # Add impact function to edges
            G_edges = _add_impact_functions(G_edges)
            
            # Add value to edges
            G_edges = _add_value_to_edges(G_edges)
            
            # Add region id to edges
            G_edges = _add_region_to_edges(G_edges)

            # Add edge type to edges
            G_edges = _add_edge_type(G_edges, transport_mode)

            # Add other attributes
            G_edges['travel_time_baseline'] = G_edges['travel_time']
            G_edges['volume'] = 0.
            G_edges['capacity'] = 0.
            G_edges['water_depth_modifier'] = 0.
            G_edges["water_depth"] = 0.
            G_edges["effective_water_depth"] = 0.
            G_edges["water_volume"] = 0.
            G_edges["mdr"] = 0.

            # Reset the index
            G_edges = G_edges.reset_index()

            # Add region id to nodes
            G_nodes = _add_region_to_nodes(G_nodes, G_edges)

            # Add estimates of road width and road surface area
            G_edges = _add_road_width_and_surface_area(G_edges)
            #TODO this function is broken for IndreNordFredAma area and IndreNord
            
            # Create exposure object
            G_edges_exposure = Exposures(G_edges)

            # Save results to pickle file
            pickle.dump(G_nodes, open(nodes_file, 'wb'))
            pickle.dump(G_edges, open(edges_file, 'wb'))

        return G_edges_exposure, G_edges, G_nodes
        
    def disagregate_exposures(
            self: object,
            exposures: Exposures,
            hazard: Hazard,
            resolution: int=10,
            to_meters: bool=False):
        """
        Disaggregate exposures based on hazard geometry.

        Args:
            exposures (climada.Exposures): Exposures to disaggregate.
            hazard (climada.Hazard): Hazard geometry to use for disaggregation.
            resolution (int): Resolution of the disaggregation in meters.
            to_meters (bool): Whether to convert the resolution to meters.
        
        Returns:
            climada.Exposures: Disaggregated exposures.
        """
        
        # Disaggregate exposures
        exp_pnt = u_lp.exp_geom_to_pnt(
            exp=exposures, 
            res=resolution,
            to_meters=to_meters,
            disagg_met=u_lp.DisaggMethod.DIV,
            disagg_val=None
            )
        exp_pnt.assign_centroids(hazard)

        return exp_pnt

    def get_assets_exposures(
            self: object,
            hazard: Hazard,
            res: float=10,
            to_meters: bool=True,
            load_from_pickle: bool=True):
        """
        Get assets and exposures. We start by getting the transport network assets and then disaggregate them based on a predefined resolution.
        
        Args:
            hazard (climada.Hazard): Hazard to use for disaggregation.
            res (float): Resolution of the disaggregation in meters.
            to_meters (bool): Whether to convert the resolution to meters.
            load_from_pickle (bool): Whether to load the network assets from a previously generated pickle file. Set to False to regenerate the network assets.
        
        Returns:
            dict: Dictionary with assets and exposures. The available keys for one `transport_mode` are:
                - "{transport_mode}_network": Exposures for the transport mode's network.
                - "{transport_mode}_network_nodes": Nodes of the transport mode's network.
                - "{transport_mode}_network_edges": Edges of the transport mode's network.
                - "{transport_mode}_network_dis": Disaggregated exposures for transport mode's network.
        """
        
        # Initialize assets
        assets = {}

        # If to consider transport network assets
        if "network" in self.assets_types:

            # Get network assets for specified transport modes
            for mode in self.transport_modes:
                
                # Get network assets
                exposures, edges, nodes = self.get_network_assets(transport_mode=mode,
                                                                  load_from_pickle=load_from_pickle)

                # Disagregate exposures
                disagreggate_exposures = self.disagregate_exposures(exposures, hazard, res, to_meters)

                # Add to assets
                assets[str(mode) + "_network"] = exposures
                assets[str(mode) + "_network_nodes"] = nodes
                assets[str(mode) + "_network_edges"] = edges
                assets[str(mode) + "_network_dis"] = disagreggate_exposures

        assert len(assets) > 0, "No assets found."

        return assets

    # ==================================================================== #
    # CASE STUDY
    # ==================================================================== #
    def initialize_case_study_area_limits(
            self: object):
        """
        Define case study area limits from municipal limits based on :attr:`case_study_area`. It defines :attr:`case_study_area_limits` based on the area provided. 
        Data files are read from `DATA_DIRECTORY/03.kommunes/{area}/{filename}.shp`.
        
        Raises:
            ValueError: If the area is not defined or not available.
        """

        if self.case_study_area == "Copenhagen":
            # Read data on the municipality limits
            kommunes = gpd.read_file(os.path.join(DATA_LOCATION_LOCAL, "03.kommunes", self.case_study_area, "kommunes.shp")).to_crs('epsg:4326')

            return shp.ops.unary_union([kommunes.iloc[0].geometry, # Copenhagen
                                        kommunes.iloc[1].geometry] # Frederiksberg
                                        )

        elif self.case_study_area == "Esbjerg":
             # Read data on the municipality limits
            kommunes = gpd.read_file(os.path.join(DATA_LOCATION_LOCAL, "03.kommunes", self.case_study_area, "esbjerg-fano.shp")).to_crs('epsg:4326')

            return shp.ops.unary_union(kommunes.geometry)

        else:
            raise ValueError("Area not defined.")
        
    def initialize_case_study_limits(
            self: object):
        """
        Define case study limits from the included TAZ . It defines :attr:`case_study_limits` based on :attr:`taz`. 
        
        Raises:
            ValueError: If the taz is not defined or not available.
        """

        return self.taz.to_crs(CRS_4326).unary_union
        
    def initialize_city_zones(
            self: object):
        """
        Define city zones (traffic assignment zones). These are based on the GMM zones in Copenhagen.
        The zones are defined based on the :attr:`case_study` attribute. The available options are:
        
        - `Copenhagen`: Full Copenhagen area.
        - `IndreBy`: Inner city area.
        - `Small-IndreBy`: Smaller section of the inner city area.
        - `IndreNord`: Northern part of the inner city.
        - `IndreNordFredAma`: Northern part of the inner city with Frederiksberg and Amager.
        - `Esbjerg`: Esbjerg area.
        - `Fano`: Fanø area.
        - `Esbjerg-Fano`: Combined Esbjerg and Fanø area.

        Results are stored in :attr:`taz_zones_ids` attribute, which is a list of zone IDs.
        
        Raises:
            ValueError: If the city zones are not defined or not available.
        """
        
        # Filter the zones
        if self.case_study == "Copenhagen":
            taz_zones_ids = [103121, 147131, 102122, 102325, 102222, 102863, 102753, 102752, 102762, 102772, 
                             102731, 147242, 167011, 102651, 147111, 147232, 147223, 167031, 185122, 185121, 
                             185142, 185132, 159021, 159011, 102513, 102541, 102621, 102645, 102671, 147141, 
                             147121, 147213, 102422, 102433, 102342, 102221, 102224, 102142, 103111, 103131, 
                             102333, 157243, 103141, 103143, 185204, 157143, 103172, 103174, 103181, 103281, 
                             175044, 185143, 185145, 147122, 147151, 147152, 147233, 102653, 102552, 102183, 
                             102773, 102862, 102441, 102321, 102612, 103161, 147142, 103243, 147251, 147252, 
                             103142, 103144, 157142, 185124, 103231, 185172, 157144, 102413, 102511, 163013, 
                             175045, 175043, 175032, 175031, 175022, 175021, 167021, 167032, 103212, 103214, 
                             185144, 185141, 102551, 102522, 102741, 102722, 102821, 185131, 185123, 103253, 
                             103251, 103221, 103151, 102851, 102562, 102662, 102615, 102611, 102352, 102412, 
                             102311, 102711, 175011, 102761, 102841, 102831, 102725, 102732, 102171, 102121, 
                             102231, 102111, 102162, 103244, 103262, 103241, 103252, 103223, 103232, 102324, 
                             102811, 102151, 147112, 102141, 102223, 102455, 103211, 163011, 102131, 102172, 
                             102652, 103193, 147221, 102613, 157141, 103191, 103192, 102712, 102614, 102672, 
                             102665, 102663, 175041, 102644, 102323, 102322, 102411, 102343, 102421, 102423, 
                             102442, 102445, 147222, 147212, 102542, 102554, 102563, 102532, 102432, 102344, 
                             102341, 102444, 102443, 102452, 147161, 102543, 102623, 102634, 102633, 102641, 
                             147234, 102771, 185173, 185174, 167044, 102751, 102664, 102534, 102631, 102453, 
                             102351, 102152, 103182, 157244, 103282, 157232, 147224, 103112, 147133, 147231, 
                             102632, 167012, 102661, 147162, 102622, 102553, 102561, 102531, 102521, 102512, 
                             102312, 102642, 102643, 159013, 159012, 159031, 157241, 157242, 157231, 159056, 
                             159023, 159051, 103152, 103272, 147211, 185125, 102332, 102213, 102211, 102212, 
                             103173, 147132, 147241, 103162, 103271, 103292, 103291, 159053, 159052, 102724, 
                             102721, 102723, 102822, 102181, 102812, 102182, 102184, 147114, 147113, 157252, 
                             159041, 159032, 102871, 102451, 102431, 102434, 102533, 102331, 102336, 102414, 
                             102353, 103213, 103224, 103242, 103261, 103222, 103233, 159022, 163012, 102214, 
                             102161, 103132, 103133, 103171, 102334, 102335, 102454, 102852, 102337, 103114, 
                             103113]
        
        elif self.case_study == "IndreBy": 
            taz_zones_ids = [102122, 102222, 102221, 102224, 102142, 103131, 103141, 103143, 103142, 103144, 102171, 102121, 102231, 102111, 102162, 102151, 102141, 102223, 102131, 102172, 102351, 102152, 102213, 102211, 102212, 102214, 102161, 103132, 103133]
        
        elif self.case_study == "Small-IndreBy": 
            taz_zones_ids = [102222, 102223, 102221, 102212, 102231, 102213, 102151, 102141, 102121, 102224]

        elif self.case_study == "IndreNord":
            taz_zones_ids = [102122, 102325, 102222, 102422, 102433, 102342, 102221, 102224,
                             102142, 103131, 102333, 103141, 103143, 102183, 102441, 102321,
                             103142, 103144, 102413, 102352, 102412, 102311, 102171, 102121,
                             102231, 102111, 102162, 102324, 102151, 102141, 102223, 102455,
                             102131, 102172, 102323, 102322, 102411, 102343, 102421, 102423,
                             102442, 102445, 102432, 102344, 102341, 102444, 102443, 102452,
                             102453, 102351, 102152, 102332, 102213, 102211, 102212, # 102312
                             102181, 102182, 102184, 102451, 102431, 102434, 102331, 102336,
                             102414, 102353, 102214, 102161, 103132, 103133, 102334, 102335,
                             102454, 102337]
        
        elif self.case_study == "IndreNordFredAma":
            taz_zones_ids = [103121, 147131, 102122, 102325, 102222, 102731, 147242, 147111,
                             147232, 147223, 147141, 147121, 147213, 102422, 102433, 102342,
                             102221, 102224, 102142, 103111, 103131, 102333, 103141, 103143,
                             103172, 103174, 103181, 103281, 147122, 147151, 147152, 147233,
                             102183, 102441, 102321, 103161, 147142, 103243, 147251, 147252,
                             103142, 103144, 103231, 102413, 103212, 103214, 102741, 102722,
                             102821, 103253, 103251, 103221, 103151, 102851, 102352, 102412,
                             102311, 102711, 102841, 102831, 102725, 102732, 102171, 102121,
                             102231, 102111, 102162, 103244, 103262, 103241, 103252, 103223,
                             103232, 102324, 102811, 102151, 147112, 102141, 102223, 102455,
                             103211, 102131, 102172, 103193, 147221, 103191, 103192, 102712,
                             102323, 102322, 102411, 102343, 102421, 102423, 102442, 102445,
                             147222, 147212, 102432, 102344, 102341, 102444, 102443, 102452,
                             147161, 147234, 102453, 102351, 102152, 103182, 103282, 147224,
                             103112, 147133, 147231, 147162, 103152, 103272, 147211, 102332,
                             102213, 102211, 102212, 103173, 147132, 147241, 103162, 103271,
                             103292, 103291, 102724, 102721, 102723, 102822, 102181, 102812,
                             102182, 102184, 147114, 147113, 102871, 102451, 102431, 102434,
                             102331, 102336, 102414, 102353, 103213, 103224, 103242, 103261,
                             103222, 103233, 102214, 102161, 103132, 103133, 103171, 102334,
                             102335, 102454, 102852, 102337]
        
        elif self.case_study == "Esbjerg": 
            taz_zones_ids = [561133, 561132, 561134, 561131, 561122, 561123, 561124, 561125,
                             561121, 561143, 561141, 561144, 561145, 561142, 561113, 561115,
                             561112, 561114, 561117, 561116, 561111]
            
        elif self.case_study == "Fano":
            self.taz_zones_ids = [563004, 563003, 563002, 563001]

        elif self.case_study == "EsbjergFano": 
            taz_zones_ids = [561133, 561132, 561134, 561131, 561122, 561123, 561124, 561125,
                             561121, 561143, 561141, 561144, 561145, 561142, 561113, 561115,
                             561112, 561114, 561117, 561116, 561111, 563004, 563003, 563002, 
                             563001]

        else:
            raise ValueError("City zones not defined.")
        
        assert len(taz_zones_ids) > 0, "No zone IDs defined."

        return taz_zones_ids

    def initialize_taz(
            self: object):
        """
        Initialize Traffic Assignment Zones (TAZ). 
        It reads the TAZ data from the ``02.GMM/GMM_TAZ.gdb`` file and filters it based on the area limits defined in :attr:`case_study_area_limits` and zone ids defined in :attr:`taz_zones_ids`.

        Returns:
            gpd.GeoDataFrame: GeoDataFrame with TAZ data filtered by area limits and TAZ IDs.
        """

        # Read TAZ data
        taz_file = os.path.join(DATA_LOCATION_LOCAL, "02.GMM", "GMM_TAZ.gdb")
        gdf = gpd.read_file(taz_file, layer=fiona.listlayers(taz_file)[0]).to_crs(CRS_4326)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            taz = gdf[gdf.within(self.case_study_area_limits.buffer(0.02))].to_crs(CRS_25832)
        
        # Compute TAZ centroids
        taz['centroid'] = taz.apply(lambda row: (row['geometry'].centroid.x, row['geometry'].centroid.y), axis=1)
        taz['centroid_4326'] = taz.to_crs(CRS_4326).apply(lambda row: (row['geometry'].centroid.x, row['geometry'].centroid.y), axis=1)

        # List of IDs to filter
        if self.taz_zones_ids is not None:
            taz = taz[taz['zoneid'].isin(self.taz_zones_ids)]
    
        assert len(taz) > 0, "No TAZ defined."

        # Make sure taz order matches the taz_zones_ids order
        taz['zoneid_neworder'] = pd.Categorical(taz['zoneid'], categories=self.taz_zones_ids, ordered=True)
        taz = taz.sort_values('zoneid_neworder').drop(columns=["zoneid_neworder"]) #.reset_index(drop=True)

        return taz

    def initialize_case_study(
            self: object,
            experiment_location: ExperimentLocation):
        """
        Initialize the case study area by defining the area limits, city zones IDs, and TAZ.
        It sets the attributes :attr:`case_study`, :attr:`case_study_area`, :attr:`case_study_area_limits`, :attr:`case_study_limits`, :attr:`taz_zones_ids`, and :attr:`taz`.

        Args:
            case_study (CaseStudy): Case study to initialize. It should be an instance of :class:`CaseStudy`.
        """

        # Set case study area and case study
        assert experiment_location in list(ExperimentLocation), f"Case study {experiment_location} not defined. Available case studies: {list(ExperimentLocation)}."
        
        # Set case study area and case study
        self.experiment_location = experiment_location
        
        # Initialize case study area limits
        self.case_study_area_limits = self.initialize_case_study_area_limits()
        
        # Initialize city zones IDs
        self.taz_zones_ids = self.initialize_city_zones()

        # Initialize TAZ (Traffic Assignment Zones)
        self.taz = self.initialize_taz()

        # Initialize case study limits now that we know the TAZ
        self.case_study_limits = self.initialize_case_study_limits()

    # ==================================================================== #
    # HAZARDS
    # ==================================================================== #
    def initialize_events(
            self: object,
            event_types: list,
            event_properties: dict) -> events.Event:
        """
        Initialize events based on the event types provided.
        
        Args:
            event_types (list): List of event types to initialize.
            event_properties (dict): Dictionary of properties for the events.

        Returns:
            events.Event: Initialized event model based on the event types and properties.
            
        Raises:
            ValueError: If the event type is not supported.
        """
        assert 0 < len(event_types) < 2, "Only one type of event allowed currently."

        # Initialize events
        if events.EventType.RAINFALL in event_types:
            model_events = events.RainfallEvent(
                episode_length=self.max_time_steps, 
                periods_per_timestep=self.periods_per_time_step,
                case_study_area=self.case_study_area,
                case_study=self.case_study,
                properties=event_properties,
            )

            # Run one sample to initialize events
            model_events.sample(year=0, period=0)

        elif events.EventType.STORM_SURGE in event_types:
            model_events = events.StormsurgeEvent(
                episode_length=self.max_time_steps, 
                periods_per_timestep=self.periods_per_time_step,
                case_study_area=self.case_study_area,
                case_study=self.case_study,
                properties=event_properties,
            )

            # Run one sample to initialize events
            model_events.sample(year=0, period=0, hazard_load_barrier=0)


        else:
            raise ValueError(f"Event type {event_types} not supported yet. Only RainfallEvent and StormsurgeEvent are supported currently.")

        return model_events

    # ==================================================================== #
    # IMPACT FUNCTIONS
    # ==================================================================== #
    def define_impact_functions(
            self: object,
        ):
        """
        Define impact functions.
        
        .. attention::
            THIS IS A TEMPORARY DOCUMENTATION AND FUNCTION WILL BE MOVED TO A NEW MODULE SOON.
        """
        
        funcs = [] # placeholder for impact functions

        # Impact functions from "Flood risk assessment of the European road network"
        # Available on: https://nhess.copernicus.org/articles/21/1011/2021/nhess-21-1011-2021-discussion.html
        # We assume low flow all the time since it is a rain event, so we consider the C1, C3, C5 and HZ impact functions only
        # C1
        A = np.array([[0.0, 0.000],
                      [0.5, 0.010],
                      [1.0, 0.030],
                      [1.5, 0.075],
                      [2.0, 0.100],
                      [6.0, 0.200],
                      [10.0, 0.30]],)

        intensity_unit = "m"
        haz_type="RainEvent"
        id = 1
        name = "RainEvent Damage Function C1"
        intensity = A[:, 0]
        mdd = A[:, 1]
        paa = np.full(7, 1)

        C1 = ImpactFunc(
            id=id,                         # ID of the impact function
            name=name,                     # Name of the impact function
            intensity_unit=intensity_unit, # Intensity unit
            haz_type=haz_type,             # Hazard type
            intensity=intensity,           # Intensity values      
            mdd=mdd,                       # Mean damage (impact) degree
            paa=paa,                       # Percentage of affected assets
        )
        funcs.append(C1)

        # C3
        A = np.array([[0.0, 0.000],
                      [0.5, 0.002],
                      [1.0, 0.004],
                      [1.5, 0.025],
                      [2.0, 0.030],
                      [6.0, 0.040],
                      [10.0, 0.050]],)

        intensity_unit = "m"
        haz_type="RainEvent"
        id = 3
        name = "RainEvent Damage Function C3"
        intensity = A[:, 0]
        mdd = A[:, 1]
        paa = np.full(7, 1)

        C3 = ImpactFunc(
            id=id,                         # ID of the impact function
            name=name,                     # Name of the impact function
            intensity_unit=intensity_unit, # Intensity unit
            haz_type=haz_type,             # Hazard type
            intensity=intensity,           # Intensity values      
            mdd=mdd,                       # Mean damage (impact) degree
            paa=paa,                       # Percentage of affected assets
        )
        funcs.append(C3)

        # C5
        A = np.array([[0.0, 0.000],
                      [0.5, 0.015],
                      [1.0, 0.025],
                      [2.0, 0.035],
                      [6.0, 0.050],
                      [10.0, 0.065]],)

        intensity_unit = "m"
        haz_type="RainEvent"
        id = 5
        name = "RainEvent Damage Function C5"
        intensity = A[:, 0]
        mdd = A[:, 1]
        paa = np.full(6, 1)

        C5 = ImpactFunc(
            id=id,                         # ID of the impact function
            name=name,                     # Name of the impact function
            intensity_unit=intensity_unit, # Intensity unit
            haz_type=haz_type,             # Hazard type
            intensity=intensity,           # Intensity values      
            mdd=mdd,                       # Mean damage (impact) degree
            paa=paa,                       # Percentage of affected assets
        )
        funcs.append(C5)

        # HZ
        A = np.array([[0.0, 0.00],
                      [0.5, 0.25],
                      [1.0, 0.42],
                      [1.5, 0.55],
                      [2.0, 0.65],
                      [3.0, 0.80],
                      [4.0, 0.90],
                      [5.0, 1.00],
                      [6.0, 1.00],
                      [10.0, 1.00]],)

        intensity_unit = "m"
        haz_type="RainEvent"
        id = 7
        name = "RainEvent Damage Function HZ"
        intensity = A[:, 0]
        mdd = A[:, 1]
        paa = np.full(10, 1)

        HZ = ImpactFunc(
            id=id,                         # ID of the impact function
            name=name,                     # Name of the impact function
            intensity_unit=intensity_unit, # Intensity unit
            haz_type=haz_type,             # Hazard type
            intensity=intensity,           # Intensity values      
            mdd=mdd,                       # Mean damage (impact) degree
            paa=paa,                       # Percentage of affected assets
        )
        funcs.append(HZ)


        # Default_99
        A = np.array([[0.0, 0.00],
                      [10.0, 1.00]],)
        intensity_unit = "m"
        haz_type="RainEvent"
        id = 99
        name = "RainEvent Damage Function: Default/Unknown"
        intensity = A[:, 0]
        mdd = A[:, 1]
        paa = np.full(2, 1)

        Default_99 = ImpactFunc(
            id=id,                         # ID of the impact function
            name=name,                     # Name of the impact function
            intensity_unit=intensity_unit, # Intensity unit
            haz_type=haz_type,             # Hazard type
            intensity=intensity,           # Intensity values      
            mdd=mdd,                       # Mean damage (impact) degree
            paa=paa,                       # Percentage of affected assets
        )
        funcs.append(Default_99)

        # Combine all functions
        impact_function_set = ImpactFuncSet(funcs)
        impact_function_set.check()

        return impact_function_set

    # ==================================================================== #
    # Impacts
    # ==================================================================== #
    def update_water_depths(
            self: object,
            haz: Hazard,
            disagregated_exp: Exposures,
            exp: Exposures=None):
        """
        This function is used to update the water depth over the lines (exposures) given a hazard event.
        For the Exposures dataframe, the water depth is aggregated from the disagregated exposures.
        Disagregated Exposures and Exposures dataframes must have a column `water_depth` to hold the new/updated water depths.
        Water volume is also updated in the Exposures dataframe based on the new water depth.
        This function is used to update the water depth over the lines (exposures) given a hazard event.
        
        Args:
            disagregated_exp (Exposures): Disagregated exposures (lines).
            haz (Hazard): Hazard event.
            exp (Exposures, optional): Original exposures. Defaults to None.
            disagregated_only (bool, optional): If True, only update disagregated exposures. Defaults to False.

        Returns:
            (climada.Exposures, climada.Exposures): Updated Disagregated Exposures and Aggregated Exposures with new/updated water depths.
        """
        
        # Update Disagregated exposures
        # get depth from hazard at each line segment centroid
        # if matrix is in CSR format, slicing taking longer. so better to work in CSC format
        if isinstance(haz.intensity, scipy.sparse.csc_matrix):
            disagregated_exp.gdf["water_depth"] = haz.intensity[:, disagregated_exp.gdf["centr_RainEvent"].values].toarray().flatten()
        
        elif isinstance(haz.intensity, scipy.sparse.csr_matrix):
            disagregated_exp.gdf["water_depth"] = haz.intensity.tocsc()[:, disagregated_exp.gdf["centr_RainEvent"].values].toarray().flatten()

        # Update Aggregated Exposures
        # Aggregate water depth from disagregated exposures to original exposure geometry
        exp.gdf["water_depth"] = disagregated_exp.gdf["water_depth"].groupby(level=0).agg(["max"]).values.flatten()

        # Update water volume
        exp.gdf["water_volume"] = exp.gdf["water_depth"] * exp.gdf["surface_area"]

        return disagregated_exp, exp

    def retrieve_new_water_depths(
            self: object):
        """
        Retrieve new water depths from the exposures.
        This function retrieves the water depths from the exposures for each transport mode and returns them in a dictionary format.
        The keys of the dictionary are the transport modes and the values are the water depths as numpy arrays.

        Returns:
            dict: Dictionary with transport modes as keys and water depths as values.
        
        """
        
        new_water_depths = {}
        for transport_mode in self.transport_modes:
            new_water_depths[str(transport_mode)] = self.exposures[str(transport_mode) + "_network"].gdf.water_depth.to_numpy()

        return new_water_depths

    def update_mdr(
            self: object,
            network: Exposures):
        """
        Update Mean Damage Ratio (MDR) over lines (exposures). 
        Exposures must have a column `effective_water_depth` and `impf_RainEvent` to hold the water depth and impact function name respectively and :attr:`impact_functions` must be defined.
        
        Args:
            network (climada.Exposures): Network of lines (agreggated exposures) to update with Mean Damage Ratio (MDR). Must contain columns `effective_water_depth` and `impf_RainEvent`.
        """

        if "effective_water_depth" not in network.gdf.columns or "impf_RainEvent" not in network.gdf.columns or self.impact_functions is None:
            raise ValueError("Effective water depth not available in network asset. Cannot compute MDR.")
        
        # Get depth from hazard at each line segment centroid
        for imp_f_name in network.gdf["impf_RainEvent"].unique():
            # Get impact function
            imp_f = self.impact_functions.get_func("RainEvent", imp_f_name)
            assert imp_f != [], "Impact function not found."
            
            # Get intensity and mdd of impact function
            intensity = imp_f.intensity
            mdd = imp_f.mdd

            # Interpolate mdr based on water depth and imapct function intesity/mdd
            network.gdf.loc[network.gdf["impf_RainEvent"] == imp_f_name, "mdr"] = np.interp(
                network.gdf.loc[network.gdf["impf_RainEvent"] == imp_f_name, "effective_water_depth"],
                intensity,
                mdd
            )
        
        return

    # ==================================================================== #
    # ACTIONS/POLICIES
    # ==================================================================== #    
    def action_masks(
            self):
        """
        Get action masks. Available actions are those that are not currently active in the world.
        
        Returns:
            np.ndarray: A 2D array where rows correspond to zones and columns to action types.
                        1 indicates an available action, 0 indicates an action that is currently active.
        """
        return self.action_set.get_valid_action_mask(self.active_actions)
    
    # ==================================================================== #
    # REWARD
    # ==================================================================== #
    def initialize_reward(
            self: object,
            reward_components: list[reward.RewardComponent],
            max_time_steps: int,
            periods_per_time_step: int):
        """
        Initialize the reward model. It creates a :class:`maat.reward.RewardModel` class to define the reward components and their parameters based on 
        the componenets defined in the :attr:`reward_components` attribute, the number of time steps defined in :attr:`max_time_steps`, and the number of 
        periods in :attr:`periods_per_time_step`.

        .. seealso::

            :class:`maat.reward.RewardModel` for more details on the reward model and its components.

        """
        
        return reward.RewardModel(reward_components, max_time_steps, periods_per_time_step)

    # ==================================================================== #
    # OBSERVATION/STATE
    # ==================================================================== #
    def _get_obs(
            self):
        """
        Get observation for the reinforcement learning agent.
        """
        # TODO - Include FGT gravity and FGT cumulative here!

        year = np.array([self.observation_year])
        rain = np.array([self.model_events.intensity])

        num_regions = len(self.taz_zones_ids)
        num_actions = len(self.action_set.types)-1

        # Setup arrays
        zone_water_depth = {}
        zone_modifier = {}
        indirect_travel_delays = {}
        indirect_notravel = {}
        direct_damage_infrastructure = {}
        quality_of_life = {}
        fgt_gravity = {}
        fgt_cumulative = {}

        for transport_mode in self.transport_modes:
            zone_water_depth[str(transport_mode)] = np.zeros(num_regions)
            zone_modifier[str(transport_mode)] = np.zeros((num_regions, num_actions))

            if reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.model_reward.components_names:
                indirect_travel_delays[str(transport_mode)] = self.model_impacts_transport.indirect_damage_delays_mode[str(transport_mode)]
            if reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.model_reward.components_names:
                indirect_notravel[str(transport_mode)] = self.model_impacts_transport.indirect_damage_notravel_mode[str(transport_mode)]
            if reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.model_reward.components_names:
                direct_damage_infrastructure[str(transport_mode)] = self.model_impacts_transport.direct_damage_infrastructure_mode[str(transport_mode)]

        # Get action direct and maintenance costs
        period = 0
        direct_action_cost = self.impacts["actions_direct_cost"][period, :]
        maintenance_cost = self.impacts["actions_maintenance_cost"][period, :]
        
        region_idx = {rid: i for i, rid in enumerate(self.taz_zones_ids)} # dict

        for mode in self.transport_modes:
            edges = self.model_transp.transport_network[str(mode)].es
            reg_ids = np.asarray(edges["region_id"])
            eff_wd = np.asarray(edges["effective_water_depth"])
            reg_ids_compact = np.vectorize(region_idx.get)(reg_ids)

            zone_water_depth[str(mode)] = np.bincount(reg_ids_compact,
                                                      weights=eff_wd,
                                                      minlength=num_regions)
        
            # ---- iterate over the *actions*, not over zones ----
            for col, act_id in enumerate(self.action_set.types[1:], start=0):
                vals  = np.asarray(edges[f"water_depth_modifier_action_{act_id}"])
                zone_modifier[str(mode)][:, col] = np.bincount(reg_ids_compact,
                                                               weights=vals,
                                                               minlength=num_regions)
        
        obs = (year, rain) #2
        # Add zone water depth
        for transport_mode in self.transport_modes:
            obs = obs + (zone_water_depth[str(transport_mode)],) #3s
        if reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.model_reward.components_names:
            # Add travel delays
            for transport_mode in self.transport_modes:
                obs = obs + (indirect_travel_delays[str(transport_mode)],) #3
        if reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.model_reward.components_names:
            # Add no travel
            for transport_mode in self.transport_modes:
                obs = obs + (indirect_notravel[str(transport_mode)],) #3
        if reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.model_reward.components_names:
            # Add direct damage infrastructure
            for transport_mode in self.transport_modes:
                obs = obs + (direct_damage_infrastructure[str(transport_mode)],) #3 
        if reward.RewardComponentName.WellbeingQualityOfLife.value in self.model_reward.components_names:
            # Add quality of life impacts
            for transport_mode in self.transport_modes:
                quality_of_life[str(transport_mode)] = self.taz[f"qol_index_{str(transport_mode)}"]
                obs = obs + (quality_of_life[str(transport_mode)],)
        if reward.RewardComponentName.WellbeingFGTGravity.value in self.model_reward.components_names:
            for transport_mode in self.transport_modes:
                fgt_gravity[str(transport_mode)] = self.taz[f"wellbeing_FGT_gravity_{str(transport_mode)}"]
                obs = obs + (fgt_gravity[str(transport_mode)],)
        if reward.RewardComponentName.WellbeingFGTCumulative.value in self.model_reward.components_names:
            for transport_mode in self.transport_modes:
                fgt_cumulative[str(transport_mode)] = self.taz[f"wellbeing_FGT_cumulative_{str(transport_mode)}"]
                obs = obs + (fgt_cumulative[str(transport_mode)],)
        if reward.RewardComponentName.ActionsDirectCost.value in self.model_reward.components_names:
            # Add action costs
            obs = obs + (direct_action_cost, maintenance_cost) #1 + 1
        # Add zone modifiers
        for transport_mode in self.transport_modes:
            obs = obs + (zone_modifier[str(transport_mode)].flatten(),) #7
        
        obs = np.concatenate(obs, axis=0, dtype=np.float32)
        
        return obs
    
    def _get_info(
            self):
        """
        Get extra information for debugging and analysis.
        """

        self.info['extra_info'] = 'This can be anything useful for analysis or debugging'
        self.info['model_events'] = self.model_events
        self.info['exposures'] = self.exposures
        self.info['impact_functions'] = self.impact_functions
        self.info['model_reward'] = self.model_reward
        self.info['year'] = self.observation_year
        self.info['rain'] = self.model_events.intensity
        self.info['impacts'] = self.impacts
        self.info['transport_network'] = self.model_transp.transport_network
        self.info['action_taken'] = self.action_taken

        return {}

    # ==================================================================== #
    # STEP
    # ==================================================================== #
    def step_transport_model(
            self: object):
        """
        Perform a step in the transport model.
        """
        
        # remove percentage if it already exists from previous iteration
        for transport_mode in self.transport_modes: 
            # Aggregate mean water depth to zones
            self.taz[str(transport_mode) + "_water_depth"] = self.taz.merge(self.exposures[str(transport_mode) + "_network"].gdf.groupby('region_id')['water_depth'].mean(), 
                                                                            left_on='zoneid', right_on="region_id", how='left')["water_depth"].values

        self.model_transp.taz = self.taz

        # Run the transport model step
        self.model_transp.step(self.retrieve_new_water_depths())

        # update effective water depth on assets
        for transport_mode in self.transport_modes:
            if self.transport_network_type == transport.TransportNetworkType.SIMPLIFIED:
                self.exposures[str(transport_mode) + "_network"].gdf["effective_water_depth"] = self.model_transp.transport_network.vs["effective_water_depth"]
            
            elif self.transport_network_type == transport.TransportNetworkType.FULL:
                self.exposures[str(transport_mode) + "_network"].gdf["effective_water_depth"] = self.model_transp.transport_network[str(transport_mode)].es["effective_water_depth"]

        # update mean damage ratio given effective water depths
        for transport_mode in self.transport_modes:
            self.update_mdr(self.exposures[str(transport_mode) + "_network"])

        return
    
    def step_transport_surrogate_model(
            self: object,
    ):
        """
        Perform a step in the transport surrogate model.
        This is a placeholder function for future implementation of a surrogate model for transport.
        """

        def _prepare_input_data():
            """
            Prepare input data for the surrogate model.
            """
            ## Get latest observation state
            gp_observation = self._get_obs()
            gp_observation = gp_observation.reshape(1, -1)

            # Split observation
            x_data, y_data, x_col_map, y_col_map = split_data(gp_observation, self.col_map)

            # Scale observation
            x_data_scaled, y_data_scaled = scale_data(x_data, y_data, self.x_scaler, self.y_scaler)
            data_travel, data_cancel, data_infra = process_data(x_data_scaled, y_data_scaled, x_col_map, y_col_map, self.feature_names)

            return data_travel, data_cancel, data_infra

        # Get the new water depths
        new_water_depths = self.retrieve_new_water_depths()

        # Manually set the water depth and effective water depth in the transport model from new water depths
        self.model_transp.set_water_depth(new_water_depths)

        # Prepare input data for the surrogate model
        data_travel, data_cancel, data_infra = _prepare_input_data()

        # Run inference on the surrogate model
        predictions, variances = self.gp_surrogate.predict(data_travel, data_cancel, data_infra)
        
        # Get overall variance of the predictions
        variance_gp = np.sum(variances)
        
        # If variance of prediction is above a threshold, we will not use the surrogate model and instead run the transport model
        if variance_gp > self.surrogate_variance_threshold:
            raise SurrogateGPHighVariance()
            
        # Else, we will use the surrogate model to compute the impacts
        # # Unpack the predictions
        travel_preds, cancel_preds, infra_preds = predictions

        # Unscale predictions. To do this we need to put them in the same format as when they were scaled.
        # This means we need to concatenate the predictions and then unscale them and then make them into a one dimensional (261) vector
        predictions_unscaled = np.concatenate((travel_preds, cancel_preds, infra_preds), axis=1)
        predictions_unscaled = self.y_scaler.inverse_transform(predictions_unscaled)

        # Split predictions back into their original format
        travel_preds_unscaled = predictions_unscaled[0, :87]
        cancel_preds_unscaled = predictions_unscaled[0, 87:174]
        infra_preds_unscaled = predictions_unscaled[0, 174:]


        predictions_formatted = {"CAR":{"indirect_damage_delays": travel_preds_unscaled[:29], "indirect_damage_notravel": cancel_preds_unscaled[:29], "direct_damage_infrastructure": infra_preds_unscaled[:29]},
                                "BICYCLE":{"indirect_damage_delays": travel_preds_unscaled[29:58], "indirect_damage_notravel": cancel_preds_unscaled[29:58], "direct_damage_infrastructure": infra_preds_unscaled[29:58]},
                                "ON_FOOT":{"indirect_damage_delays": travel_preds_unscaled[58:], "indirect_damage_notravel": cancel_preds_unscaled[58:], "direct_damage_infrastructure": infra_preds_unscaled[58:]}}
                    
        self.model_impacts_transport.compute_impacts_from_predictions(predictions_formatted)
        
    def step_process_actions(
            self: object,
            actions_to_apply: list[int] | int):
        """
        Process actions in the world. Depending if the actions are a list or a single action, it applies the actions to the world.
        
        Args:
            actions (list[int] | int): List of action IDs or a single action ID to process.
        """

        def _step_process_actions_multiple(
                actions_to_apply: list[int]):
            """
            Process multiple actions in the world. It applies each action to the world.
            
            Args:
                actions_to_apply list[int]: List of action to process.
            """

            def _apply_action(
                    id: int,
                    type: int):
                """
                Apply an action (adaptation measure).
                
                Args:
                    id (int): Zone ID where the action is applied.
                    type (int): Action type to be applied.

                Returns:
                    action (maat.actions.Action): The action that was applied.
                """

                # Retrieve action given zone and action type
                action = self.action_set.get_action_by_scope_type_id(actions.ActionScope.ZONE.value, type, id)
                # action = self.action_set.get_action_by_zone_and_type(zone_id, action_type)

                # Apply it (if action was inactive it will implement it, otherwise it will update it)
                action.apply(
                    transport_network_type=self.transport_network_type,
                    transport_networks=self.model_transp.transport_network
                    )
                
                return action

            # If first period within time step, apply an action
            if self.period == 0:
                act = []
                for zone_id, type in enumerate(actions_to_apply):
                    act.append(_apply_action(zone_id, type))
                
                # Update the current active actions
                for a in self.active_actions: 
                    a.apply(
                        transport_network_type=self.transport_network_type,
                        transport_networks=self.model_transp.transport_network
                    )
                
                if any([action in self.active_actions for action in act]):
                    raise ValueError("Action already active.")
                
                # Update the active actions list
                act = list(act) + self.active_actions
                for action in act:
                    # If action is still active
                    if action.active:
                        # If action was just applied now:
                        if action.years_left == action.lifetime:
                            # Add action to list of active actions
                            self.active_actions.append(action)
        
                            # Total cost of action during a period
                            self.impacts["actions_direct_cost"][self.period, :] += action.direct_costs_per_zone
                            self.impacts["actions_maintenance_cost"][self.period, :] += action.maintenance_costs_per_zone

                        # Action was implemented before, so only maintenance cost is added
                        else: 
                            self.impacts["actions_maintenance_cost"][self.period, :] += action.maintenance_costs_per_zone
            else:
                self.impacts["actions_direct_cost"][self.period, :] = np.zeros(self.taz.shape[0])
                self.impacts["actions_maintenance_cost"][self.period, :] =np.zeros(self.taz.shape[0])

            return {}

        def _step_process_actions_single(
                action: int):
            """
            Process multiple actions in the world. It applies each action to the world.
            
            Args:
                actions (int): Action to process.
            """
            # TODO these checks should be removed at some point, but for now we keep them to ensure the single action step is only used for StormsurgeEvent
            # and for the Esbjerg, Fano and EsbjergFano case studies
            if self.case_study not in ["Esbjerg", "Fano", "EsbjergFano"]:
                raise ValueError("Single action step is only supported for Esbjerg, Fano and EsbjergFano case studies.")

            if not isinstance(self.model_events, events.StormsurgeEvent):
                raise ValueError("Single action step is only supported for StormsurgeEvent. Use step_multiple_actions for RainfallEvent.")

            action_result_params = {}

            # If first period within time step, apply an action
            if self.period == 0:
                # Retrieve action given its index
                action = self.action_set.get_action_by_index(action)

                # Apply it (if action was inactive it will implement it, otherwise it will update it)
                action_result_params = {**action_result_params, **action.apply(self.action_set.actions, self.active_actions)}
                
                if "remove_action_from_active_actions" in action_result_params:
                    # Remove action from active actions
                    self.active_actions = [a for a in self.active_actions if a.descriptor != action_result_params["remove_action_from_active_actions"].descriptor]

                # Update the currently active actions
                for active_action in self.active_actions: 
                    action_result_params = {**action_result_params, **active_action.apply(self.action_set.actions)}

                # Update the active actions list
                act = [action] + self.active_actions
                for action in act:
                    # If action is still active
                    if action.active:
                        # If action was just applied now:
                        if action.years_left == action.lifetime:
                            # Add action to list of active actions
                            self.active_actions.append(action)
        
                            # Total cost of action during a period
                            self.impacts["actions_direct_cost"][self.period, :] += action.direct_costs_per_zone
                            self.impacts["actions_maintenance_cost"][self.period, :] += action.maintenance_costs_per_zone

                        # Action was implemented before, so only maintenance cost is added
                        else: 
                            self.impacts["actions_maintenance_cost"][self.period, :] += action.maintenance_costs_per_zone
            else:
                self.impacts["actions_direct_cost"][self.period, :] = np.zeros(self.taz.shape[0])
                self.impacts["actions_maintenance_cost"][self.period, :] =np.zeros(self.taz.shape[0])

            return action_result_params

        # Check if actions is a single action or a list of actions. If it is a single action, it will be applied to the whole environment.
        if isinstance(actions_to_apply, int) or isinstance(actions_to_apply, np.int64):
            return _step_process_actions_single(actions_to_apply)
        
        # If actions is a list, it means multiple actions are applied in the environment, each one per zone.
        elif isinstance(actions_to_apply, list) or isinstance(actions_to_apply, np.ndarray):
            return  _step_process_actions_multiple(actions_to_apply)

        else:
            raise ValueError("Actions must be an integer or a list of integers representing action types.")

    def step(
            self: object,
            actions_to_apply: int | list[int]) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Perform a step in the environment.
        
        Args:
            actions_to_apply (int | list[int]): Action or List of actions to be applied in the environment.
                            
        Returns:
            tuple: A tuple containing:
                - observation (np.ndarray): The current observation of the environment.
                - reward (float): The reward for the current step.
                - done (bool): Whether the episode is done.
                - truncated (bool): Whether the episode is truncated (i.e., ended earlier than expected).
                - info (dict): Additional information for debugging and analysis.
        """
        
        # set defaults
        done = False      # placeholder for done flag
        truncated = False # placeholder for truncated flag
        reward = 0        # placeholder for reward
        info = {}         # placeholder for debugging information

        # Reset impacts per period
        self.impacts = {}
        self.impacts["actions_direct_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["actions_maintenance_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        
        if self.transport_include_routing:
            self.impacts["transport_direct_infrastructure"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
            self.impacts["transport_indirect_notravel"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
            self.impacts["transport_indirect_delays"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        
        if self.WellbeingFGTGravityIsReward:
            self.impacts["wellbeing_FGT_gravity"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        if self.WellbeingFGTCumulativeIsReward:
            self.impacts["wellbeing_FGT_cumulative"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        if self.WellbeingQualityOfLifeIsReward:
            self.impacts["wellbeing_quality_of_life"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
    
        # Reset period variables
        self.period = 0
        # Run the environment for a period within a year
        for period in range(self.periods_per_time_step):
            self.period = period

            # =================================================================== #
            # ACTIONS
            # =================================================================== #
            action_result_params = self.step_process_actions(actions_to_apply)

            # =================================================================== #
            # HAZARD
            # =================================================================== #
            # sample a rain event (hazard)
            self.model_events.sample(year=self.observation_year, period=self.period, **action_result_params)

            # update water depths given new hazard
            for transport_mode in self.transport_modes:
                self.exposures[str(transport_mode) + "_network_dis"], self.exposures[str(transport_mode) + "_network"] = self.update_water_depths(
                    self.model_events.event,
                    self.exposures[str(transport_mode) + "_network_dis"], 
                    self.exposures[str(transport_mode) + "_network"])
                
                # Update the network water_depth_modifier based on all active actions effects
                self.model_transp.transport_network[str(transport_mode)].es["water_depth_modifier"] = np.sum(
                    np.array([self.model_transp.transport_network[str(transport_mode)].es[attr] 
                              for attr in ["water_depth_modifier_action_" + str(i)
                                           for i in self.action_set.types]]), axis=0)

            # =================================================================== #
            # TRANSPORT MODEL STEP
            # =================================================================== #
            try:
                # If surrogate model is used, run the surrogate model step
                if self.use_gp_surrogate:
                    self.step_transport_surrogate_model()
                    
                # If surrogate model is not used, run the transport model step
                else:
                    raise SurrogateGPDoNotRun()

            # If surrogate model is not used or if the variance on the predictions are too high, run the transport simulator
            except (SurrogateGPDoNotRun, SurrogateGPHighVariance):
                # Run transport model step
                self.step_transport_model()

                # =================================================================== #
                # IMPACTS ON TRANSPORT/TRIPS 
                # =================================================================== #
                if self.transport_include_routing:
                    # Compute impacts on transport
                    self.model_impacts_transport.compute_all_impacts(
                        self.transport_modes,
                        self.exposures,
                        self.model_transp.trip_distribution, 
                        self.model_transp.trip_length)

            # Store impacts 
            if self.transport_include_routing:
                self.impacts["transport_direct_infrastructure"][period, :] = self.model_impacts_transport.direct_damage_infrastructure
                self.impacts["transport_indirect_notravel"][period, :] = self.model_impacts_transport.indirect_damage_notravel
                self.impacts["transport_indirect_delays"][period, :] = self.model_impacts_transport.indirect_damage_delays        

            # =================================================================== #
            # IMPACTS ON WELLBEING/QUALITY OF LIFE 
            # =================================================================== #
            if self.WellbeingQualityOfLifeIsReward or self.WellbeingFGTCumulativeIsReward or self.WellbeingFGTGravityIsReward:
                # Run a step
                self.model_qol.wb_step()

                # Store impacts
                if self.WellbeingQualityOfLifeIsReward:
                    # The outputs of the aggregate_quality_of_life_index() function are here saved to the impacts array.
                    # Remember that the impacts array expects one value per TAZ. These are then finally aggregated to get
                    # the reward.
                    self.impacts["wellbeing_quality_of_life"][period, :] = self.model_qol.quality_of_life_index

                if self.WellbeingFGTCumulativeIsReward or self.WellbeingFGTGravityIsReward:
                    # Store impacts; support multiple transport modes by summing contributions
                    # across modes. Assumes exactly one alpha per accessibility type.

                    # Cumulative
                    if self.WellbeingFGTCumulativeIsReward:
                        alpha_cum = next(iter(self.fgt_parameters['FGT_cumulative']))['params']['alpha']
                        if isinstance(alpha_cum, (list, tuple)) and len(alpha_cum) > 1:
                            raise NotImplementedError("FGT impacts only implemented for one value of alpha at a time (cumulative).")
                        if isinstance(alpha_cum, list):
                            alpha_key_cum = f"FGT{alpha_cum[0]}_contributions"
                        else:
                            alpha_key_cum = f"FGT{alpha_cum}_contributions"
            

                        total_series_cum = None
                        for mode in self.transport_modes:
                            # Take for each mode the sum FGT for each TAZ. Sum FGT means that we have added together
                            # the FGT number for each POI category. This leaves us with one value per TAZ.
                            series = self.model_qol.fgt_aggregated_sum_over_pois['FGT_cumulative'][str(mode)][alpha_key_cum]
                            if total_series_cum is None:
                                total_series_cum = series.copy()
                            else:
                                total_series_cum = total_series_cum.add(series, fill_value=0)
                        self.impacts["wellbeing_FGT_cumulative"][period, :] = total_series_cum.values

                    # Gravity
                    if self.WellbeingFGTGravityIsReward:
                        alpha_grav = next(iter(self.fgt_parameters['FGT_cumulative']))['params']['alpha']
                        if isinstance(alpha_grav, (list, tuple)) and len(alpha_grav) > 1:
                            raise NotImplementedError("FGT impacts only implemented for one value of alpha at a time (gravity).")
                        if isinstance(alpha_grav, list):
                            alpha_key_grav = f"FGT{alpha_grav[0]}_contributions"
                        else:
                            alpha_key_grav = f"FGT{alpha_grav}_contributions"

                        total_series_grav = None
                        for mode in self.transport_modes:
                            series = self.model_qol.fgt_aggregated_sum_over_pois['FGT_gravity'][str(mode)][alpha_key_grav]
                            if total_series_grav is None:
                                total_series_grav = series.copy()
                            else:
                                total_series_grav = total_series_grav.add(series, fill_value=0)
                        self.impacts["wellbeing_FGT_gravity"][period, :] = total_series_grav.values

            # =================================================================== #
            # REWARD
            # =================================================================== #
            self.model_reward.update(self.observation_year, self.period, self.impacts)
        
        # Remove actions that have expired
        self.active_actions = [action for action in self.active_actions if action.active]

        # compute reward
        reward = self.model_reward.get_reward_time_step(self.observation_year)

        # Increment observation year
        self.observation_year += 1

        # Setup rendering attributes
        self.taz["actions_direct_cost"] = self.impacts["actions_direct_cost"].sum(axis=0)
        self.taz["actions_maintenance_cost"] = self.impacts["actions_maintenance_cost"].sum(axis=0)
        if self.transport_include_routing:
            self.taz["transport_direct_infrastructure"] = self.impacts["transport_direct_infrastructure"].sum(axis=0)
            self.taz["transport_indirect_notravel"] = self.impacts["transport_indirect_notravel"].sum(axis=0)
            self.taz["transport_indirect_delays"] = self.impacts["transport_indirect_delays"].sum(axis=0)
        if self.WellbeingFGTGravityIsReward:
            self.taz["wellbeing_FGT_gravity"] = self.impacts["wellbeing_FGT_gravity"].sum(axis=0)
        if self.WellbeingFGTCumulativeIsReward:
            self.taz["wellbeing_FGT_cumulative"] = self.impacts["wellbeing_FGT_cumulative"].sum(axis=0)
        if self.WellbeingQualityOfLifeIsReward:
            self.taz["wellbeing_quality_of_life"] = self.impacts["wellbeing_quality_of_life"].sum(axis=0)
        self.impacts_episode.append(self.impacts)

        # check if the episode is done
        if self.observation_year >= self.max_time_steps:
            done=True
                
        # Return observation and info
        observation = self._get_obs()
        info = self._get_info()
        
        self.buffer['action'].append(actions_to_apply)
        self.buffer['observation'].append(observation)
        self.buffer['reward'].append(reward)
        self.buffer['done'].append(done)
        
        # Save buffer every 1000 steps
        # Create a cache directory if it doesn't exist
        file_path = Path("cache").mkdir(parents=True, exist_ok=True)
        # Save buffer to a file
        if self.steps_global % 1000 == 0:
            with open(os.path.join("cache", f"env_buffer_{self.config_name}_{self.rank}.pkl"), 'wb') as f:
                pickle.dump(self.buffer, f)
        self.steps_global += 1
        return observation, reward, done, truncated, info
    
    # ==================================================================== #
    # RESET
    # ==================================================================== #
    def reset(
            self: object,
            seed: int=None, 
            options: dict=None,
        ):
        """
        This method resets the environment to its initial state, including resetting the transport model, hazards, exposures, and other relevant attributes. It also prepares the environment for a new episode.

        Args:
            seed (int, optional): Random seed for reproducibility. Defaults to None.
            options (dict, optional): Additional options for resetting the environment. Defaults to None.
        """
        super().reset(seed=seed)

        # Time
        self.observation_year = 0

        # Actions
        self.action_taken = 0
        self.previous_actions = []
        self.active_actions = []
        
        #solver for multiple modes.
        for transport_mode in self.transport_modes:
            network_key = f"{transport_mode}_network"
            network_dis_key = f"{transport_mode}_network_dis"
            
            # Reset numerical fields to default values
            self.exposures[network_key].gdf["mdr"] = 0.0
            self.exposures[network_key].gdf["water_depth"] = 0.0
            self.exposures[network_key].gdf["eai"] = 0.0
            
            self.exposures[network_dis_key].gdf["mdr"] = 0.0
            self.exposures[network_dis_key].gdf["water_depth"] = 0.0
            self.exposures[network_dis_key].gdf["eai"] = 0.0
            
            # Restore original impact function values
            self.exposures[network_key].gdf["impf_RainEvent"] = self.exposures[network_key].gdf["original_impf_RainEvent"]
            self.exposures[network_dis_key].gdf["impf_RainEvent"] = self.exposures[network_dis_key].gdf["original_impf_RainEvent"]

        # Reset the necessary attributes in the events model
        self.model_events.reset()

        # Reset the necessary attributes in the transport model
        self.model_transp.reset()

        if self.transport_include_routing:
            # Reset the necessary attributes in the impacts model
            self.model_impacts_transport.reset()

        if self.transport_include_cumulative_accessibility or self.transport_include_gravity_accessibility:
            # Reset the necessary attributes in the quality of life model
            self.model_qol.reset()

        # Reset actions
        # TODO: handle this inside the actions module
        self.action_set = actions.ActionSet(
            list_of_actions=self.rl_actions,
            zones=self.taz_zones_ids, 
            assets={str(transport_mode) + "_network": self.exposures[str(transport_mode) + "_network"].gdf for transport_mode in self.transport_modes},
                                            )

        # Reward function components
        self.impacts = {}
        self.impacts_episode = []
        self.impacts["transport_direct_infrastructure"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["transport_indirect_notravel"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["transport_indirect_delays"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["actions_direct_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))
        self.impacts["actions_maintenance_cost"] = np.zeros((self.periods_per_time_step, self.taz.shape[0]))

        self.info = {}
        self.info['impact_transport_direct_infrastructure'] = 0 
        self.info['impact_transport_indirect_notravel'] = 0
        self.info['impact_transport_indirect_delays'] = 0
        self.info['impact_actions_direct_cost'] = 0
        self.info['impact_actions_maintenance_cost'] = 0

        # Reset rewards
        self.model_reward.reset()

        # Perform a step to initialize the environment
        # This will apply the initial actions and set up the environment for the first observation
        observation, reward, done, truncated, info = self.step(actions_to_apply=self.action_space.start)

        return observation, {}

    # ==================================================================== #
    # RENDER
    # ==================================================================== #
    def initialize_render(
            self: object,
            render_mode: str = "ansi"):
        """
        Initialize the rendering system. The rendering module is stored in the :attr:`model_render` attribute and two aliases are set for convenience:
        
        - :meth:`render_human`: for rendering in human mode
        
        - :meth:`render_ansi`: for rendering in ANSI mode
        """
        self._render_mode = render_mode

        # Initialize the render module/object
        self.model_render = render.Render(self)

        # Set some aliases
        self.render_human = self.model_render.render_human
        self.render_ansi = self.model_render.render_ansi

    def render(
            self: object):
        """
        Render the environment. Depending on the :attr:`render_mode` attribute, it will call either the :meth:`render_ansi` or :meth:`render_human` method of the :attr:`model_render` object.
        """

        if self._render_mode == "ansi":
            return self.model_render.render_ansi()
        
        if self._render_mode == "human":
            return self.model_render.render_human()
        
    # ==================================================================== #
    # PROPERTIES
    # ==================================================================== #
    @property
    def case_study_area(self: object) -> str:
        """
        Get the case study area name. This is typically the geographical area where the experiment is conducted, such as a city or region and 
        is larger than the :attr:`case_study` itself.

        Returns:
            str: The name of the case study.
        """
        return self.experiment_location.case_study_area
    
    @property
    def case_study(self: object) -> str:
        """
        Get the case study name. This is typically a specific scenario or experiment within the case study area, such as city region or neighborhood.

        Returns:
            str: The name of the case study.
        """
        return self.experiment_location.case_study
    
    @property
    def reward(self: object) -> float:
        """
        Get the reward model.

        Returns:
            float: The value of reward for the current time step.
        """
        return self.model_reward.get_reward_time_step(self.observation_year)
    
    @property
    def event_intensity(self: object) -> int:
        """
        Get the intensity of the current hazard event.

        Returns:
            int: The intensity of the current hazard event.
        """
        return self.model_events.intensity
    
    @property
    def event(self: object) -> Hazard:
        """
        Get the current hazard event.

        Returns:
            climada.hazard.Hazard: The current hazard event.
        """
        return self.model_events.event

    # ==================================================================== #
    # CLOSE
    # ==================================================================== #
    def close(
            self: object):
        """
        Close the environment and clean up resources. This method is called when the environment is no longer needed, for example, when the simulation ends or when the user wants to release resources.

        .. attention::
            
            This method is a placeholder and should be implemented in the future to handle any necessary cleanup operations, such as closing files, releasing memory, or stopping background processes."
        """
        # TODO
        print("TODO: closing...")
