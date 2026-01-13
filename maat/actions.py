#!python
"""
Defines the reinforcement learning actions and associated functionalities.
"""

# General imports
from enum import Enum
from abc import ABC, abstractmethod
from functools import partial
from numerize.numerize import numerize
import numpy as np
from typing import Type, Any

# Custom imports
import maat.transport as transport
from maat.config import *

# Action registry to hold all registered actions
# This is a dictionary where the key is the action class and the value is a dictionary with
# the action's scope, type, and name.
_action_registry = {}


def register_action(**kwargs):
    def decorator(cls):
        _action_registry[cls] = {
            "scope": cls.scope,
            "type": cls.type,
            "name": cls.name,
            **kwargs
        }
        return cls
    return decorator


def list_actions():
    """
    List all registered actions.
    
    Returns:
        list: List of action classes.
    """
    return list(_action_registry.keys())


class ActionScope(Enum):
    """
    ActionScope types.
    """
    GLOBAL = 0
    ZONE = 1

    def __str__(self):
        return self.name
    
    def __repr__(self):
        return self.name


class Action(ABC):
    """
    It defines a top-level reinforcement learning action to be used in the environment. All implemented actions should inherit from this class.
    """
    def __init__(self, 
                 action_scope: ActionScope):
        self._scope = action_scope

    @abstractmethod
    def apply(self):
        pass

    @property
    def scope(self):
        """
        ActionScope: The scope of the action. It is one of ``ActionScope``.
        """
        return self._scope


class GlobalAction(Action, ABC):
    """
    It defines a reinforcement learning action to be used in the environment. All implemented actions that apply a global action on the environment should 
    inherit from this class. By default, it contains the basic attributes and methods that all `GlobalAction` actions should have. Specific actions should override these 
    attributes and methods as needed.
    
    Attributes:
        active (bool): Whether the action is active or not.
        years_left (int): The number of years left for the action.
        cost_per_intervention (dict): Dictionary containing construction costs in DKK. Expected keys should be transport modes.
        cost_maintenance_per_year (dict): Dictionary containing maintenance costs in DKK per time step. Expected keys should be transport modes.
    """

    scope = ActionScope.GLOBAL

    def __init__(self,
                 type: int,
                 type_name: str,
                 id: int):
        """
        Initialize a GlobalAction object.
        
        Args:
            type (int): The id of the action.
            type_name (str): The name of the type of action.
            id (int): The type of the action.
        """
        super().__init__(ActionScope.GLOBAL)
        self._type = type
        self._type_name = type_name
        self._id = id

    @property
    def type(self):
        """ZoneActionType: The type of action."""
        return self._type
    
    @property
    def type_name(self):
        """str: The type of action."""
        return self._type_name

    @property
    def id(self):
        """int: The action id (number)."""
        return self._id
    
    @property
    def descriptor(self):
        """tuple: The action descriptor as a tuple of (scope, type, id)."""
        return (self.scope.value, self.type, self.id)
    
    @property
    def hl_descriptor(self):
        """tuple: The action (high level) descriptor as a tuple of (scope, type)."""
        return (self.scope.value, self.type)

    def __str__(self):
        """String representation of the action."""
        return "GlobalAction of type {} and ID {} with {} DKK direct costs and {} DKK maintenance costs.".format(self.type, 
                                                                                                                 self.id,
                                                                                                                 numerize(float(self.direct_costs)), 
                                                                                                                 numerize(float(self.maintenance_costs))) 


class ZoneAction(Action, ABC):
    """
    It defines a reinforcement learning action to be used in the environment. All implemented actions that apply a certain action on a specific zone should 
    inherit from this class. By default, it contains the basic attributes and methods that all ``ZoneAction`` actions should have.
    Attributes:
        active (bool): Whether the action is active or not.
        years_left (int): The number of years left for the action.
        cost_per_intervention (dict): Dictionary containing construction costs in DKK. Expected keys should be transport modes.
        cost_maintenance_per_year (dict): Dictionary containing maintenance costs in DKK per time step. Expected keys should be transport modes.
        intervention_type (str): The type of intervention. This should be one of the available intervention types: 'length_based', 'count_based', or 'surface_area_based'.
        volume_effect (float): The volume effect of the action in m3.
        lifetime (int): The lifetime of the action in time steps.
        efficiency (float): The efficiency of the action. This varies between 0 and 1.
        efficiency_func (function): The efficiency function of the action. This is a function that takes the number of years left and returns the efficiency of the action.
        assets_in_zone (dict): The assets in the zone where the action is applied. Keys are types of assets.
        idx_modifiable_assets_in_zone (dict): The indexes of the modifiable assets in the zone where the action is applied. Keys should be transport modes.
        water_depth_modifier (dict): The water depth modifier of the action. This is a dictionary with the transport mode as key and the water depth modifier as a array where each entry corresponds to the water depth modifiers per edge.
        direct_costs (float): The total costs of implementing this action.
        maintenance_costs (float): The total costs of maintaining this action per year.
        direct_costs_per_zone (np.array): The costs of implementing this action per zone.
        maintenance_costs_per_zone (np.array): The costs of maintaining this action per zone.
        depth_effect (dict): The depth effect of the action. This is a dictionary with the transport mode as key and the depth effect as a array where each entry corresponds to the depth effect per edge.
        road_types (list): The road types that the action can be applied to. This is a list of strings.
    """

    scope = ActionScope.ZONE

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 id: int,
                #  assets: dict,
                 ):
        """
        Initialize a ZoneAction object.

        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
        """
        super().__init__(ActionScope.ZONE)
        
        self._type = type
        self._type_name = type_name
        self._zone = zone
        self._zone_name = zone_name
        self._id = id
    
    def __str__(self):
        """String representation of the action."""
        return "Action {} (Type: {}) on zone {} ({}) with {} DKK direct costs and {} DKK maintenance costs.".format(
            self.type_name,
            self.type,
            self.zone_name,
            self.zone,
            numerize(float(self.direct_costs)),
            numerize(float(self.maintenance_costs)))

    @property
    def type(self):
        """int: The type of action."""
        return self._type
    
    @property
    def type_name(self):
        """str: The name of the type of action."""
        return self._type_name
    
    @property
    def zone(self):
        """int: The zone where the action is applied."""
        return self._zone
    
    @property
    def zone_name(self):
        """str: The zone name where the action is applied."""
        return self._zone_name
    
    @property
    def id(self):
        """int: The action id (number)."""
        return self._id

    @property
    def descriptor(self):
        """tuple: The action descriptor as a tuple of (scope, type, zone)."""
        return (self.scope.value, self.type, self.zone)
    
    @property
    def hl_descriptor(self):
        """tuple: The action (high level) descriptor as a tuple of (scope, type)."""
        return (self.scope.value, self.type)

    def get_cost_zone_array(
            self: object,
            zones: list):
        """
        Get an array of the direct implementation costs per zone.
        
        Args:
            zones (list): List of zones.

        Returns:
            np.array: Array with direct costs per zone.
        """
    
        assert hasattr(self, 'direct_costs'), "Direct costs attribute is missing in the ZoneAction object."  

        # Create array of costs per zone
        costs_per_zone = np.zeros(len(zones))
        costs_per_zone[self.zone] = self.direct_costs

        return costs_per_zone
    
    def rep_cost_zone_array(
            self: object,
            zones: list):
        """
        Get an array with the maintenance costs per zone.
        
        Args:
            zones (list): List of zones.

        Returns:
            np.array: Array with maintenance costs per zone.
        """
    
        assert hasattr(self, 'maintenance_costs'), "Maintenance costs attribute is missing in the ZoneAction object."

        # Create array of costs per zone
        costs_per_zone = np.zeros(len(zones))
        costs_per_zone[self.zone] = self.maintenance_costs

        return costs_per_zone

    def compute_implementation_costs(
            self: object,
            assets_set: dict):
        """
        Compute the cost of implementing this action.
        
        Args:
            assets_set (dict): Dictionary of assets.

        Returns:
            float: The total costs of implementing this action.
        """

        assert hasattr(self, 'zone'), "'zone' attribute is missing in the ZoneAction object."
        assert hasattr(self, 'idx_modifiable_assets_in_zone'), "'idx_modifiable_assets_in_zone' attribute is missing in the ZoneAction object."
        assert hasattr(self, 'assets_in_zone'), "'assets_in_zone' attribute is missing in the ZoneAction object."
        assert hasattr(self, 'cost_per_intervention'), "'cost_per_intervention' attribute is missing in the ZoneAction object."
        
        total_costs = 0
        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."

            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]

            # Filter assets for the road type
            assets_under_action = self.assets_in_zone[transport_mode][self.idx_modifiable_assets_in_zone[transport_mode]]

            if self.intervention_type == "length_based":
                # Check if the assets dataframe has the required columns
                assert "length" in assets.columns, "value length is missing in the assets dataframe."
                
                # Get length of assets and number of solutions needed
                length = assets_under_action["length"]

                # Factor is the number of interventions needed, which is based on length of asset
                intervention_factor = length // self.length_frequency 
            
            elif self.intervention_type == "count_based":
                # Check if the action has the required attribute
                assert hasattr(self, 'number_of_interventions'), "'number_of_interventions' attribute is missing in the ZoneAction object."

                # Factor is the number of interventions needed, which depends on the action itself
                intervention_factor = self.number_of_interventions 

            elif self.intervention_type == "surface_area_based":
                # Check if the assets dataframe has the required columns
                assert "surface_area" in assets.columns, "value surface_area is missing in the assets dataframe."
                
                # Get surface area
                surface_area = assets_under_action["surface_area"]

                # Factor is the surface area of the asset. 
                # In this case, the cost_per_intervention is a cost per square meter.
                intervention_factor = surface_area

            # Get cost of implementation
            assets_under_action["cost"] = intervention_factor * self.cost_per_intervention[transport_mode]
            cost = round((assets_under_action["cost"]).sum(), 2)

            # Add the current network cost to the total costs
            total_costs += cost

        return total_costs
    
    def compute_maintenance_costs(
            self: object,
            assets_set: dict):
        """
        Compute the maintenance costs of this action.
        
        Args:
            assets_set (dict): Dictionary of assets.
        
        Returns:
            float: The total costs of maintaining this action per year.
        """ 

        assert hasattr(self, 'zone'), "Cost attribute is missing in the ZoneAction object"

        total_costs = 0
        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            # Check if the assets dataframe has the required columns
            assert "length" in assets.columns, "value length is missing in the assets dataframe."

            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]

            # Filter assets for the road type
            assets_under_action = self.assets_in_zone[transport_mode][self.idx_modifiable_assets_in_zone[transport_mode]]

            if self.intervention_type == "length_based":
                # Check if the assets dataframe has the required columns
                assert "length" in assets.columns, "value length is missing in the assets dataframe."

                # Get length of assets and number of solutions needed
                length = assets_under_action["length"]

                # Factor is the number of interventions needed, which is based on length of asset
                intervention_factor = length // self.length_frequency 
            
            elif self.intervention_type == "count_based":
                # Check if the action has the required attribute
                assert hasattr(self, 'number_of_interventions'), "'number_of_interventions' attribute is missing in the ZoneAction object."

                # Factor is the number of interventions needed, which depends on the action itself
                intervention_factor = self.number_of_interventions 

            elif self.intervention_type == "surface_area_based":
                # Check if the assets dataframe has the required columns
                assert "surface_area" in assets.columns, "value surface_area is missing in the assets dataframe."
                
                # Get surface area
                surface_area = assets_under_action["surface_area"]

                # Factor is the surface area of the asset. 
                # In this case, the cost_per_intervention is a cost per square meter.
                intervention_factor = surface_area

            # Get cost of implementation
            assets_under_action["cost"] = intervention_factor * self.cost_maintenance_per_year[transport_mode]
            
            cost = round((assets_under_action["cost"]).sum(), 2)

            # Add the current network cost to the total costs
            total_costs += cost

        return total_costs

    def apply(
            self: object,
            transport_network_type: transport.TransportNetworkType,
            transport_networks: dict):
        """
        Applies the action. 
        If the action is not active, it sets the action as active and applies the water depth modifier to the transport network. 
        If the action is active, it decreases the years left and applies the water depth modifier to the transport network. 
        If the action's years left are 0, it sets the action as inactive and removes the water depth modifier from the transport network.
        
        Args:
            transport_network_type (TransportNetworkType): Type of transport network. Currently only FULL network types is available.
            transport_networks (dict): Dictionary of transport networks.
        """

        # Apply action to the water depth in the transport network
        # If it is a simplified network
        if transport_network_type == transport.TransportNetworkType.SIMPLIFIED:
            raise NotImplemented("not implement yet...")
            
        # Else, if it is the full network
        elif transport_network_type == transport.TransportNetworkType.FULL:
            # Check if action not implemented yet
            if not self.active:
                # Set the action as active
                self.years_left = self.lifetime
                self.active = True
            
            # Check if the action's age is equal to its lifetime
            elif self.years_left <= 0:
                # If so, set the action as inactive
                self.active = False

                for transport_mode in self.idx_modifiable_assets_in_zone.keys():
                    self.water_depth_modifier[str(transport_mode)] = 0
                    # Update the action's associated water depth modifier on the transport network
                    transport_networks[transport_mode].es[self.idx_modifiable_assets_in_zone[str(transport_mode)].index][f"water_depth_modifier_action_{self.hl_descriptor}"] = self.water_depth_modifier[str(transport_mode)]

            # If action is active and still in its lifetime
            else:
                # Decrease the action's years remaining
                self.years_left -= 1

            # Compute the efficiency of the current action. If action is not active, efficiency is set to 0
            self.efficiency = float(self.efficiency_func(self.lifetime - self.years_left) * int(self.active))

            for transport_mode in self.idx_modifiable_assets_in_zone.keys():
                # Apply the depth 
                self.water_depth_modifier[str(transport_mode)] = (self.idx_modifiable_assets_in_zone[str(transport_mode)] * self.depth_effect[str(transport_mode)] * self.efficiency).values
                
                # Update the action's associated water depth modifier on the transport network
                transport_networks[transport_mode].es[self.idx_modifiable_assets_in_zone[str(transport_mode)].index][f"water_depth_modifier_action_{self.hl_descriptor}"] = self.water_depth_modifier[str(transport_mode)]

        else:
            raise ValueError("Transport network type not available.")

    def initialize_modifiable_assets(
            self: object,
            assets_set: dict):
        """
        Initialize quick lookup to modifiable assets and their indexes.
        
        Args:
            assets_set (dict): Dictionary of assets.
            
        Returns:
            dict: Dictionary of assets in the zone. The keys are the transport modes.
            dict: Dictionary of indexes of modifiable assets in the zone. The keys are the transport modes.
        """
        assert hasattr(self, 'zone'), "'zone' attribute is missing in the ZoneAction object."
        assert hasattr(self, 'road_types'), "'road_types' attribute is missing in the ZoneAction object."

        assets_in_zone = {}
        idx_modifiable_assets_in_zone = {}

        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            
            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]

            # Initialize water depth modifier
            assets_in_zone[transport_mode] = assets[assets["region_id"] == self.zone_name]

            # Filter assets for the road type
            idx_modifiable_assets_in_zone[transport_mode] = assets_in_zone[transport_mode]["highway"].apply(lambda x: any(item in self.road_types for item in x))

        return assets_in_zone, idx_modifiable_assets_in_zone

    def initialize_water_depth_modifier(
            self: object,
            assets_set: dict):
        """Initialize water depth modifier."""

        water_depth_modifier = {}

        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            
            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]
            
            # Initialize water depth modifier
            water_depth_modifier[transport_mode] = np.zeros(self.assets_in_zone[transport_mode].shape[0])
            
        return water_depth_modifier
    

@register_action()
class DoNothing(ZoneAction):
    name="DoNothing"
    type = 0

    """
    It is used to represent the case where no action is taken. It does not change the state of the environment and has no costs associated with it.
    """
    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs):
        """
        Initialize action object.

        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties()

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)
        self.maintenance_costs= self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone= self.get_cost_zone_array(zones)
    
    def initialize_properties(
            self: object):
        """
        Initialize action-specific properties.
        """
        self.active = False
        return    
     
    def compute_maintenance_costs(
            self: object, 
            assets_set: dict):
        """
        Compute maintenance costs of action. In this case this actions does nothing and has no maintenance costs.
        
        Args:
            assets_set (dict): Dictionary of assets. This is not used for this action.
        """
        return 0

    def compute_implementation_costs(
            self: object,
            assets_set: dict):
        """
        Compute cost of action. In this case this actions does nothing and has no implementation costs.
        
        Args:
            assets_set (dict): Dictionary of assets. This is not used for this action.
        """
        return 0

    def apply(
            self: object, 
            transport_network_type: transport.TransportNetworkType, 
            transport_networks: dict):
        """
        Apply action. In this case this actions does nothing.

        Args:
            transport_network_type (TransportNetworkType): Type of transport network. This is not used for this action.
            transport_networks (dict): Dictionary of transport networks. This is not used for this action.
        """
        return


@register_action()
class BioretentionPlanters(ZoneAction):
    name="BioretentionPlanters"
    type = 1
    """
    When applied, it "builds" bioretention planters along the transport network for the action's zone.
    It is a length-based action that applies bioretention planters every X meters along the transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'length_based'.
        length_frequency (int): The frequency of the bioretention planters along the transport network edges in meters. This is set to 30 meters.
        volume_effect (float): The volume effect of the action in m3. Each bioretention planter reduces the water volume by 2 m3.
        lifetime (int): The lifetime of the action in years. This is set to 40 years.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['primary', 'primary_link', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'residential', 'living_street', 'service', 
                           'busway', 'corridor', 'cycleway', 'footway', 'path', 'pedestrian', 'track', 'corridor', 'steps', 'elevator', 'unclassified'].
    """
    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """
        Intializes the action-specific properties.
        
        Args:
            assets_set (dict): Dictionary of assets.
        """

        # Controlling variables
        self.active = False
        self.years_left = 0

        # Define the effect in volume decrease
        self.volume_effect = -2

        # Cost per intervention (dkk)
        self.cost_per_intervention = {
            "CAR": 14312.,
            "BICYCLE": 14312.,
            "ON_FOOT": 14312.,
            "BUS_FOOT": 0.
        }

        # Costs of maintenance per year (dkk)
        self.cost_maintenance_per_year = {
            "CAR": 12. * -self.volume_effect,
            "BICYCLE": 12. * -self.volume_effect,
            "ON_FOOT": 12. * -self.volume_effect,
            "BUS_FOOT": 0.
        }

        self.intervention_type = "length_based"

        # Can only be applied in the following road types
        self.road_types = ['primary', 'primary_link', 'secondary', 'secondary_link',
                           'tertiary', 'tertiary_link', 'residential', 'living_street',
                           'service', 'busway', 'corridor', 'cycleway',
                           'footway', 'path', 'pedestrian', 'track', 
                           'corridor', 'steps', 'elevator', 
                           'unclassified']

        # Apply a solution every 30 meters of road segment
        self.length_frequency = 30 

        # Lifetime of the intervention (years)
        self.lifetime = 40

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Set the depth effects for each transport mode
        self.depth_effect = {}
        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            
            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]
            
            length = self.assets_in_zone[transport_mode]["length"]
            number_of_interventions = length // self.length_frequency
            total_volume_effect_per_segment = np.array(number_of_interventions * self.volume_effect)

            # Compute the water depth difference per segment
            self.depth_effect[transport_mode] = (total_volume_effect_per_segment / np.array(self.assets_in_zone[str(transport_mode)]["surface_area"]))

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action()
class Soakaway(ZoneAction):
    """
    When applied, it "builds" soakways in the transport network for the action's zone.
    It is a count-based action that applies X soakaways per transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'count_based'.
        number_of_interventions (int): The number of interventions per transport network edge. This is set to 1.
        volume_effect (float): The volume effect of the action in m3. Each soakaway reduces the water volume by 5.4 m3.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['primary', 'primary_link', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'residential', 'living_street', 'service', 
                           'busway', 'corridor', 'cycleway', 'footway', 'path', 'pedestrian', 'track',  'corridor', 'steps', 'elevator',  'unclassified']
        lifetime (int): The lifetime of the action in years. This is set to 30 years.
    """

    name = "Soakaway"
    type = 2

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0

        # Define the effect in volume decrease (m3)
        self.volume_effect = -5.4

        # Costs of intervention (dkk)
        self.cost_per_intervention = {
            "CAR": 7273.,
            "BICYCLE": 7273.,
            "ON_FOOT": 7273.,
            "BUS_FOOT": 0.
        }

        # Costs of maintenance per year (dkk)
        self.cost_maintenance_per_year = {
            "CAR": 0.36 * -self.volume_effect,
            "BICYCLE": 0.36 * -self.volume_effect,
            "ON_FOOT": 0.36 * -self.volume_effect,
            "BUS_FOOT": 0.
        }

        self.intervention_type = "count_based"

        # Can only be applied in the following road types
        self.road_types = ['primary', 'primary_link', 'secondary', 'secondary_link',
                           'tertiary', 'tertiary_link', 'residential', 'living_street',
                           'service', 'busway', 'corridor', 'cycleway',
                           'footway', 'path', 'pedestrian', 'track', 
                           'corridor', 'steps', 'elevator', 
                           'unclassified']
        

        # Assume one intervention per road segment
        self.number_of_interventions = 1

        # Lifetime of the intervention (years)
        self.lifetime = 30

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Set the depth effects for each transport mode
        self.depth_effect = {}
        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            
            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]
 
            # Compute the total volume that is being reduced per segment
            total_volume_effect_per_segment = np.array(self.number_of_interventions * self.volume_effect)

            # Compute the water depth difference per segment
            self.depth_effect[transport_mode] = (total_volume_effect_per_segment / np.array(self.assets_in_zone[str(transport_mode)]["surface_area"]))

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action()
class StorageTank(ZoneAction):
    """
    When applied, it "builds" storage tanks in the transport network for the action's zone.
    It is a count-based action that applies X storage tanks per transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'count_based'.
        number_of_interventions (int): The number of interventions per transport network edge. This is set to 1.
        volume_effect (float): The volume effect of the action in m3. Each soakaway reduces the water volume by 15 m3.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['primary', 'primary_link', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'residential', 'living_street', 'service', 
                           'busway', 'corridor', 'cycleway', 'footway', 'path', 'pedestrian', 'track',  'corridor', 'steps', 'elevator',  'unclassified']
        lifetime (int): The lifetime of the action in years. This is set to 50 years.
    """

    name = "StorageTank"
    type = 3

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0
        
        # Define the effect in volume decrease (m3)
        self.volume_effect = -15 

        # Estimate costs of intervention (dkk)
        self.cost_per_intervention = {
            "CAR": 104896.,
            "BICYCLE": 104896.,
            "ON_FOOT": 104896.,
            "BUS_FOOT": 0.
        }
        
        # Costs of maintenance per year (dkk)
        self.cost_maintenance_per_year = {
            "CAR": 0.36 * -self.volume_effect,
            "BICYCLE": 0.36 * -self.volume_effect,
            "ON_FOOT": 0.36 * -self.volume_effect,
            "BUS_FOOT": 0.
        }

        self.intervention_type = "count_based"

        # Can only be applied in the following road types
        self.road_types = ['primary', 'primary_link', 'secondary', 'secondary_link',
                           'tertiary', 'tertiary_link', 'residential', 'living_street',
                           'service', 'busway', 'corridor', 'cycleway',
                           'footway', 'path', 'pedestrian', 'track', 
                           'corridor', 'steps', 'elevator', 
                           'unclassified']

        # Assume one intervention per road segment
        self.number_of_interventions = 1

        # Lifetime of the intervention (years)
        self.lifetime = 50
        
        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Set the depth effects for each transport mode
        self.depth_effect = {}
        for assets_name, assets in assets_set.items():
            # Check if the assets type is type 'network'
            assert "network" in assets_name, "Assets type that is not 'network' is not available currently."
            
            # Get transport mode associated with current assets
            transport_mode = assets_name.split("_network")[0]

            # Compute the total volume that is being reduced per segment
            total_volume_effect_per_segment = np.array(self.number_of_interventions * self.volume_effect)

            # Compute the water depth difference per segment
            self.depth_effect[transport_mode] = (total_volume_effect_per_segment / np.array(self.assets_in_zone[str(transport_mode)]["surface_area"]))

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)

 
@register_action()
class PermeablePavements_PorousAsphalt(ZoneAction):
    """
    When applied, it "builds" porous alphalt along the transport network for the action's zone.
    It is a surface area-based action that applies porous alphalt to each transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'surface_area_based'.
        lifetime (int): The lifetime of the action in years. This is set to 40 years.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['corridor', 'footway', 'living_street', 'path', 'pedestrian', 'track', 'residential', 'cycleway', 'tertiary', 
                           'tertiary_link', 'second', 'second_link', 'unclassified'].
    """

    name = "PermeablePavements_PorousAsphalt"
    type = 4

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0

        # Water depth modifier (water depth decrease)
        self.depth_effect = {
            "CAR": -0.105,
            "BICYCLE": -0.105,
            "ON_FOOT": -0.105,
            "BUS_FOOT": 0.  # No effect on bus foot traffic
        }

        # Costs of intervention (dkk/sqm)
        self.cost_per_intervention = {
            "CAR": 995.77,
            "BICYCLE": 995.77,
            "ON_FOOT": 995.77,
            "BUS_FOOT": 0.
        }
        
        # Costs of maintenance per sqm (dkk/sqm)
        self.cost_maintenance_per_year = {
            "CAR": 0.635,
            "BICYCLE": 0.635,
            "ON_FOOT": 0.635,
            "BUS_FOOT": 0.
        }
        
        self.intervention_type = "surface_area_based"

        # Permeable pavement can only be applied in the following road types
        self.road_types = ['corridor', 'footway', 'living_street', 'path', 
                           'pedestrian', 'track', 'residential', 'cycleway', 
                           'tertiary', 'tertiary_link', 'second', 'second_link', 
                           'unclassified']

        # Lifetime of the intervention (years)
        self.lifetime = 40

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action()
class PermeablePavements_PerviousConcrete(ZoneAction):
    """
    When applied, it "builds" pervious concrete along the transport network for the action's zone.
    It is a surface area-based action that applies pervious concrete to each transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'surface_area_based'.
        lifetime (int): The lifetime of the action in years. This is set to 30 years.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['busway', 'corridor', 'footway', 'living_street', 'path', 'pedestrian', 'service', 'track', 'residential', 
                           'cycleway', 'tertiary', 'tertiary_link', 'second', 'second_link', 'primary', 'primary_link', 'unclassified'].
    """

    name = "PermeablePavements_PerviousConcrete"
    type = 5

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0

        # Water depth modifier (water depth decrease)
        self.depth_effect = self.depth_effect = {
            "CAR": -0.1755,
            "BICYCLE": -0.1755,
            "ON_FOOT": -0.1755,
            "BUS_FOOT": 0.  # No effect on bus foot traffic
        } 

        # Costs of intervention (dkk/sqm)
        self.cost_per_intervention = {
            "CAR": 1199.81,
            "BICYCLE": 1199.81,
            "ON_FOOT": 1199.81,
            "BUS_FOOT": 0.
        }
        
        # Costs of maintenance per sqm (dkk/sqm)
        self.cost_maintenance_per_year = {
            "CAR": 0.635,
            "BICYCLE": 0.635,
            "ON_FOOT": 0.635,
            "BUS_FOOT": 0.
        }
        
        self.intervention_type = "surface_area_based"

        # Permeable pavement can only be applied in the following road types
        self.road_types = ['busway', 'corridor', 'footway', 'living_street', 
                           'path', 'pedestrian', 'service', 'track', 
                           'residential', 'cycleway', 'tertiary', 'tertiary_link', 
                           'second', 'second_link', 'primary', 'primary_link', 
                           'unclassified']

        # Lifetime of the intervention (years)
        self.lifetime = 30

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action()
class PermeablePavements_PICP(ZoneAction):
    """
    When applied, it "builds" permeable interconnected concrete pavers (PICP) along the transport network for the action's zone.
    It is a surface area-based action that applies PICP to each transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'surface_area_based'.
        lifetime (int): The lifetime of the action in years. This is set to 50 years.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['busway', 'corridor', 'footway', 'living_street', 'path', 'pedestrian', 'service', 'track', 'residential', 
                           'cycleway', 'tertiary', 'tertiary_link', 'second', 'second_link']
    """

    name = "PermeablePavements_PICP"
    type = 6

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0

        # Water depth modifier (water depth decrease)
        self.depth_effect = {
            "CAR": -0.1,
            "BICYCLE": -0.1,
            "ON_FOOT": -0.1,
            "BUS_FOOT": 0.  # No effect on bus foot traffic
        }

        # Costs of intervention (dkk/sqm)
        self.cost_per_intervention = {
            "CAR": 1046.78,
            "BICYCLE": 1046.78,
            "ON_FOOT": 1046.78,
            "BUS_FOOT": 0.
        }
        
        # Costs of maintenance per sqm (dkk/sqm)
        self.cost_maintenance_per_year = {
            "CAR": 5.195,
            "BICYCLE": 5.195,
            "ON_FOOT": 5.195,
            "BUS_FOOT": 0.
        }
        
        self.intervention_type = "surface_area_based"

        # Permeable pavement can only be applied in the following road types
        self.road_types = ['busway', 'corridor', 'footway', 'living_street', 
                           'path', 'pedestrian', 'service', 'track', 
                           'residential', 'cycleway', 'tertiary', 'tertiary_link', 
                           'second', 'second_link']

        # Lifetime of the intervention (years)
        self.lifetime = 50

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action()
class PermeablePavements_GridPavers(ZoneAction):
    """
    When applied, it "builds" grid pavers along the transport network for the action's zone.
    It is a surface area-based action that applies grid pavers to each transport network edges.
    
    Attributes:
        intervention_type (str): The type of intervention. For this action this is set to 'surface_area_based'.
        lifetime (int): The lifetime of the action in years. This is set to 30 years.
        road_types (list): The road types that the action can be applied to. This is a list of strings. This action applies to 
                           ['corridor', 'living_street', 'service', 'residential']
    """

    name = "PermeablePavements_GridPavers"
    type = 7

    def __init__(self,
                 type: int,
                 type_name: str,
                 zone: int,
                 zone_name: str,
                 action_id: int,
                 **kwargs
                 ):
        """
        Initializes the action.
        
        Args:
            type (int): The type of the action.
            type_name (str): The name of the type of action.
            zone (int): The zone where the action is applied.
            zone_name (str): The name of the zone where the action is applied.
            id (int): The id of the action.
            **kwargs: Additional keyword arguments that should include 'assets' and 'zones'.
        """
        super().__init__(type, type_name, zone, zone_name, action_id)

        # Check if the action is created with the correct parameters in kwargs
        if "assets" not in kwargs or not isinstance(kwargs["assets"], dict):
            raise ValueError("'assets' must be provided as keyword arguments and must be a dictionary.")
        
        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        assets = kwargs["assets"]
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties(assets)

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs(assets)
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs(assets)
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object,
            assets_set: dict):
        """Initialize action-specific properties."""

        # Controlling variables
        self.active = False
        self.years_left = 0
        
        # Water depth modifier (water depth decrease)
        self.depth_effect = {
            "CAR": -0.08,
            "BICYCLE": -0.08,
            "ON_FOOT": -0.08,
            "BUS_FOOT": 0.
        }

        # Costs of intervention (dkk/sqm)
        self.cost_per_intervention = {
            "CAR": 1097.79,
            "BICYCLE": 1097.79,
            "ON_FOOT": 1097.79,
            "BUS_FOOT": 0.
        }
        
        # Costs of maintenance per sqm (dkk/sqm)
        self.cost_maintenance_per_year = {
            "CAR": 5.195,
            "BICYCLE": 5.195,
            "ON_FOOT": 5.195,
            "BUS_FOOT": 0.
        }
        
        self.intervention_type = "surface_area_based"

        # Permeable pavement can only be applied in the following road types
        self.road_types = ['corridor', 'living_street', 'service', 'residential']

        # Lifetime of the intervention (years)
        self.lifetime = 30

        # Setup a interpolation function to calculate the action's decreased efficiency over its lifetime. Currently we just use a linearly decreasing function
        self.efficiency = 1
        self.efficiency_func = partial(np.interp, xp=[0, self.lifetime], fp=[1, 0])

        # Initialize relevant assets identifiers
        self.assets_in_zone, self.idx_modifiable_assets_in_zone = self.initialize_modifiable_assets(assets_set)

        # Initialize water depth modifier
        self.water_depth_modifier = self.initialize_water_depth_modifier(assets_set)


@register_action(available_options=8)
class Barrier(GlobalAction):
    """
    Barrier action. 
    """

    name = "Barrier"
    type = 8

    def __init__(self, 
                 type: int,
                 id: int,
                 **kwargs
                 ):
        """
        Initialize the Barrier action.

        Args:
            type (int): The type of the action.
            id (int): The action id.
        """
        super().__init__(type, self.name, id)

        if "zones" not in kwargs or not isinstance(kwargs["zones"], list):
            raise ValueError("'zones' must be provided as keyword arguments and must be a list.")
        
        zones = kwargs["zones"]

        # Initialize action-specific properties
        self.initialize_properties()

        # Compute costs of action
        self.direct_costs = self.compute_implementation_costs()
        self.direct_costs_per_zone = self.get_cost_zone_array(zones)

        # Compute costs of maintenance
        self.maintenance_costs = self.compute_maintenance_costs()
        self.maintenance_costs_per_zone = self.rep_cost_zone_array(zones)

    def initialize_properties(
            self: object):
        """Initialize action-specific properties."""

        # Action-specific properties
        self.intervention_type = "hazard_load_modifier"

        # Controlling variables
        self.active = False
        self.available = True
        self.years_left = 0
        
        # Lifetime of the intervention (years)
        self.lifetime = 100

        # Set up a dictionary to hold the barrier heights associated with each action id
        self.barrier_heights = {
            0: 0.0,
            1: 4.4,
            2: 4.55,
            3: 4.7,
            4: 4.85,
            5: 5.0,
            6: 5.15,
            7: 5.3
        }

    def compute_implementation_costs(
            self: object):
        """
        Compute the cost of implementing this action.

        Returns:
            float: The total costs of implementing this action.
        """
        
        # If barrier height is 0m, then cost is 0 DKK. Corresponds to DoNothing action.
        if self.id == 0:
            return 0.0

        sea_level_height = self.barrier_heights[self.id]

        # 4.4m (above sea level) barrier corresponds to 0.5m in absolute barrier height. 
        absolute_height = sea_level_height - 3.9

        # Economic cost of barrier is estimated based on a linear interpolation of costs from COWI report. 
        # Linear relation takes absolute height as input and returns cost in DKK.
        wall_length = 2056  # Total length of wall = 2056m
        foundations_cost_per_meter = 6750
        wall_cost_per_meter = 2500 * absolute_height + 4450
        wall_cost = wall_cost_per_meter * wall_length + foundations_cost_per_meter * wall_length

        other_costs_entrance = 19 * 33000   # Gate costs, port-gang(DKK)
        other_costs_drive = 66 * 44000      # Gate costs, port-indkørsel (DKK)
        other_costs_heavy = 208 * 55000     # Gate costs, port-tung trafik (DKK)
        other_costs_wires = 1100000         # Other costs, ledninger (DKK)

        # Compute total costs
        total_costs = wall_cost + other_costs_entrance + other_costs_drive + other_costs_heavy + other_costs_wires
 
        return total_costs
    
    def compute_maintenance_costs(
            self: object):
        """
        Compute the maintenance costs of this action.

        Returns:
            float: The total costs of maintaining this action per year.
        """ 

        total_costs = 1

        # TODO @emiliegk

        return total_costs

    def get_cost_zone_array(
            self: object,
            zones: list):
        """
        Since its a global action, split its costs by all zones.
        
        Args:
            zones (list): List of zones.

        Returns:
            np.array: Array with direct costs per zone.
        """
    
        assert hasattr(self, 'direct_costs'), "Direct costs attribute is missing in the ZoneAction object."  

        # Create array of costs per zone
        costs_per_zone = np.ones(len(zones)) * self.direct_costs / len(zones)

        return costs_per_zone
    
    def rep_cost_zone_array(
            self: object,
            zones: list):
        """
        Since its a global action, split its maintenance costs by all zones.
        
        Args:
            zones (list): List of zones.

        Returns:
            np.array: Array with maintenance costs per zone.
        """
    
        assert hasattr(self, 'maintenance_costs'), "Maintenance costs attribute is missing in the ZoneAction object."

        # Create array of costs per zone
        costs_per_zone = np.ones(len(zones)) * self.maintenance_costs / len(zones)

        return costs_per_zone

    def apply(
            self: object,
            dict_of_all_actions: dict,
            list_of_active_actions: list[int] = [],
            **kwargs: dict[str, Any]
            ) -> dict[str, Any]:
        """
        Applies the action. In this case, it returns a unique identifier such that the ``world.model_event`` can load a corresponding map to this action.
        If the action is not active, it sets the action as active. 
        If the action is active, it decreases the years left. 
        If the action's years left are 0, it sets the action as inactive.

        Args:
            list_of_active_actions (list): A list of currently active actions in the environment.
        """

        if self.active:
            if self.years_left <= 0:
                # If so, set the action as inactive
                self.active = False

                # Need to re-enable availability of other actions of the same type
                for action in dict_of_all_actions[self.scope.value][self.type].values():
                    action.available = True

            # If action is active and still in its lifetime
            else:
                # Decrease the action's years remaining
                self.years_left -= 1

            return_dict = {
                "hazard_load_barrier": self.id,
            }
        
        else:
            # Check if another Barrier is already active in the environment
            check = next((action for action in list_of_active_actions if isinstance(action, Barrier)), None)
            if check is not None and self.id < check.id:
                # There is another barrier action already active and it's level is higher than the current one. We dont do anything in this case
                return_dict = {
                    "hazard_load_barrier": check.id,
                }

            # No other Barrier is active, or it's level is lower than current action. We can implement this action.
            else:
                # Set the action as active
                self.years_left = self.lifetime
                self.active = True

                # Set as unavailable and disable other actions of the same type with lower levels than current action
                for action in dict_of_all_actions[self.scope.value][self.type].values():
                    if action.id < self.id:
                        action.active = False
                        action.available = False
                
                return_dict = {
                    "hazard_load_barrier": self.id,
                    "remove_action_from_active_actions": check,
                }

        return return_dict


class ActionSet(object):
    """
    It defines and holds a set of actions to be used in the environment.
    By default it is used to create all possible actions for a given set of zones and assets.
    """
    def __init__(self,
                 list_of_actions: list,
                 zones: list,
                 assets: dict):
        """
        Initialize an ActionSet object. It creates all possible actions for all types of actions for all zones.
        
        Args:
            zones (list): List of zones actions can be applied to.
            assets (dict): Dictionary of assets actions can impact.
        """
        self._zones = zones
        self._assets = assets
        self._actions, self._actions_flatten = self.create_all_actions(list_of_actions)
        self._types = self.get_available_types()

    @property
    def zones(self):
        """list: Zones actions can be applied to."""
        return self._zones
    
    @property
    def assets(self):
        """dict: Assets actions may impact."""
        return self._assets
    
    @property
    def actions(self):
        """dict: Dict of possible actions."""
        return self._actions
    
    @property
    def actions_flatten(self):
        """list: List of possible actions."""
        return self._actions_flatten

    @property
    def types(self):
        """list: List of available action types."""
        return self._types

    def __str__(self):
        return "Action set for {} assets in {} zones.".format(sum([len(i) for i in self.assets.values()]), len(self.zones))
    
    def __repr__(self):
        return "Action set for {} assets in {} zones.".format(numerize(sum([len(i) for i in self.assets.values()])), len(self.zones))
    
    def __len__(self):
        return len(self.actions)

    def create_all_actions(
            self: object,
            list_of_actions: list = None):
        """
        Create all specified possible actions for global and zone actions.
        
        Args:
            zones (list): List of zones.
            assets (dict): Dictionary of assets.

        Returns:
            dict: Dictionary of actions.
        """

        def _create_global_actions(
                action_cls: Action) -> dict[int, GlobalAction]:
            """
            Create action object.
            Args:
                action_cls (Action): Action class.

            Returns:
                dict[int, GlobalAction]: An dictionary of action_id to GlobalAction actions.
            """

            actions = {}

            # Get action predefined properties
            properties = _action_registry[action_cls]

            # Create n actions according to the number of available options
            for action_id in range(properties["available_options"]):
                actions[action_id] = action_cls(
                    type=properties["type"],
                    type_name=properties["name"],
                    id=action_id,
                    zones=self.zones)
            
            return actions

        def _create_zone_action(
                action: Action,
                action_id: int
                ):
            """
            Create action object.

            Args:
                action (Action): Action class.
                action_id (int): Action number.

            Returns:
                Action: An Action object.
            """
            
            return action(
                type=action.type,
                type_name = action.name,
                zone = action_id,
                zone_name = self.zones[action_id],
                action_id = action_id,
                assets=self.assets,
                zones=self.zones)

        if list_of_actions is None or len(list_of_actions) == 0:
            raise ValueError("List of actions cannot be None or empty. Please provide a list of actions to create the action set.")

        actions = {}

        for scope in ActionScope:
            actions[scope.value] = {}
        
        for action in list_of_actions:
            actions[action.scope.value][action.type] = {}

            # Create global actions
            if action.scope.value == ActionScope.GLOBAL.value:
                actions[action.scope.value][action.type] = _create_global_actions(action)
                
            # Create zone actions
            elif action.scope.value == ActionScope.ZONE.value:
                # Create an action for each zone            
                for action_id in range(len(self.zones)):
                    actions[action.scope.value][action.type][action_id] = _create_zone_action(action, action_id)

        # Create a flattened list of actions so we can access them by index
        flatenned_actions = []
        for scope in actions.keys():
            for action_type in actions[scope].keys():
                for action_id, action in actions[scope][action_type].items():
                    flatenned_actions.append(action)

        return actions, flatenned_actions

    def get_action_by_scope_type_id(
            self: object, 
            scope: ActionScope,
            type: int,
            id: int):
        """
        Get an action object by a scope, type and id.

        Args:
            scope (ActionScope): Scope of the action.
            type (int): Action type.
            id (int): Zone id.

        Returns:
            Action: An Action object refering to action id and zone id.
        """

        return self.actions[scope][type][id]

    def get_action_by_index(
            self: object,
            index: int) -> Action:
        """
        Get an action object by its index in the action set.
        """

        return self.actions_flatten[index]

    def get_available_types(
            self: object) -> list[tuple[ActionScope, int]]:
        """
        Get available types of action.
        
        Returns:
            list: Available types of actions.
        """

        # Get the types of global actions
        types = []
        for action_scope in self.actions.keys():
            for type in self.actions[action_scope].keys():
                action_descriptor = (action_scope, type)
                types.append(action_descriptor)

        return types
    
    def get_action_space(
            self: object) -> Any:
        """
        Determine the action space of the action set.
        
        Returns:
            Any: Action space of the action set.
        """

        assert hasattr(self, 'actions'), "Actions attribute is missing in the ActionSet object. Actions should be instanciated before calling this method."

        scopes = self.actions.keys()
        
        number_global_action_types = len(self.actions[ActionScope.GLOBAL.value].keys())
        number_zone_action_types = len(self.actions[ActionScope.ZONE.value].keys())
        
        if number_global_action_types == 0 and number_zone_action_types == 0:
            raise ValueError("No actions available in the action set. Please create actions before calling this method.")

        elif number_global_action_types > 0 and number_zone_action_types > 0:
            raise ValueError("ActionSet currently supports only one scope of actions (i.e., actions need to be either `Global` or `Zone`). Please provide a single scope of actions when defining actions.")

        elif number_global_action_types > 0 and number_zone_action_types == 0:
            # Count the number of global actions. The number of each type of actions may change, so we need to iterate through all the types of actions                
            count = 0
            for action_type in self.actions[ActionScope.GLOBAL.value].keys():
                count += len(self.actions[ActionScope.GLOBAL.value][action_type])

            return count
        
        elif number_global_action_types == 0 and number_zone_action_types > 0:
            # Count the number of zone actions. The number of each type of actions depends only on the number of zones and number.
            count_types = len(self.actions[ActionScope.ZONE.value].keys())
            count_zones = len(self.zones)

            return [count_types] * count_zones

        else:
            raise ValueError("1ActionSet currently supports only one scope of actions (i.e., actions need to be either `Global` or `Zone`). Please provide a single scope of actions when defining actions.")

    def get_valid_action_mask(
            self: object,
            list_of_active_actions: list[Action],
            **kwargs
            ) -> np.ndarray:
        """
        Get a mask of valid actions that can be applied in the environment.
        
        Args:
            list_of_active_actions (list): A list of currently active actions in the environment.

        Returns:
            np.ndarray: A mask of valid actions that can be applied in the environment.
        """
        
        number_global_action_types = len(self.actions[ActionScope.GLOBAL.value].keys())
        number_zone_action_types = len(self.actions[ActionScope.ZONE.value].keys())

        if number_global_action_types == 0 and number_zone_action_types == 0:
            raise ValueError("No actions available in the action set. Please create actions before calling this method.")

        elif number_global_action_types > 0 and number_zone_action_types > 0:
            raise ValueError("ActionSet currently supports only one scope of actions (i.e., actions need to be either `Global` or `Zone`). Please provide a single scope of actions when defining actions.")

        # If only GlobalActions are available
        elif number_global_action_types > 0 and number_zone_action_types == 0:
            
            # Initialize n available action mask (1 = available, 0 = taken). Size should be (number of actions)
            available_actions = []
            #count = 0
            for action_type in self.actions[ActionScope.GLOBAL.value].keys():
                # count += len(self.actions[ActionScope.GLOBAL.value][action_type])

                for action in self.actions[ActionScope.GLOBAL.value][action_type].values():
                    # Check if the action is active
                    if action.available:
                        available_actions.append(1.)
                    else:
                        available_actions.append(0.)

            # Convert the list to a numpy array
            available_actions = np.array(available_actions)

            return available_actions

        # If only ZoneActions are available
        elif number_global_action_types == 0 and number_zone_action_types > 0:
            # Initialize an available action mask (1 = available, 0 = taken). Size should be (number of zones, number of action types)
            count_types = len(self.actions[ActionScope.ZONE.value].keys())
            count_zones = len(self.zones)
            available_actions = np.ones((count_zones, count_types))

            # Mask out active actions
            for action in list_of_active_actions:
                if action.active:
                    available_actions[action.id, action.type] = 0

            # Return the available actions mask
            return available_actions
        
        else:
            raise ValueError("ActionSet currently supports only one scope of actions (i.e., actions need to be either `Global` or `Zone`). Please provide a single scope of actions when defining actions.")
         