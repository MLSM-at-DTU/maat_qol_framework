#!python
"""
Defines the reinforcement learning reward.
"""

import numpy as np
import pandas as pd
from enum import Enum
from omegaconf import ListConfig

class RewardComponentName(Enum):
    """
    Components of the reinforcement learning reward function.
    """

    # Impacts on transport
    ImpactTransportDirectInfrastructure = "transport_direct_infrastructure"
    """
    Impact on transport: impacts on the transport network due to direct damage.
    """
    ImpactTransportIndirectNoTravel = "transport_indirect_notravel"
    """
    Impact on transport: impacts on the transport network due to indirect effects of no travel.
    """
    ImpactTransportIndirectDelays = "transport_indirect_delays"
    """
    Impact on transport: impacts on the transport network due to indirect effects of delays.
    """

    # Actions
    ActionsDirectCost = "actions_direct_cost"
    """
    Actions direct cost: direct costs of the actions taken.
    """
    ActionsMaintenanceCost = "actions_maintenance_cost"
    """
    Actions maintenance cost: maintenance costs of the actions taken.
    """

    # Quality of Life
    WellbeingQualityOfLife = "wellbeing_quality_of_life"
    """
    Impact on wellbeing: impacts on the wellbeing due to quality of life.
    """

    # FGT - gravity-based (i.e. FGT based on a gravity accessibility model)
    WellbeingFGTGravity = "wellbeing_FGT_gravity"
    """
    Impact on wellbeing: impacts on wellbeing based on Foster-Greer-Thorbecke poverty measures, based on a gravity-based accessibility model.
    """

    # FGT - cumulative (i.e. FGT based on a cumulative accessibility model)
    WellbeingFGTCumulative = "wellbeing_FGT_cumulative"
    """
    Impact on wellbeing: impacts on wellbeing based on Foster-Greer-Thorbecke poverty measures, based on a cumulative accessibility model.
    """


class RewardComponent(object):
    """
    A class to represent a component of the reward function in the MAAT environment.
    
    Attributes:
        beta (float): The scaling factor for the reward component.
        name (str): The name of the reward component.
        normalize_range (tuple): A tuple defining the scaling range (min_range, max_range).
        history (dict): A dictionary to store the history of impacts for each time step.
        value (float): The current value of the reward component.
        reward (float): The computed reward for the component.
    """
    
    def __init__(self, beta: float, name: RewardComponentName, normalize_range: tuple = None, scaling_alpha: float = None):
        """
        Initializes the RewardComponent with a scaling factor, name, and optional scaling range.
        
        Args:
            beta (float): The scaling factor for the reward component.
            name (RewardComponentName): The name of the reward component.
            normalize_range (tuple, optional): A tuple defining the scaling range (min_range, max_range).
            scaling_alpha (float, optional): A scaling factor for the reward component. Defaults to None.
        """
        
        # Check the inputs to ensure they meet the expected criteria
        self.check_inputs(beta, name, normalize_range, scaling_alpha)

        # Set the attributes of the reward component
        self.beta = beta
        self.normalize_range = normalize_range
        self.scaling_alpha = scaling_alpha
        self.name = name.value
        self.history = {}

        # Initialize the component reward to zero
        self.value = 0.
        self.reward = 0.
        
    def check_inputs(self, 
                     beta: float, 
                     name: RewardComponentName,
                     normalize_range: tuple,
                     scaling_alpha: float):
        """
        Checks the inputs for the reward component.
        
        Args:
            beta (float): The scaling factor for the reward component.
            name (RewardComponentName): The name of the reward component.
            scaled (tuple): A tuple defining the scaling range (min_range, max_range) or None.
            scaling_alpha (float): A scaling factor for the reward component.
        
        Raises:
            AssertionError: If the inputs do not meet the expected criteria.
        """
        assert isinstance(beta, float) or isinstance(beta, int), "Beta must be a number (int or float)."

        assert normalize_range is None or (
            isinstance(normalize_range, (tuple, list)) and
            len(normalize_range) == 2 and
            (isinstance(normalize_range[0], (float, int))) and
            (isinstance(normalize_range[1], (float, int)))
        ), "Scaled must be a tuple of two numbers (min_range, max_range) or None."
        
        assert scaling_alpha is None or isinstance(scaling_alpha, float) or isinstance(scaling_alpha, int), "Scaling alpha must be a number (float, int) or None."

        assert name in list(RewardComponentName), f"Invalid reward component {name}. Must be one of {list(RewardComponentName)}"

    def __str__(self):
        return f"{self.name} (beta={self.beta}, normalized={self.normalize_range}, scaling_alpha={self.scaling_alpha})"
    
    def __repr__(self):
        return f"{self.name} (beta={self.beta}, normalized={self.normalize_range}, scaling_alpha={self.scaling_alpha})"
    
    def scale(self, value: float) -> float:
        """
        Scales the value based on the previously defined scaling alpha.
        If no scaling range is defined, returns the value as is.

        Args:
            value (float): The value to be scaled.

        Returns:
            float: The scaled value if scaling range is defined, otherwise the original value.
        """
        return self.scaling_alpha * value

    def normalize(self, value: float) -> float:
        """
        Normalizes the value based on the defined scaling range.
        If no scaling range is defined, returns the value as is.

        Args:
            value (float): The value to be scaled.
        Returns:
            float: The scaled value if scaling range is defined, otherwise the original value.
        """

        # If a scaling range is defined, scale the value
        if self.normalize_range is not None:
            # Ranges to scale the value
            # Assuming self.scaled is a tuple (min_range, max_range)
            min_range = self.normalize_range[0]
            max_range = self.normalize_range[1]

            value_scaled = (value - min_range) / (max_range - min_range)
            return value_scaled
        
        # If no scaling range is defined, return the value as is
        else:
            return value

    def update(self, 
               time_step: int,
               period: int,
               impacts: dict) -> float:
        """
        Updates the value of the reward component based on the impacts for a given time step and period.

        Args:
            time_step (int): The current time step in the simulation.
            period (int): The current period within the time step.
            impacts (dict): A dictionary containing the impacts for the current time step.

        Returns:
            float: The computed reward for the component.
        """
        assert self.name in impacts, f"Impacts must contain the key {self.name.value}."

        # Save the current impacts in the history
        self.history[time_step] = impacts

        # Calculate the value based on the impacts for the given time step and period. 
        # If normalization range is defined, normalize the value. 
        # If scaling alpha is defined, scale the value.
        # If neither is defined, return the raw sum of impacts.
        if self.normalize_range is not None:
            self.value = self.normalize(np.nan_to_num(impacts[self.name][period, :], nan=0.0).sum())
        elif self.scaling_alpha is not None:
            self.value = self.scale(np.nan_to_num(impacts[self.name][period, :], nan=0.0).sum())
        else:
            self.value = np.nan_to_num(impacts[self.name][period, :], nan=0.0).sum()

        # Compute the component reward given its value and beta
        self.reward = self.beta * self.value

        return self.reward

    def reset(self):
        """
        Resets the value and reward of the component to zero and clears the history.
        """
        self.value = 0.
        self.reward = 0.
        self.history = {}


class RewardModel(object):
    """
    A class to represent a reward model for the MAAT environment.
    
    Attributes:
        components (list): A list of RewardComponent instances.
        components_names (list): A list of names of the reward components.
        reward (float): The total reward for the current time step and period.
        cumulative_reward (float): The cumulative reward across all time steps and periods.
        reward_history (pd.DataFrame): A DataFrame to store the history of rewards for each component.
    """
    
    def __init__(self, components: list[RewardComponent], n_time_steps: int = 1, n_periods: int = 1):
        """
        Initializes the RewardModel with a list of reward components.
        
        Args:
            components (list[RewardComponent]): A list of RewardComponent instances.
            n_time_steps (int): The number of time steps in the simulation.
            n_periods (int): The number of periods within each time step.
        """
        
        # Initialize the reward model with the provided components
        self.check_inputs(components, n_time_steps, n_periods)
        
        self.components = components
        self.components_names = [component.name for component in components]
        self.reward = 0
        self.cumulative_reward = 0

        # Create the reward history DataFrame with MultiIndex for time steps and periods and columns for each component
        self.reward_history = pd.DataFrame(0., 
                                           index=pd.MultiIndex.from_product([range(n_time_steps), range(n_periods)], names=["time_step", "period"]), 
                                           columns=[component.name for component in components])
    
    def check_inputs(self,
                     components: list[RewardComponent],
                     n_time_steps: int = 1,
                     n_periods: int = 1):
        """
        Checks the inputs for the reward model.
        Args:
            components (list[RewardComponent]): A list of RewardComponent instances.
            n_time_steps (int): The number of time steps in the simulation.
            n_periods (int): The number of periods within each time step.
        Raises:
            AssertionError: If the inputs do not meet the expected criteria.
        """
        assert isinstance(components, (list, ListConfig)) and all(isinstance(c, RewardComponent) for c in components), \
            "Components must be a list of RewardComponent instances."
        assert isinstance(n_time_steps, int) and n_time_steps > 0, \
            "Number of time steps must be a positive integer."
        assert isinstance(n_periods, int) and n_periods > 0, \
            "Number of periods must be a positive integer."

    def update(self, 
               time_step: int,
               period: int,
               impacts: dict) -> float:
        """
        Updates the reward model based on the impacts for a given time step and period.
        
        Args:
            time_step (int): The current time step in the simulation.
            period (int): The current period within the time step.
            impacts (dict): A dictionary containing the impacts for the current time step.

        Returns:
            float: The total reward for the current time step and period.
        """
        # Reset total reward for this update
        self.total_reward = 0.

        # Update each component and accumulate the total reward
        for component in self.components:
            # Update the component with the current time step, period, and impacts and get the component's reward
            component_reward = component.update(time_step, period, impacts)
            
            # Store the reward for the current time step, period, and component
            self.reward_history.loc[(time_step, period), component.name] = component_reward
        
        # Add the component's reward to the total reward
        self.reward = np.sum(self.reward_history.loc[time_step, period].values)

        # Update cumulative reward
        self.cumulative_reward = np.sum(self.reward_history.values)

        # Return the current reward for this update
        return self.reward
    
    def get_reward_time_step(self, time_step: int) -> float:
        """
        Returns the total reward for the current time step.

        Args:
            time_step (int): A time step in the simulation.
        
        Returns:
            float: The total reward for a time step.
        """

        assert time_step in self.reward_history.index.get_level_values('time_step'), \
            f"Invalid time step {time_step}. Must be within the range of defined time steps."

        # Return the total reward accumulated from all components for the specified time step
        return np.sum(self.reward_history.loc[time_step, :].values)
    
    def get_reward_period(self, time_step: int, period: int) -> float:
        """
        Returns the reward for the specified time step and period.
        
        Args:
            time_step (int): The current time step in the simulation.
            period (int): The current period within the time step.
        
        Returns:
            float: The reward for the time step and period.
        """

        assert (time_step, period) in self.reward_history.index, \
            f"Invalid time step {time_step} and period {period}. Must be within the range of defined time steps and periods."

        # Return the total reward accumulated from all components for the specified time step
        return np.sum(self.reward_history.loc[time_step, period].values)
    
    def reset(self):
        """
        Resets the total reward and cumulative reward to zero.
        """
        self.reward = 0
        self.cumulative_reward = 0
        self.reward_history.loc[:] = 0.
        
        # Reset each component's history
        for component in self.components:
            component.reset()

