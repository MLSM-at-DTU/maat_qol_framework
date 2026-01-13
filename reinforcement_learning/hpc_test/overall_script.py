import random 
import numpy as np
random.seed(42)
np.random.seed(42)
import sys, os
# sys.path.append(os.path.expanduser(os.path.join("~", "maat_rl_intro")))
sys.path.append("/mnt/project/")
import maat.world as world
import maat.transport as transport
import maat.events as events
import maat.reward as reward
import maat.actions as actions

import argparse
import yaml
from rich.console import Console
from typing import Callable, Dict, List, Optional, Tuple, Type, Union
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import wandb
from wandb.integration.sb3 import WandbCallback
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch
import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
import multiprocessing as mp



class GNNActor(nn.Module):
    def __init__(self, in_channels, hidden_size=64, act_dim=10, num_actions=8):
        super().__init__()
        self.in_channels = in_channels
        self.act_dim = act_dim
        self.conv1 = GCNConv(in_channels, in_channels)
        self.lin1 = nn.Linear(in_channels, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, num_actions)  # logits per node

    def forward(self, state, edge_index):
        out = F.relu(self.conv1(state, edge_index))
        x = out + state
        x = x.reshape(-1, self.act_dim, self.in_channels)
        x = F.relu(self.lin1(x))
        x = F.relu(self.lin2(x))
        x = self.lin3(x)  # (batch, 10, 8)
        x = x.view(x.shape[0], -1)  # flatten to (batch, 80)
        return x 


class GNNVF(nn.Module):
    def __init__(self, in_channels, hidden_size=64, act_dim=10):
        super().__init__()
        self.act_dim = act_dim
        self.in_channels = in_channels
        self.conv1 = GCNConv(in_channels, in_channels)
        self.lin1 = nn.Linear(in_channels, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, 1)
    
    def forward(self, state, edge_index):
        out = F.relu(self.conv1(state, edge_index))
        x = out + state
        x = x.reshape(-1, self.act_dim, self.in_channels)
        x = th.sum(x, dim=1)
        x = F.relu(self.lin1(x))
        x = F.relu(self.lin2(x))
        x = self.lin3(x).squeeze(-1)
        return x


class CustomNetwork(nn.Module):
    """
    Custom network for policy and value function.
    It receives as input the features extracted by the feature extractor.

    :param feature_dim: dimension of the features extracted with the features_extractor (e.g. features from a CNN)
    :param last_layer_dim_pi: (int) number of units for the last layer of the policy network
    :param last_layer_dim_vf: (int) number of units for the last layer of the value network
    """

    def __init__(
        self,
        feature_dim: int,
        last_layer_dim_pi,
        last_layer_dim_vf,
        num_regions: int = 10,
        num_modes: int = 3,
        num_actions: int = 8,
        edge_index: Optional[th.Tensor] = None,
        reward_components: Optional[List[str]] = None,
    ):
        super(CustomNetwork, self).__init__()

        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf
        self.num_regions = num_regions
        self.num_modes = num_modes
        self.num_actions = num_actions
        self.edge_index = edge_index
        self.reward_components = reward_components if reward_components is not None else []

        # Compute network input dimension
        n_inputs = 2 # year and rain
        n_inputs += num_modes  # zone_water_depth
        n_inputs += (num_modes * (num_actions-1)) # zone modifiers
        if reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.WellbeingQualityOfLife.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.WellbeingFGTGravity.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.WellbeingFGTCumulative.value in self.reward_components:
            n_inputs += num_modes
        if reward.RewardComponentName.ActionsDirectCost.value in self.reward_components:
            n_inputs += 1
        if reward.RewardComponentName.ActionsMaintenanceCost.value in self.reward_components:
            n_inputs += 1

        self.policy_net = GNNActor(in_channels=n_inputs, hidden_size=last_layer_dim_pi, act_dim=num_regions, num_actions=num_actions)
        self.value_net = GNNVF(in_channels=n_inputs, hidden_size=last_layer_dim_vf, act_dim=num_regions)
        
    def features_to_graph(
        self, obs):
        """
        Convert a flattened 1D observation into a PyG Data or Batch,
        """
        # Ensure float type
        obs = obs.float()
        
        # If it's a single observation (1D), make it a batch of size 1
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)  # shape => (batch=1, obs_dim)

        batch_graphs = []
        for obs_vector in obs:  # iterate over the batch dimension
            obs_vector = obs_vector.flatten()
            
            # 1) Extract global scalars
            year_array = th.full((self.num_regions, 1), obs_vector[0], device=obs.device)
            rain_array = th.full((self.num_regions, 1), obs_vector[1], device=obs.device)
            idx = 2 # Keep a running index into obs_vector

            # 2) Extract zone_water_depth (num_regions * num_modes)
            zone_water_depth = obs_vector[idx : idx + self.num_regions * self.num_modes]
            zone_water_depth = zone_water_depth.view(self.num_modes, self.num_regions).T
            idx += self.num_regions * self.num_modes

            # 3) Extract travel delays (num_regions * num_modes)
            if reward.RewardComponentName.ImpactTransportIndirectDelays.value in self.reward_components:
                travel_delays = obs_vector[idx : idx + self.num_regions * self.num_modes]
                travel_delays = travel_delays.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes

            # 4) Extract travel delays (num_regions * num_modes)
            if reward.RewardComponentName.ImpactTransportIndirectNoTravel.value in self.reward_components:
                indirect_notravel = obs_vector[idx : idx + self.num_regions * self.num_modes]
                indirect_notravel = indirect_notravel.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes

            # 5) Extract direct damage infrastructure (num_regions * num_modes)
            if reward.RewardComponentName.ImpactTransportDirectInfrastructure.value in self.reward_components:
                direct_damage_infrastructure = obs_vector[idx : idx + self.num_regions * self.num_modes]
                direct_damage_infrastructure = direct_damage_infrastructure.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes

            # 6) Extract quality of life 
            if reward.RewardComponentName.WellbeingQualityOfLife.value in self.reward_components:
                quality_of_life = obs_vector[idx : idx + self.num_regions * self.num_modes]
                quality_of_life = quality_of_life.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes
            
            # 6) Extract quality of life 
            if reward.RewardComponentName.WellbeingFGTGravity.value in self.reward_components:
                fgt_gravity = obs_vector[idx : idx + self.num_regions * self.num_modes]
                fgt_gravity = fgt_gravity.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes
            
            # 6) Extract quality of life 
            if reward.RewardComponentName.WellbeingFGTCumulative.value in self.reward_components:
                fgt_cumulative = obs_vector[idx : idx + self.num_regions * self.num_modes]
                fgt_cumulative = fgt_cumulative.view(self.num_modes, self.num_regions).T
                idx += self.num_regions * self.num_modes

            # 7) Extract direct action cost (num_regions)
            if reward.RewardComponentName.ActionsDirectCost.value in self.reward_components:
                direct_action_cost = obs_vector[idx : idx + self.num_regions].view(self.num_regions, 1)
                idx += self.num_regions

            # 8) Extract maintenance cost (num_regions)
            if reward.RewardComponentName.ActionsMaintenanceCost.value in self.reward_components:
                maintenance_cost = obs_vector[idx : idx + self.num_regions].view(self.num_regions, 1)
                idx += self.num_regions

            # 9) Extract zone modifiers (num_regions * num_modes * num_actions)
            zone_modifiers = obs_vector[idx : idx + self.num_regions * self.num_modes * (self.num_actions-1)]
            zone_modifiers = zone_modifiers.view(self.num_modes, self.num_regions, (self.num_actions-1)).permute(1, 0, 2)
            zone_modifiers = zone_modifiers.reshape(self.num_regions, self.num_modes * (self.num_actions-1))
            idx += self.num_regions * self.num_modes * (self.num_actions-1)

            # Now combine them into node features per region
            # example: 
            #   - year, rain repeated for each region
            #   - zone_water_depth (shape [num_regions, num_modes])
            #   - zone_modifiers flattened to shape [num_regions, num_modes * num_actions]
            #   - if you also have travel_delays, you'd do the same
            
            # Optionally flatten zone_water_depth:
            # zone_water_depth = zone_water_depth.view(num_regions, -1)
            
            # Concatenate everything into a single node feature matrix, shape => [num_regions, feat_dim]
            # Dynamically build the list of node features to concatenate
            node_features_list = [year_array, rain_array, zone_water_depth]
            if 'travel_delays' in locals():
                node_features_list.append(travel_delays)
            if 'indirect_notravel' in locals():
                node_features_list.append(indirect_notravel)
            if 'direct_damage_infrastructure' in locals():
                node_features_list.append(direct_damage_infrastructure)
            if 'fgt_gravity' in locals():
                node_features_list.append(fgt_gravity)
            if 'fgt_cumulative' in locals():
                node_features_list.append(fgt_cumulative)
            if 'quality_of_life' in locals():
                node_features_list.append(quality_of_life)
            if 'direct_action_cost' in locals():
                node_features_list.append(direct_action_cost)
            if 'maintenance_cost' in locals():
                node_features_list.append(maintenance_cost)
            node_features_list.append(zone_modifiers)
            node_features = th.cat(node_features_list, dim=1)

            # Create a PyG Data object
            graph = Data(x=node_features, edge_index=self.edge_index)
            batch_graphs.append(graph)

        # Combine all single graphs into a Batch if you have a multi-batch input
        batch_graph = Batch.from_data_list(batch_graphs).to(self.edge_index.device)
        return batch_graph

    def forward_actor(self, features) -> th.Tensor:#
        if not isinstance(features, (Data, Batch)):
            features = self.features_to_graph(features)
        return self.policy_net(features.x, features.edge_index)

    def forward_critic(self, features) -> th.Tensor:

        if not isinstance(features, (Data, Batch)):
            features = self.features_to_graph(features)
        return self.value_net(features.x, features.edge_index)
    
    def forward(self, features) -> Tuple[th.Tensor, th.Tensor]:
        """
        :return: (th.Tensor, th.Tensor) latent_policy, latent_value of the specified network.
            If all layers are shared, then ``latent_policy == latent_value``
        """
        if not isinstance(features, (Data, Batch)):
            features = self.features_to_graph(features)
        #print(features.edge_index.shape)
        return self.policy_net(features.x, features.edge_index), self.value_net(features.x, features.edge_index)


class CustomActorCriticPolicy(MaskableActorCriticPolicy):
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Callable[[float], float],
        net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        *args,
        **kwargs,
    ):
        self.edge_index = kwargs.pop("edge_index", None)
        self.num_regions = kwargs.pop("num_regions", 10)
        self.reward_components = kwargs.pop("reward_components", None)
        self.num_actions = kwargs.pop("num_actions", 8)
        self.num_modes = kwargs.pop("num_modes", 3)

        super(CustomActorCriticPolicy, self).__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            # Pass remaining arguments to base class
            *args,
            **kwargs,
        )
        # Disable orthogonal initialization
        self.ortho_init = False

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        :param lr_schedule: Learning rate schedule
            lr_schedule(1) is the initial learning rate
        """
        self._build_mlp_extractor()

        self.action_net = nn.Identity()
        self.value_net = nn.Identity()

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )

        print("✅ Actor and Value net overwritten")

    def extract_features(
        self,
        obs,
        features_extractor: Optional[nn.Module] = None
    ) -> Union[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        # Bypass default SB3 preprocessing
        # Just return the obs as-is, assuming it's already a Data or Batch
        return obs
    
    def _build_features_extractor(self) -> None:
        # Skip any feature extraction, since GNN gets full graph Data object
        self.features_extractor = nn.Identity()
        
    def _build_mlp_extractor(self) -> None:
        #self.share_features_extractor = False  # <--- important!
        self.mlp_extractor = CustomNetwork(self.features_dim, 
                                           last_layer_dim_pi=128, # 128
                                           last_layer_dim_vf=128, # 128
                                           edge_index=self.edge_index, 
                                           num_regions=self.num_regions, 
                                           num_modes=self.num_modes,
                                           num_actions=self.num_actions,
                                           reward_components=self.reward_components)
        self.latent_dim_pi = self.mlp_extractor.latent_dim_pi
        self.latent_dim_vf = self.mlp_extractor.latent_dim_vf

        print("✅ Custom MLP extractor built")


class ValueLoggingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose=verbose)

    def _on_step(self) -> bool:
        # If you have no need to do anything at each step, just return True
        return True

    def _on_rollout_end(self):
        values = self.model.rollout_buffer.values.copy()
        mean_val = values.mean()
        self.logger.record("rollout/mean_value", mean_val)


def make_env(rank, cfg):
    def _init():
        import random 
        import numpy as np
        # Use rank-based seeding for environment diversity
        seed = 42 + rank
        random.seed(seed)
        np.random.seed(seed)

        env = world.BasicEnvironment(
            assets_types=instantiate(cfg.env['assets_types']),
            render_mode=cfg.env['render_mode'],
            event_types=instantiate(cfg.env['event_types']),
            event_properties=instantiate(cfg.env['event_properties']),
            case_study=instantiate(cfg.env['case_study']),
            episode_time_steps=cfg.env['episode_time_steps'],
            periods_per_time_step=cfg.env['periods_per_time_step'],
            transport_network_type=instantiate(cfg.env['transport_network_type']),
            transport_modes=instantiate(cfg.env['transport_modes']),
            transport_pois_in_accessibility=instantiate(cfg.env['transport_pois_in_accessibility']),
            fgt_parameters=instantiate(cfg.env['fgt_parameters']),
            rl_reward_components=instantiate(cfg.env['rl_reward_components']),
            rl_actions=instantiate(cfg.env['rl_actions']),  
            use_gp_surrogate=cfg.env['use_gp_surrogate'],
            rank=rank)

        _, _ = env.reset()
        
        env = Monitor(env)
        print(f"Env {rank} created ✅")
        return env
    
    return _init
    

class TrainingMetricsCallback(BaseCallback):
    """Callback to log training-specific metrics"""
    def __init__(self, venv=None, **kwargs):
        super().__init__(**kwargs)
        self.step = 0
        self.venv = venv

        self.episode_rewards = []
        self.episode_lengths = []      

    def _on_step(self) -> bool:
        # Log learning rate
        if hasattr(self.model, 'lr_schedule'):
            current_lr = self.model.lr_schedule(self.model._current_progress_remaining)
            self.logger.record("train/learning_rate", current_lr)
        
        return True

    def _on_training_start(self) -> None:
        """Called at the beginning of training"""
        pass

    def _on_rollout_start(self) -> None:
        """Called before collecting rollouts"""
        pass

    def _on_rollout_end(self):
        """Called after collecting rollouts."""
        super()._on_rollout_end()

        # Value function diagnostics
        values = self.model.rollout_buffer.values.copy()
        returns = self.model.rollout_buffer.returns.copy()
        advantages = self.model.rollout_buffer.advantages.copy()
        
        self.logger.record("rollout/value_mean", values.mean())
        self.logger.record("rollout/value_std", values.std())
        self.logger.record("rollout/value_min", values.min())
        self.logger.record("rollout/value_max", values.max())
        
        # Returns diagnostics
        self.logger.record("rollout/returns_mean", returns.mean())
        self.logger.record("rollout/returns_std", returns.std())
        self.logger.record("rollout/returns_min", returns.min())
        self.logger.record("rollout/returns_max", returns.max())
        
        # Value function accuracy
        self.logger.record("rollout/value_error_mean", (values - returns).mean())
        self.logger.record("rollout/value_error_std", (values - returns).std())
        self.logger.record("rollout/value_error_abs_mean", np.abs(values - returns).mean())
        
        # Advantage diagnostics (key for policy updates)
        self.logger.record("rollout/advantages_mean", advantages.mean())
        self.logger.record("rollout/advantages_std", advantages.std())
        self.logger.record("rollout/advantages_min", advantages.min())
        self.logger.record("rollout/advantages_max", advantages.max())
        
        # Policy entropy (exploration measure)
        if hasattr(self.model, 'policy') and hasattr(self.model.policy, 'get_distribution'):
            obs = self.model.rollout_buffer.observations[0]  # Get first batch
            if obs is not None:
                try:
                    with th.no_grad():
                        distribution = self.model.policy.get_distribution(obs[:100])  # Sample subset
                        entropy = distribution.entropy().mean()
                        self.logger.record("rollout/policy_entropy", entropy)
                except:
                    pass  # Skip if error occurs
        
        # Action distribution (check if policy is diverse)
        actions = self.model.rollout_buffer.actions.copy()
        
        # Handle MultiDiscrete action spaces
        if hasattr(self.model.action_space, 'nvec'):
            # MultiDiscrete space - total possible actions is product of all dimensions
            total_possible_actions = np.prod(self.model.action_space.nvec)
            # Flatten actions for analysis
            actions_flat = actions.reshape(-1, actions.shape[-1])
            # Convert multi-discrete actions to unique identifiers
            action_ids = []
            for action in actions_flat:
                action_id = 0
                multiplier = 1
                for i in reversed(range(len(action))):
                    action_id += action[i] * multiplier
                    multiplier *= self.model.action_space.nvec[i]
                action_ids.append(action_id)
            actions_for_analysis = np.array(action_ids)
        else:
            # Regular Discrete space
            total_possible_actions = self.model.action_space.n
            actions_for_analysis = actions.flatten()
        
        unique_actions, counts = np.unique(actions_for_analysis, return_counts=True)
        action_probs = counts / len(actions_for_analysis)
        action_entropy = -np.sum(action_probs * np.log(action_probs + 1e-8))
        self.logger.record("rollout/action_entropy", action_entropy)
        self.logger.record("rollout/unique_actions_ratio", len(unique_actions) / total_possible_actions)
        
        # Reward distribution
        rewards = self.model.rollout_buffer.rewards.copy().flatten()
        self.logger.record("rollout/reward_mean", rewards.mean())
        self.logger.record("rollout/reward_std", rewards.std())
        self.logger.record("rollout/reward_min", rewards.min())
        self.logger.record("rollout/reward_max", rewards.max())
        self.logger.record("rollout/positive_reward_ratio", (rewards > 0).mean())
        self.logger.record("rollout/negative_reward_ratio", (rewards < 0).mean())
        
        self.step += self.model.n_steps


class SaveCheckpointCallback(BaseCallback):
    """Callback to save model and environment checkpoints."""
    def __init__(self, venv=None, save_freq=5000, save_path="./ckpt", ckpt_name = '1_hop', **kwargs):
        super().__init__(**kwargs)
        self.step = 0
        self.venv = venv
        self.save_freq = save_freq
        self.save_path = save_path
        self.ckpt_name = ckpt_name

        self.episode_rewards = []
        self.episode_lengths = [] 

    def _on_step(self) -> bool:
        """ If you have no need to do anything at each step, just return True
        """        
        return True

    def _on_rollout_end(self):

        # Save model periodically
        if self.step % self.save_freq < self.model.n_steps:
            save_file = os.path.join(self.save_path, f"ppo_maskable_gnn_{self.step}_{self.ckpt_name}.zip")
            self.model.save(save_file)
            self.venv.save(os.path.join(self.save_path, f"ppo_maskable_gnn_vecnormalize_{self.step}_{self.ckpt_name}.pkl"))

        self.step += self.model.n_steps


@hydra.main(version_base=None, config_path="configs/", config_name="config")
def main(cfg: DictConfig):

    console = Console()
    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.wandb.name,
        config=OmegaConf.to_container(cfg, resolve=True) if cfg.wandb.config_log else None,
        sync_tensorboard=cfg.wandb.sync_tensorboard
    )

    with console.status("Creating environments..."):
        env_starting_index = cfg.training.env_starting_index
        env_total_number_environments = cfg.training.env_total_number_environments
        mp.set_start_method("spawn", force=True)
        env = SubprocVecEnv([make_env(i, cfg) for i in range(env_starting_index,env_starting_index+env_total_number_environments)])
    console.print("Creating environments ✅")

    # Vectorizing environments
    print("Vectorizing environments...")
    venv = VecNormalize(
        env,
        norm_obs=True,        # still centre / scale observations
        norm_reward=False,    # disable since you're already scaling in environment
        clip_obs=10.0,        # use default clipping to avoid extreme values
        clip_reward=10.0,     # keep clipping even without normalization
        training=True,        # keep updating running mean / var for observations
    )
    print("Vectorizing environments ✅")

    edge_index = venv.get_attr('edge_index')[0]
    edge_index = th.tensor(edge_index, dtype=th.long).to("cpu")
    num_regions = len(venv.get_attr('taz_zones_ids')[0])
    num_modes = len(venv.get_attr('transport_modes')[0])
    num_actions = len(venv.get_attr('rl_actions')[0])
    reward_components = venv.get_attr('model_reward')[0].components_names
    print(f"Number of regions in the environment: {num_regions}")
    print(f"Number of transport modes: {num_modes}")
    print(f"Number of actions: {num_actions}")
    print(f"Edge index shape: {edge_index.shape}")
    print(f"Reward components: {reward_components}")
    
    print('Starting the model for learning...')
    model = MaskablePPO(
        CustomActorCriticPolicy, 
        venv, 
        policy_kwargs={"edge_index": edge_index, 
                       "num_regions": num_regions,
                       "num_actions": num_actions,
                       "num_modes": num_modes,
                       "reward_components": reward_components}, 
        verbose=cfg.training.verbose, 
        device=cfg.training.device,
        n_steps=cfg.training.n_steps, 
        n_epochs=cfg.training.n_epochs, 
        batch_size=cfg.training.batch_size, 
        ent_coef=cfg.training.ent_coef,
        target_kl=cfg.training.target_kl,
        tensorboard_log=os.path.join(cfg.training.tensorboard_log, cfg.wandb.name)) 
    print("Starting the model for learning ✅")

    if cfg.training.continue_training:
        
        vecnorm_path = os.path.join(".", "ckpt", "ppo_maskable_gnn_vecnormalize_{}.pkl".format(cfg.wandb.name))
        venv = VecNormalize.load(vecnorm_path, venv)
        # Important: Set to training mode again
        venv.training = True
        venv.norm_reward = False  # Keep consistent with initial training
        print(f"VecNormalize loaded from {vecnorm_path} ✅")

        print("Continuing training from previous checkpoint...")
        model_path = os.path.join(".", "ckpt", "ppo_maskable_gnn_ckpt_name_{}.zip".format(cfg.wandb.name))
        model = MaskablePPO(
            CustomActorCriticPolicy, 
            venv, 
            policy_kwargs={"edge_index": edge_index, 
                           "num_regions": num_regions,
                           "num_actions": num_actions,
                           "num_modes": num_modes,
                           "reward_components": reward_components}, 
            verbose=cfg.training.verbose, 
            device=cfg.training.device,
            n_steps=cfg.training.n_steps, 
            n_epochs=cfg.training.n_epochs, 
            batch_size=cfg.training.batch_size, 
            ent_coef=cfg.training.ent_coef,
            target_kl=cfg.training.target_kl,
            tensorboard_log=os.path.join(cfg.training.tensorboard_log, cfg.wandb.name)
            ).load(model_path, device=cfg.training.device) 
        
        model.set_env(venv)

        print(f"Model loaded from {model_path} ✅")

    # Training the model
    print("Starting training now. Training for {} timesteps...".format(cfg.training.total_timesteps))
    try: 
        # Create multiple callbacks
        checkpoint_callback = SaveCheckpointCallback(verbose=1, venv=venv, ckpt_name=cfg.wandb.name)
        training_callback = TrainingMetricsCallback(verbose=2, venv=venv)
        callback_list = CallbackList([checkpoint_callback, training_callback])
        
        model.learn(cfg.training.total_timesteps,
                    callback=callback_list, 
                    progress_bar=True, 
                    log_interval=1,
                    reset_num_timesteps=False)
        
        if cfg.training.continue_training:
            model.save(f"./ckpt/ppo_maskable_gnn_ckpt_name_{cfg.wandb.name}_{cfg.training.continued_training_name}.zip")
            venv.save(f"./ckpt/ppo_maskable_gnn_vecnormalize_{cfg.wandb.name}_{cfg.training.continued_training_name}.pkl")
            print('learning finished')
            run.finish()
        else:
            model.save(f"./ckpt/ppo_maskable_gnn_ckpt_name_{cfg.wandb.name}.zip")
            venv.save(f"./ckpt/ppo_maskable_gnn_vecnormalize_{cfg.wandb.name}.pkl")
            print('learning finished')
            run.finish()

    except KeyboardInterrupt:
        print("Training interrupted. Saving model...")
        if cfg.training.continue_training:
            pass
        else:
            model.save(f"./ckpt/ppo_maskable_gnn_ckpt_name_{cfg.wandb.name}.zip")
            venv.save(f"./ckpt/ppo_maskable_gnn_vecnormalize_{cfg.wandb.name}.pkl")
            run.finish()

    

if __name__ == "__main__":
    main()