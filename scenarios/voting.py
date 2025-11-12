#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
from typing import Callable, Dict

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

import vmas
from vmas.simulator.core import Agent, Entity, Line, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import Color, ScenarioUtils, X, Y


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.n_agents = kwargs.pop("n_agents", 3)
        self.shared_rew = kwargs.pop("shared_rew", False)

        self.comms_range = kwargs.pop("comms_range", 0.0)
        self.lidar_range = kwargs.pop("lidar_range", 0.2)
        self.agent_radius = kwargs.pop("agent_radius", 0.025)
        self.xdim = kwargs.pop("xdim", 1)
        self.ydim = kwargs.pop("ydim", 1)
        self.grid_spacing = kwargs.pop("grid_spacing", 0.05)

        self.n_gaussians = kwargs.pop("n_gaussians", 3)
        self.cov = kwargs.pop("cov", 0.05)
        self.collisions = kwargs.pop("collisions", True)
        self.spawn_same_pos = kwargs.pop("spawn_same_pos", False)
        self.norm = kwargs.pop("norm", True)
        
        # Topology visualization parameters
        self.topology_view = kwargs.pop("topology_view", "average")
        supported_views = ["average", "single", "overlay"]
        if self.topology_view not in supported_views:
            raise ValueError(
                f"Unsupported topology_view: {self.topology_view}. "
                f"Supported views: {supported_views}"
            )
        
        self.topology_agent_index = kwargs.pop("topology_agent_index", 0)
        if not isinstance(self.topology_agent_index, int):
            raise ValueError("topology_agent_index must be an integer")
        if self.topology_agent_index < 0 or self.topology_agent_index >= self.n_agents:
            raise ValueError(
                f"topology_agent_index must be in range [0, {self.n_agents}), "
                f"got {self.topology_agent_index}"
            )
        
        # Aggregation method for computing outcome position
        self.aggregation_method = kwargs.pop("aggregation_method", "mean")
        supported_methods = ["mean", "centroid", "median", "geometric_median", "weighted_mean", "min", "max"]
        if self.aggregation_method not in supported_methods:
            raise ValueError(
                f"Unsupported aggregation_method: {self.aggregation_method}. "
                f"Supported methods: {supported_methods}"
            )
        
        # Handle weights for weighted_mean
        if self.aggregation_method == "weighted_mean":
            aggregation_weights = kwargs.pop("aggregation_weights", None)
            if aggregation_weights is None:
                # Default to uniform weights, expand to batch dimension
                uniform_weights = torch.ones(self.n_agents, device=device, dtype=torch.float32) / self.n_agents
                self.aggregation_weights = uniform_weights.unsqueeze(0).expand(batch_dim, -1)
            else:
                # Convert to tensor if needed and ensure correct shape
                if not isinstance(aggregation_weights, torch.Tensor):
                    aggregation_weights = torch.tensor(aggregation_weights, device=device, dtype=torch.float32)
                # Ensure shape is (n_agents,) or (batch_dim, n_agents)
                if aggregation_weights.dim() == 1:
                    if len(aggregation_weights) != self.n_agents:
                        raise ValueError(f"aggregation_weights must have length {self.n_agents}, got {len(aggregation_weights)}")
                    # Expand to batch dimension if needed
                    self.aggregation_weights = aggregation_weights.unsqueeze(0).expand(batch_dim, -1)
                elif aggregation_weights.dim() == 2:
                    if aggregation_weights.shape != (batch_dim, self.n_agents):
                        raise ValueError(
                            f"aggregation_weights must have shape ({batch_dim}, {self.n_agents}), "
                            f"got {aggregation_weights.shape}"
                        )
                    self.aggregation_weights = aggregation_weights
                else:
                    raise ValueError("aggregation_weights must be 1D or 2D tensor")
                # Normalize weights to sum to 1 for each batch dimension
                self.aggregation_weights = self.aggregation_weights / self.aggregation_weights.sum(dim=-1, keepdim=True)
        else:
            self.aggregation_weights = None
        
        ScenarioUtils.check_kwargs_consumed(kwargs)

        assert not (self.spawn_same_pos and self.collisions)
        assert (self.xdim / self.grid_spacing) % 1 == 0 and (
            self.ydim / self.grid_spacing
        ) % 1 == 0
        self.covs = (
            [self.cov] * self.n_gaussians if isinstance(self.cov, float) else self.cov
        )
        assert len(self.covs) == self.n_gaussians

        self.plot_grid = False
        self.visualize_semidims = False
        self.n_x_cells = int((2 * self.xdim) / self.grid_spacing)
        self.n_y_cells = int((2 * self.ydim) / self.grid_spacing)
        self.max_pdf = torch.zeros((batch_dim, self.n_agents), device=device, dtype=torch.float32)
        self.alpha_plot: float = 0.5

        self.agent_xspawn_range = 0 if self.spawn_same_pos else self.xdim
        self.agent_yspawn_range = 0 if self.spawn_same_pos else self.ydim
        self.x_semidim = self.xdim - self.agent_radius
        self.y_semidim = self.ydim - self.agent_radius

        # Make world
        world = World(
            batch_dim,
            device,
            x_semidim=self.x_semidim,
            y_semidim=self.y_semidim,
        )
        entity_filter_agents: Callable[[Entity], bool] = lambda e: isinstance(e, Agent)
        for i in range(self.n_agents):
            agent = Agent(
                name=f"agent_{i}",
                render_action=True,
                collide=self.collisions,
                shape=Sphere(radius=self.agent_radius),
                sensors=(
                    [
                        Lidar(
                            world,
                            angle_start=0.05,
                            angle_end=2 * torch.pi + 0.05,
                            n_rays=12,
                            max_range=self.lidar_range,
                            entity_filter=entity_filter_agents,
                        ),
                    ]
                    if self.collisions
                    else None
                ),
            )

            world.add_agent(agent)

        # Per-agent Gaussian structures: locs[agent_idx][gaussian_idx]
        self.locs = [
            [
                torch.zeros((batch_dim, world.dim_p), device=device, dtype=torch.float32)
                for _ in range(self.n_gaussians)
            ]
            for _ in range(self.n_agents)
        ]
        # Per-agent covariance matrices: cov_matrices[agent_idx][gaussian_idx]
        self.cov_matrices = [
            [
                torch.tensor(
                    [[cov, 0], [0, cov]], dtype=torch.float32, device=device
                ).expand(batch_dim, world.dim_p, world.dim_p)
                for cov in self.covs
            ]
            for _ in range(self.n_agents)
        ]
        
        # Set agent colors to match their topology colormaps
        self._set_agent_colors(world, device)

        return world

    def reset_world_at(self, env_index: int = None):
        # Generate per-agent Gaussian locations
        for agent_idx in range(self.n_agents):
            for gaussian_idx in range(self.n_gaussians):
                x = torch.zeros(
                    (1,) if env_index is not None else (self.world.batch_dim, 1),
                    device=self.world.device,
                    dtype=torch.float32,
                ).uniform_(-self.xdim, self.xdim)
                y = torch.zeros(
                    (1,) if env_index is not None else (self.world.batch_dim, 1),
                    device=self.world.device,
                    dtype=torch.float32,
                ).uniform_(-self.ydim, self.ydim)
                new_loc = torch.cat([x, y], dim=-1)
                if env_index is None:
                    self.locs[agent_idx][gaussian_idx] = new_loc
                else:
                    self.locs[agent_idx][gaussian_idx][env_index] = new_loc

        # Create per-agent Gaussian distributions
        self.gaussians = [
            [
                MultivariateNormal(
                    loc=loc,
                    covariance_matrix=cov_matrix,
                )
                for loc, cov_matrix in zip(self.locs[agent_idx], self.cov_matrices[agent_idx])
            ]
            for agent_idx in range(self.n_agents)
        ]

        if env_index is None:
            self.max_pdf[:] = 0
        else:
            self.max_pdf[env_index] = 0
        self.nomrlize_pdf(env_index=env_index)

        for agent in self.world.agents:
            agent.set_pos(
                torch.cat(
                    [
                        torch.zeros(
                            (
                                (1, 1)
                                if env_index is not None
                                else (self.world.batch_dim, 1)
                            ),
                            device=self.world.device,
                            dtype=torch.float32,
                        ).uniform_(-self.agent_xspawn_range, self.agent_xspawn_range),
                        torch.zeros(
                            (
                                (1, 1)
                                if env_index is not None
                                else (self.world.batch_dim, 1)
                            ),
                            device=self.world.device,
                            dtype=torch.float32,
                        ).uniform_(-self.agent_yspawn_range, self.agent_yspawn_range),
                    ],
                    dim=-1,
                ),
                batch_index=env_index,
            )

    def sample(
        self,
        pos,
        agent_index: int,
        norm: bool = True,
    ):
        out_of_bounds = (
            (pos[:, X] < -self.xdim)
            + (pos[:, X] > self.xdim)
            + (pos[:, Y] < -self.ydim)
            + (pos[:, Y] > self.ydim)
        )
        pos[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
        pos[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        v = torch.stack(
            [gaussian.log_prob(pos).exp() for gaussian in self.gaussians[agent_index]],
            dim=-1,
        ).sum(-1)
        if norm:
            v = v / self.max_pdf[:, agent_index]

        v[out_of_bounds] = 0

        return v

    def sample_single_env(
        self,
        pos,
        env_index,
        agent_index: int,
        norm: bool = True,
    ):
        pos = pos.view(-1, self.world.dim_p)

        out_of_bounds = (
            (pos[:, X] < -self.xdim)
            + (pos[:, X] > self.xdim)
            + (pos[:, Y] < -self.ydim)
            + (pos[:, Y] > self.ydim)
        )
        pos[:, X].clamp_(-self.x_semidim, self.x_semidim)
        pos[:, Y].clamp_(-self.y_semidim, self.y_semidim)

        pos = pos.unsqueeze(1).expand(pos.shape[0], self.world.batch_dim, 2)

        v = torch.stack(
            [gaussian.log_prob(pos).exp() for gaussian in self.gaussians[agent_index]],
            dim=-1,
        ).sum(-1)[:, env_index]
        if norm:
            v = v / self.max_pdf[env_index, agent_index]

        v[out_of_bounds] = 0

        return v

    def nomrlize_pdf(self, env_index: int = None):
        xpoints = torch.arange(
            -self.xdim, self.xdim, self.grid_spacing, device=self.world.device
        )
        ypoints = torch.arange(
            -self.ydim, self.ydim, self.grid_spacing, device=self.world.device
        )
        for agent_idx in range(self.n_agents):
            if env_index is not None:
                ygrid, xgrid = torch.meshgrid(ypoints, xpoints, indexing="ij")
                pos = torch.stack((xgrid, ygrid), dim=-1).reshape(-1, 2)
                sample = self.sample_single_env(pos, env_index, agent_index=agent_idx, norm=False)
                self.max_pdf[env_index, agent_idx] = sample.max()
            else:
                for x in xpoints:
                    for y in ypoints:
                        pos = torch.tensor(
                            [x, y], device=self.world.device, dtype=torch.float32
                        ).repeat(self.world.batch_dim, 1)
                        sample = self.sample(pos, agent_index=agent_idx, norm=False)
                        self.max_pdf[:, agent_idx] = torch.maximum(self.max_pdf[:, agent_idx], sample)

    def _compute_outcome_pos(self, agent_positions: Tensor) -> Tensor:
        """
        Compute aggregate outcome position using the specified aggregation method.
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            
        Returns:
            Outcome position tensor of shape (batch_dim, 2)
        """
        method = self.aggregation_method
        
        if method == "mean" or method == "centroid":
            return agent_positions.mean(dim=0)
        
        elif method == "median":
            return agent_positions.median(dim=0)[0]
        
        elif method == "geometric_median":
            # Weiszfeld algorithm for geometric median (L1 median)
            # Initialize with mean
            outcome_pos = agent_positions.mean(dim=0)  # Shape: (batch_dim, 2)
            max_iterations = 50
            tolerance = 1e-6
            epsilon = 1e-8  # Small epsilon to avoid division by zero
            
            for _ in range(max_iterations):
                # Compute distances from current estimate to all agent positions
                # outcome_pos: (batch_dim, 2), agent_positions: (n_agents, batch_dim, 2)
                # We need to compute distances for each batch and agent
                diff = agent_positions - outcome_pos.unsqueeze(0)  # (n_agents, batch_dim, 2)
                distances = torch.linalg.vector_norm(diff, dim=-1)  # (n_agents, batch_dim)
                
                # Handle case where distance is zero (estimate equals agent position)
                distances = torch.clamp(distances, min=epsilon)
                
                # Compute weights: 1 / distance
                weights = 1.0 / distances  # (n_agents, batch_dim)
                
                # Compute new estimate: sum(agent_pos / dist) / sum(1 / dist)
                # weights: (n_agents, batch_dim), agent_positions: (n_agents, batch_dim, 2)
                weighted_sum = (agent_positions * weights.unsqueeze(-1)).sum(dim=0)  # (batch_dim, 2)
                weight_sum = weights.sum(dim=0, keepdim=True)  # (1, batch_dim)
                new_outcome_pos = weighted_sum / weight_sum  # (batch_dim, 2)
                
                # Check convergence
                change = torch.linalg.vector_norm(new_outcome_pos - outcome_pos, dim=-1)  # (batch_dim,)
                if (change < tolerance).all():
                    break
                
                outcome_pos = new_outcome_pos
            
            return outcome_pos
        
        elif method == "weighted_mean":
            # Weighted average using aggregation_weights
            # self.aggregation_weights: (batch_dim, n_agents) or (1, n_agents) if expanded
            # agent_positions: (n_agents, batch_dim, 2)
            if self.aggregation_weights.dim() == 1:
                # Expand if needed
                weights = self.aggregation_weights.unsqueeze(0).expand(agent_positions.shape[1], -1)
            else:
                weights = self.aggregation_weights  # (batch_dim, n_agents)
            
            # Reshape for broadcasting: (batch_dim, n_agents, 1)
            weights = weights.unsqueeze(-1)  # (batch_dim, n_agents, 1)
            
            # Transpose agent_positions to (batch_dim, n_agents, 2) for easier broadcasting
            agent_positions_t = agent_positions.transpose(0, 1)  # (batch_dim, n_agents, 2)
            
            # Compute weighted sum: (batch_dim, n_agents, 2) * (batch_dim, n_agents, 1) -> (batch_dim, n_agents, 2)
            weighted_sum = (agent_positions_t * weights).sum(dim=1)  # (batch_dim, 2)
            # Weights already normalized, so we can just use the sum
            return weighted_sum
        
        elif method == "min":
            return agent_positions.min(dim=0)[0]
        
        elif method == "max":
            return agent_positions.max(dim=0)[0]
        
        else:
            # Fallback to mean (should not reach here due to validation)
            return agent_positions.mean(dim=0)

    def reward(self, agent: Agent) -> Tensor:
        is_first = self.world.agents.index(agent) == 0
        if is_first:
            # Compute aggregate outcome point using specified aggregation method
            agent_positions = torch.stack([a.state.pos for a in self.world.agents], dim=0)
            outcome_pos = self._compute_outcome_pos(agent_positions)  # Shape: (batch_dim, 2)
            
            # Sample each agent's topology at the common outcome point
            for agent_idx, a in enumerate(self.world.agents):
                a.sample = self.sample(
                    outcome_pos, agent_index=agent_idx, norm=self.norm
                )
            self.sampling_rew = torch.stack(
                [a.sample for a in self.world.agents], dim=-1
            ).sum(-1)

        return self.sampling_rew if self.shared_rew else agent.sample

    def observation(self, agent: Agent) -> Tensor:
        agent_index = self.world.agents.index(agent)
        observations = [
            agent.state.pos,
            agent.state.vel,
            agent.sensors[0].measure(),
        ]

        for delta in [
            [self.grid_spacing, 0],
            [-self.grid_spacing, 0],
            [0, self.grid_spacing],
            [0, -self.grid_spacing],
            [-self.grid_spacing, -self.grid_spacing],
            [self.grid_spacing, -self.grid_spacing],
            [-self.grid_spacing, self.grid_spacing],
            [self.grid_spacing, self.grid_spacing],
        ]:
            pos = agent.state.pos + torch.tensor(
                delta,
                device=self.world.device,
                dtype=torch.float32,
            )
            sample = self.sample(
                pos,
                agent_index=agent_index,
            ).unsqueeze(-1)
            observations.append(sample)

        return torch.cat(
            observations,
            dim=-1,
        )

    def info(self, agent: Agent) -> Dict[str, Tensor]:
        return {"agent_sample": agent.sample}

    def density_for_plot(self, env_index):
        def f(x):
            if self.topology_view == "single":
                # Return only the specified agent's topology
                return self.sample_single_env(
                    torch.tensor(x, dtype=torch.float32, device=self.world.device),
                    env_index=env_index,
                    agent_index=self.topology_agent_index,
                )
            else:
                # Average all agents' topologies for consensus visualization
                samples = []
                for agent_idx in range(self.n_agents):
                    sample = self.sample_single_env(
                        torch.tensor(x, dtype=torch.float32, device=self.world.device),
                        env_index=env_index,
                        agent_index=agent_idx,
                    )
                    samples.append(sample)
                # Average across all agents
                avg_sample = torch.stack(samples, dim=0).mean(dim=0)
                return avg_sample

        return f

    def _get_colormaps(self):
        """
        Get the list of colormaps for agent topology visualization.
        Returns both base matplotlib colormaps and custom colormaps.
        """
        from matplotlib.colors import LinearSegmentedColormap
        import matplotlib.pyplot as plt
        
        # Base color-based colormaps from matplotlib
        base_colormaps = [
            'Greens', 'Oranges', 'Blues', 'Reds', 'Purples', 
            'YlOrBr', 'Greys', 'pink', 'copper', 'bone'
        ]
        
        # Create additional custom colormaps for more distinct colors
        custom_colors = [
            # Teal variations
            ['#e0f7fa', '#b2ebf2', '#4dd0e1', '#00acc1', '#006064'],
            # Brown variations
            ['#efebe9', '#d7ccc8', '#a1887f', '#6d4c41', '#3e2723'],
            # Lime variations
            ['#f1f8e9', '#dcedc8', '#aed581', '#689f38', '#33691e'],
            # Indigo variations
            ['#e8eaf6', '#c5cae9', '#7986cb', '#3f51b5', '#1a237e'],
            # Amber variations
            ['#fff8e1', '#ffecb3', '#ffc107', '#ff8f00', '#e65100'],
            # Deep Purple variations
            ['#ede7f6', '#d1c4e9', '#9575cd', '#5e35b1', '#311b92'],
            # Light Blue variations
            ['#e1f5fe', '#b3e5fc', '#03a9f4', '#0277bd', '#01579b'],
            # Deep Orange variations
            ['#fbe9e7', '#ffccbc', '#ff5722', '#d84315', '#bf360c'],
            # Cyan variations
            ['#e0f7fa', '#b2ebf2', '#00bcd4', '#0097a7', '#006064'],
            # Emerald variations
            ['#e8f5e9', '#c8e6c9', '#81c784', '#4caf50', '#1b5e20'],
            # Magenta variations
            ['#fce4ec', '#f8bbd0', '#f48fb1', '#c2185b', '#880e4f'],
            # Navy variations
            ['#e3f2fd', '#90caf9', '#2196f3', '#1565c0', '#0d47a1'],
            # Olive variations
            ['#f9fbe7', '#f0f4c3', '#cddc39', '#827717', '#558b2f'],
            # Maroon variations
            ['#ffebee', '#ffcdd2', '#e91e63', '#c2185b', '#880e4f'],
            # Turquoise variations
            ['#e0f2f1', '#b2dfdb', '#26a69a', '#00695c', '#004d40'],
        ]
        
        # Create custom colormaps from color lists
        custom_colormaps = []
        for i, colors in enumerate(custom_colors):
            cmap_name = f'custom_{i}'
            custom_colormaps.append(LinearSegmentedColormap.from_list(cmap_name, colors))
        
        # Combine base and custom colormaps
        all_colormaps = []
        for cmap_name in base_colormaps:
            all_colormaps.append(plt.get_cmap(cmap_name))
        all_colormaps.extend(custom_colormaps)
        
        return all_colormaps
    
    def _get_color_from_colormap(self, cmap, value=0.75):
        """
        Extract a representative RGB color from a colormap.
        
        Args:
            cmap: Matplotlib colormap object
            value: Value between 0 and 1 to sample from the colormap (default 0.75 for mid-high intensity)
            
        Returns:
            Tuple of (r, g, b) values in range [0, 1]
        """
        rgba = cmap(value)
        # Convert to tuple to ensure it can be unpacked properly
        return tuple(rgba[:3])  # Return RGB as tuple, ignore alpha
    
    def _set_agent_colors(self, world, device):
        """
        Set agent colors to match their topology colormaps.
        Only applies when topology_view is 'overlay' or 'single'.
        """
        if self.topology_view in ["overlay", "single"]:
            all_colormaps = self._get_colormaps()
            
            for agent_idx, agent in enumerate(world.agents):
                if self.topology_view == "overlay":
                    cmap = all_colormaps[agent_idx % len(all_colormaps)]
                else:  # single mode
                    cmap = all_colormaps[self.topology_agent_index % len(all_colormaps)]
                    # Only color the selected agent in single mode
                    if agent_idx != self.topology_agent_index:
                        continue
                
                # Get representative color from colormap (use 0.75 for good visibility)
                rgb = self._get_color_from_colormap(cmap, value=0.75)
                
                # Create a custom color wrapper that can be unpacked and indexed
                # vmas does *self.color[env_index] or *self.color, so we need it to be unpackable
                # The color should be a tuple/list that can be unpacked with *
                color_tuple = tuple(rgb)  # Direct tuple of (r, g, b) values
                
                # Store as a list that can be indexed per environment
                # For batching, we'll use the same color for all environments
                color_list = [color_tuple] * world.batch_dim
                
                class ColorWrapper:
                    def __init__(self, color_list):
                        self.colors = color_list
                    
                    def __getitem__(self, idx):
                        # Return tuple that can be unpacked: *color_wrapper[env_index]
                        return self.colors[idx]
                    
                    def __iter__(self):
                        # Allow unpacking directly: *color_wrapper
                        # This returns an iterator over the first color (r, g, b)
                        return iter(self.colors[0])
                
                color_wrapper = ColorWrapper(color_list)
                
                # Set the color property (vmas uses u_color for agent rendering)
                if hasattr(agent, 'u_color'):
                    agent.u_color = color_wrapper
                elif hasattr(agent, 'color'):
                    agent.color = color_wrapper

    def density_for_plot_single_agent(self, env_index, agent_index: int):
        """
        Helper method that returns a function for a specific agent's topology.
        
        Args:
            env_index: Environment index
            agent_index: Index of the agent whose topology to plot
            
        Returns:
            Function that takes position x and returns the agent's topology value
        """
        def f(x):
            return self.sample_single_env(
                torch.tensor(x, dtype=torch.float32, device=self.world.device),
                env_index=env_index,
                agent_index=agent_index,
            )
        return f

    def extra_render(self, env_index: int = 0):
        from vmas.simulator import rendering
        from vmas.simulator.rendering import render_function_util

        # Topology visualization based on topology_view mode
        geoms = []
        
        if self.topology_view == "overlay":
            # Overlay mode: render each agent's topology with distinct colormaps
            # Note: render_function_util doesn't support custom colormaps per agent,
            # so all heatmaps will use the default colormap. However, agent colors
            # will still match their assigned colormaps for visual distinction.
            overlay_alpha = self.alpha_plot / self.n_agents
            
            for agent_idx in range(self.n_agents):
                geom = render_function_util(
                    f=self.density_for_plot_single_agent(env_index=env_index, agent_index=agent_idx),
                    plot_range=(self.xdim, self.ydim),
                    cmap_alpha=overlay_alpha,
                )
                geoms.append(geom)
        elif self.topology_view == "single":
            # Single mode: render only the specified agent's topology
            geom = render_function_util(
                f=self.density_for_plot_single_agent(env_index=env_index, agent_index=self.topology_agent_index),
                plot_range=(self.xdim, self.ydim),
                cmap_alpha=self.alpha_plot,
            )
            geoms.append(geom)
        else:
            # Average mode (default): render averaged topology
            geom = render_function_util(
                f=self.density_for_plot(env_index=env_index),
                plot_range=(self.xdim, self.ydim),
                cmap_alpha=self.alpha_plot,
            )
            geoms.append(geom)

        # Communication lines
        for i, agent1 in enumerate(self.world.agents):
            for j, agent2 in enumerate(self.world.agents):
                if j <= i:
                    continue
                agent_dist = torch.linalg.vector_norm(
                    agent1.state.pos - agent2.state.pos, dim=-1
                )
                if agent_dist[env_index] <= self.comms_range:
                    color = Color.BLACK.value
                    line = rendering.Line(
                        (agent1.state.pos[env_index]),
                        (agent2.state.pos[env_index]),
                        width=1,
                    )
                    xform = rendering.Transform()
                    line.add_attr(xform)
                    line.set_color(*color)
                    geoms.append(line)

        # Perimeter
        for i in range(4):
            geom = Line(
                length=2
                * ((self.ydim if i % 2 == 0 else self.xdim) - self.agent_radius)
                + self.agent_radius * 2
            ).get_geometry()
            xform = rendering.Transform()
            geom.add_attr(xform)

            xform.set_translation(
                (
                    0.0
                    if i % 2
                    else (
                        self.x_semidim + self.agent_radius
                        if i == 0
                        else -self.x_semidim - self.agent_radius
                    )
                ),
                (
                    0.0
                    if not i % 2
                    else (
                        self.y_semidim + self.agent_radius
                        if i == 1
                        else -self.y_semidim - self.agent_radius
                    )
                ),
            )
            xform.set_rotation(torch.pi / 2 if not i % 2 else 0.0)
            color = Color.BLACK.value
            if isinstance(color, torch.Tensor) and len(color.shape) > 1:
                color = color[env_index]
            geom.set_color(*color)
            geoms.append(geom)

        return geoms


if __name__ == "__main__":
    env = vmas.make_env(
        scenario=Scenario(),
        num_envs=1,
        device="cpu",
        continuous_actions=True,
        max_steps=500,
        # Scenario specific arguments
        n_agents=3,
        shared_rew=False,
        topology_view="overlay",
        topology_agent_index=0,
        aggregation_method="mean",
        # aggregation_weights=None,
        # alpha_plot=0.5,
    )

    for i in range(500):
        # Generate random actions: list of tensors, one per agent
        # Each tensor has shape (num_envs, action_dim) = (1, 2) for 2D velocity
        actions = [
            torch.randn((1, 2), device=env.device) * 0.1
            for _ in range(env.n_agents)
        ]
        env.step(actions)
        env.render(
            mode="human",
            env_index=0,
        )