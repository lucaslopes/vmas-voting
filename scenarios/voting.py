"""
Multi-Agent Reinforcement Learning (MARL) scenario for collective decision-making through
emergent convergence. Agents "dance" in a 2D preference space, each with a known Gaussian
mixture preference distribution. Through their movements and interactions, agents collectively
determine an aggregate outcome position (via mean, median, or other aggregation methods).

The goal is to observe whether agents can converge to an ideal outcome point (e.g., Nash
equilibrium, maximin, or other social choice solutions) through decentralized learning.

While this scenario operates in a 2D space with known preference distributions, the underlying
hypothesis is that if this MARL approach successfully converges to ideal outcomes in this
simplified setting, it may also work in realistic conditions: N-dimensional preference spaces
with private (unknown) preference distributions. The 2D case serves as a proof-of-concept that
decentralized agents can discover optimal collective decisions through local interactions.
"""

from typing import Callable, Dict
import random

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

import vmas
from vmas.simulator.core import Agent, Entity, Line, Sphere, World, Landmark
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
        
        # Negative Gaussian parameters
        self.negative_gaussian_ratio = kwargs.pop("negative_gaussian_ratio", 0.3)
        # Validate negative_gaussian_ratio
        if isinstance(self.negative_gaussian_ratio, (int, float)):
            if not (0.0 <= self.negative_gaussian_ratio <= 1.0):
                raise ValueError(f"negative_gaussian_ratio must be in [0, 1], got {self.negative_gaussian_ratio}")
        elif isinstance(self.negative_gaussian_ratio, list):
            if len(self.negative_gaussian_ratio) != self.n_agents:
                raise ValueError(
                    f"negative_gaussian_ratio list must have length {self.n_agents}, "
                    f"got {len(self.negative_gaussian_ratio)}"
                )
            if not all(0.0 <= r <= 1.0 for r in self.negative_gaussian_ratio):
                raise ValueError("All values in negative_gaussian_ratio list must be in [0, 1]")
        else:
            raise ValueError(
                f"negative_gaussian_ratio must be float or list, got {type(self.negative_gaussian_ratio)}"
            )
        
        # Gaussian magnitudes parameter
        gaussian_magnitudes = kwargs.pop("gaussian_magnitudes", None)
        if gaussian_magnitudes is not None:
            # Validate shape
            if isinstance(gaussian_magnitudes, torch.Tensor):
                if gaussian_magnitudes.dim() == 2:
                    if gaussian_magnitudes.shape != (self.n_agents, self.n_gaussians):
                        raise ValueError(
                            f"gaussian_magnitudes must have shape ({self.n_agents}, {self.n_gaussians}), "
                            f"got {gaussian_magnitudes.shape}"
                        )
                    # Expand to batch dimension
                    self.gaussian_magnitudes_provided = gaussian_magnitudes.unsqueeze(-1).expand(-1, -1, batch_dim)
                elif gaussian_magnitudes.dim() == 3:
                    if gaussian_magnitudes.shape != (self.n_agents, self.n_gaussians, batch_dim):
                        raise ValueError(
                            f"gaussian_magnitudes must have shape ({self.n_agents}, {self.n_gaussians}, {batch_dim}), "
                            f"got {gaussian_magnitudes.shape}"
                        )
                    self.gaussian_magnitudes_provided = gaussian_magnitudes
                else:
                    raise ValueError("gaussian_magnitudes must be 2D or 3D tensor")
            else:
                # Convert list/array to tensor
                gaussian_magnitudes = torch.tensor(gaussian_magnitudes, device=device, dtype=torch.float32)
                if gaussian_magnitudes.dim() == 2:
                    if gaussian_magnitudes.shape != (self.n_agents, self.n_gaussians):
                        raise ValueError(
                            f"gaussian_magnitudes must have shape ({self.n_agents}, {self.n_gaussians}), "
                            f"got {gaussian_magnitudes.shape}"
                        )
                    self.gaussian_magnitudes_provided = gaussian_magnitudes.unsqueeze(-1).expand(-1, -1, batch_dim)
                else:
                    raise ValueError("gaussian_magnitudes must be 2D array/list or tensor")
        else:
            self.gaussian_magnitudes_provided = None
        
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
        
        # Side plots for individual agent topologies
        self.show_side_plots = kwargs.pop("show_side_plots", True)
        self.side_plot_size = kwargs.pop("side_plot_size", 0.2)  # Size relative to main plot (20% default)
        self.side_plot_spacing = kwargs.pop("side_plot_spacing", 0.1)  # Spacing from main plot edges
        self.side_plot_padding = kwargs.pop("side_plot_padding", 1.2)  # Padding factor for viewport (1.2 = 20% extra, 2.0 = 100% extra)
        
        # Spacing between main plot and side plots (creates blank space)
        self.border_width = kwargs.pop("border_width", 0.03)  # Spacing/gap between main plot and side plots (reduced for tighter layout)
        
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
        
        # Outcome visualization parameters
        self.show_outcome_point = kwargs.pop("show_outcome_point", True)
        self.show_outcome_path = kwargs.pop("show_outcome_path", True)
        self.outcome_path_max_length = kwargs.pop("outcome_path_max_length", None)
        
        # Ice-like movement physics parameters (zero-gravity walking feel)
        self.ice_physics_enabled = kwargs.pop("ice_physics_enabled", True)
        self.impulse_strength = kwargs.pop("impulse_strength", 0.4)  # Multiplier for action impulses (lower = smoother, less immediate)
        self.damping_coefficient = kwargs.pop("damping_coefficient", 0.98)  # Friction (0.0-1.0, higher = less friction, more floaty)
        self.restoration_strength = kwargs.pop("restoration_strength", 0.01)  # Force pulling velocity toward zero (lower = smoother drift)
        self.max_velocity = kwargs.pop("max_velocity", None)  # Optional max velocity limit
        
        # Ideal outcome calculation parameters
        self.ideal_outcome_method = kwargs.pop("ideal_outcome_method", "maximin")
        supported_ideal_methods = ["maximin", "minimax_distance", "minimax_regret", "social_welfare", "nash", "geometric_median", "centroid", "median"]
        if self.ideal_outcome_method not in supported_ideal_methods:
            raise ValueError(
                f"Unsupported ideal_outcome_method: {self.ideal_outcome_method}. "
                f"Supported methods: {supported_ideal_methods}"
            )
        
        # Distance function parameters for price of anarchy
        self.distance_method = kwargs.pop("distance_method", "euclidean")
        supported_distance_methods = ["euclidean", "manhattan", "weighted_euclidean", "chebyshev", "minkowski"]
        if self.distance_method not in supported_distance_methods:
            raise ValueError(
                f"Unsupported distance_method: {self.distance_method}. "
                f"Supported methods: {supported_distance_methods}"
            )
        self.minkowski_p = kwargs.pop("minkowski_p", 2.0)  # Parameter for Minkowski distance
        
        # Ideal outcome visualization parameters
        self.show_ideal_outcome = kwargs.pop("show_ideal_outcome", True)
        
        # Convergence detection parameters for Nash equilibrium
        self.convergence_threshold = kwargs.pop("convergence_threshold", 0.01)  # Maximum position change to consider converged
        self.convergence_window = kwargs.pop("convergence_window", 10)  # Number of steps to check for stability
        self.equilibrium_check_interval = kwargs.pop("equilibrium_check_interval", 5)  # How often to check for equilibrium
        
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
        self.min_pdf = torch.full((batch_dim, self.n_agents), float('inf'), device=device, dtype=torch.float32)
        self.alpha_plot: float = 0.5

        self.agent_xspawn_range = 0 if self.spawn_same_pos else self.xdim
        self.agent_yspawn_range = 0 if self.spawn_same_pos else self.ydim
        self.x_semidim = self.xdim - self.agent_radius
        self.y_semidim = self.ydim - self.agent_radius
        
        # Expand world bounds to accommodate side plots if enabled
        if self.show_side_plots:
            # Calculate maximum extent needed for side plots by computing all positions
            # This ensures we account for grid-arranged plots when n_agents > 4
            max_x_extent, max_y_extent = self._calculate_side_plot_extents()
            
            # To prevent cropping from a non-square aspect ratio, make the world square
            # by using the maximum required dimension for both axes.
            max_extent = max(max_x_extent, max_y_extent)

            # Add padding factor to ensure side plots aren't cropped by viewport
            max_extent *= self.side_plot_padding

            # Expand semidims equally
            # Note: semidim is half-dimension from center, so we use max_extent directly
            # TEMPORARY: Set extreme zoom out value for testing viewport responsiveness
            # This will help us verify if VMAS uses world bounds for viewport
            self.x_semidim = max(self.x_semidim, max_extent, 10.0)  # Force to at least 10.0 for testing
            self.y_semidim = max(self.y_semidim, max_extent, 10.0)  # Force to at least 10.0 for testing

        # Make world
        world = World(
            batch_dim,
            device,
            x_semidim=self.x_semidim,
            y_semidim=self.y_semidim,
        )
        # Entity filter for Lidar: only include voting agents (first n_agents)
        # This excludes viewport anchor agents which have collide=False and would cause assertion errors
        voting_agent_names = {f"agent_{i}" for i in range(self.n_agents)}
        entity_filter_agents: Callable[[Entity], bool] = lambda e: (
            isinstance(e, Agent) and e.name in voting_agent_names
        )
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

        # Add invisible viewport anchor agents at far corners to force the viewer to zoom out
        # VMAS viewer adapts to agent positions, so we need agents (not landmarks) at the extents
        if self.show_side_plots:
            # Compute exact extent needed for side plots (without excessive padding)
            # We want just enough zoom to see all side plots, not maximum zoom
            anchors_max_x, anchors_max_y = self._calculate_side_plot_extents()
            anchors_extent = max(anchors_max_x, anchors_max_y)
            # Add only a minimal margin (2-3%) to ensure side plots are fully visible
            # Don't use side_plot_padding here as that's for world bounds, not viewport
            anchors_extent *= 1.1  # 3% margin for minimal padding
            
            # Store extent for later use
            self.viewport_extent = anchors_extent
            
            # Four corners to expand the viewer bounds
            anchor_positions = [
                (-anchors_extent, -anchors_extent),
                (-anchors_extent, anchors_extent),
                (anchors_extent, -anchors_extent),
                (anchors_extent, anchors_extent),
            ]
            
            self.viewport_anchor_agents = []
            for idx, (ax, ay) in enumerate(anchor_positions):
                # Create invisible agent with tiny radius and fully transparent color
                anchor_agent = Agent(
                    name=f"viewport_anchor_{idx}",
                    render_action=False,
                    collide=False,
                    shape=Sphere(radius=1e-6),
                )
                world.add_agent(anchor_agent)
                self.viewport_anchor_agents.append(anchor_agent)
                
                # Set position for each environment index explicitly
                pos = torch.tensor([ax, ay], device=device, dtype=torch.float32)
                for env_idx in range(batch_dim):
                    anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_idx)
        else:
            self.viewport_anchor_agents = []
            self.viewport_extent = None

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
        
        # Initialize Gaussian signs and magnitudes
        # Signs: +1 for positive (peaks), -1 for negative (valleys)
        self.gaussian_signs = []
        self.gaussian_magnitudes = []
        
        for agent_idx in range(self.n_agents):
            # Determine ratio for this agent
            if isinstance(self.negative_gaussian_ratio, (int, float)):
                ratio = self.negative_gaussian_ratio
            else:
                ratio = self.negative_gaussian_ratio[agent_idx]
            
            # Randomly assign signs based on ratio
            n_negative = int(round(ratio * self.n_gaussians))
            n_positive = self.n_gaussians - n_negative
            
            # Create list of signs: -1 for negative, +1 for positive
            signs_list = [-1] * n_negative + [1] * n_positive
            # Shuffle to randomize which Gaussians are negative
            random.shuffle(signs_list)
            
            # Convert to tensors (one per Gaussian, matching batch dimension)
            agent_signs = []
            agent_magnitudes = []
            
            for gaussian_idx in range(self.n_gaussians):
                sign = signs_list[gaussian_idx]
                # Store sign as tensor matching batch dimension
                sign_tensor = torch.full(
                    (batch_dim,), sign, device=device, dtype=torch.float32
                )
                agent_signs.append(sign_tensor)
                
                # Initialize magnitude
                if self.gaussian_magnitudes_provided is not None:
                    # Use provided magnitudes
                    magnitude = self.gaussian_magnitudes_provided[agent_idx, gaussian_idx, :]  # (batch_dim,)
                else:
                    # Generate random magnitude in range [0.5, 1.5]
                    magnitude = torch.zeros(
                        (batch_dim,), device=device, dtype=torch.float32
                    ).uniform_(0.5, 1.5)
                agent_magnitudes.append(magnitude)
            
            self.gaussian_signs.append(agent_signs)
            self.gaussian_magnitudes.append(agent_magnitudes)
        
        # Set agent colors to match their topology colormaps
        self._set_agent_colors(world, device)
        
        # Initialize outcome history storage (one list per environment)
        self.outcome_history = [[] for _ in range(batch_dim)]
        
        # Initialize velocity storage for ice physics (store previous velocities)
        # Shape: (batch_dim, n_agents, 2) for (x, y) velocities
        self.prev_velocities = torch.zeros(
            (batch_dim, self.n_agents, world.dim_p),
            device=device,
            dtype=torch.float32
        )
        
        # Initialize convergence tracking state
        # Position history: list of lists, one per environment, each containing recent position tensors
        self.position_history = [[] for _ in range(batch_dim)]
        # Convergence flags: one per environment
        self.converged = torch.zeros(batch_dim, device=device, dtype=torch.bool)
        # Convergence step: step at which equilibrium was reached (-1 if not converged)
        self.convergence_step = torch.full((batch_dim,), -1, device=device, dtype=torch.long)
        # Step counter for equilibrium checking
        self.step_count = 0
        
        # Initialize outcome position cache for info method
        self.outcome_pos_cache = None
        
        # Initialize ideal outcome position storage
        # Shape: (batch_dim, 2) for (x, y) positions
        self.ideal_outcome_pos = torch.zeros(
            (batch_dim, world.dim_p),
            device=device,
            dtype=torch.float32
        )
        
        # Initialize price of anarchy storage
        # Shape: (batch_dim,) for distance values
        self.price_of_anarchy = torch.zeros(
            (batch_dim,),
            device=device,
            dtype=torch.float32
        )

        return world

    def reset_world_at(self, env_index: int = None):
        # Clear outcome history for reset environment(s)
        if env_index is None:
            # Reset all environments
            for env_idx in range(self.world.batch_dim):
                self.outcome_history[env_idx] = []
                self.position_history[env_idx] = []
            self.converged[:] = False
            self.convergence_step[:] = -1
            self.step_count = 0
        else:
            # Reset specific environment
            self.outcome_history[env_index] = []
            self.position_history[env_index] = []
            self.converged[env_index] = False
            self.convergence_step[env_index] = -1
        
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

        # Re-initialize Gaussian signs and magnitudes on reset
        for agent_idx in range(self.n_agents):
            # Determine ratio for this agent
            if isinstance(self.negative_gaussian_ratio, (int, float)):
                ratio = self.negative_gaussian_ratio
            else:
                ratio = self.negative_gaussian_ratio[agent_idx]
            
            # Randomly assign signs based on ratio
            n_negative = int(round(ratio * self.n_gaussians))
            n_positive = self.n_gaussians - n_negative
            
            # Create list of signs: -1 for negative, +1 for positive
            signs_list = [-1] * n_negative + [1] * n_positive
            # Shuffle to randomize which Gaussians are negative
            random.shuffle(signs_list)
            
            # Update signs and magnitudes for this agent
            for gaussian_idx in range(self.n_gaussians):
                sign = signs_list[gaussian_idx]
                
                if env_index is None:
                    # Update all environments
                    self.gaussian_signs[agent_idx][gaussian_idx][:] = sign
                    # Re-initialize magnitudes if not provided
                    if self.gaussian_magnitudes_provided is None:
                        new_magnitude = torch.zeros(
                            (self.world.batch_dim,), device=self.world.device, dtype=torch.float32
                        ).uniform_(0.5, 1.5)
                        self.gaussian_magnitudes[agent_idx][gaussian_idx][:] = new_magnitude
                else:
                    # Update single environment
                    self.gaussian_signs[agent_idx][gaussian_idx][env_index] = sign
                    # Re-initialize magnitudes if not provided
                    if self.gaussian_magnitudes_provided is None:
                        new_magnitude = torch.zeros(
                            (1,), device=self.world.device, dtype=torch.float32
                        ).uniform_(0.5, 1.5)
                        self.gaussian_magnitudes[agent_idx][gaussian_idx][env_index] = new_magnitude[0]

        if env_index is None:
            self.max_pdf[:] = 0
            self.min_pdf[:] = float('inf')
        else:
            self.max_pdf[env_index] = 0
            self.min_pdf[env_index] = float('inf')
        self.nomrlize_pdf(env_index=env_index)

        # Only reset velocities for the first n_agents (voting agents)
        # Additional agents (like viewport anchors) are handled separately
        for agent_idx in range(min(len(self.world.agents), self.n_agents)):
            agent = self.world.agents[agent_idx]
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
            # Reset velocities for ice physics (only for voting agents)
            if env_index is None:
                self.prev_velocities[:, agent_idx, :] = 0.0
                agent.state.vel[:] = 0.0
            else:
                self.prev_velocities[env_index, agent_idx, :] = 0.0
                agent.state.vel[env_index] = 0.0
        
        # Maintain viewport anchor agent positions during reset
        if hasattr(self, 'viewport_anchor_agents') and self.viewport_anchor_agents and self.viewport_extent is not None:
            anchor_positions = [
                (-self.viewport_extent, -self.viewport_extent),
                (-self.viewport_extent, self.viewport_extent),
                (self.viewport_extent, -self.viewport_extent),
                (self.viewport_extent, self.viewport_extent),
            ]
            for anchor_agent, (ax, ay) in zip(self.viewport_anchor_agents, anchor_positions):
                pos = torch.tensor([ax, ay], device=self.world.device, dtype=torch.float32)
                if env_index is None:
                    for env_idx in range(self.world.batch_dim):
                        anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_idx)
                else:
                    anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_index)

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

        # Compute contributions from each Gaussian with signs and magnitudes
        contributions = []
        for gaussian_idx, gaussian in enumerate(self.gaussians[agent_index]):
            # Compute base Gaussian value
            gaussian_value = gaussian.log_prob(pos).exp()  # Shape: (batch_dim,)
            
            # Apply sign and magnitude
            sign = self.gaussian_signs[agent_index][gaussian_idx]  # Shape: (batch_dim,)
            magnitude = self.gaussian_magnitudes[agent_index][gaussian_idx]  # Shape: (batch_dim,)
            
            # Multiply by sign and magnitude
            contribution = gaussian_value * sign * magnitude  # Shape: (batch_dim,)
            contributions.append(contribution)
        
        # Sum all contributions
        v = torch.stack(contributions, dim=-1).sum(-1)  # Shape: (batch_dim,)
        
        if norm:
            # Normalize to [0, 1] range: (v - min_pdf) / (max_pdf - min_pdf)
            min_pdf = self.min_pdf[:, agent_index]  # Shape: (batch_dim,)
            max_pdf = self.max_pdf[:, agent_index]  # Shape: (batch_dim,)
            pdf_range = max_pdf - min_pdf
            # Avoid division by zero
            epsilon = 1e-8
            pdf_range = torch.clamp(pdf_range, min=epsilon)
            v = (v - min_pdf) / pdf_range
            # Clamp to [0, 1] to handle any numerical issues
            v = torch.clamp(v, min=0.0, max=1.0)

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

        # Compute contributions from each Gaussian with signs and magnitudes
        contributions = []
        for gaussian_idx, gaussian in enumerate(self.gaussians[agent_index]):
            # Compute base Gaussian value
            gaussian_value = gaussian.log_prob(pos).exp()  # Shape: (n_points, batch_dim)
            
            # Apply sign and magnitude for this environment
            sign = self.gaussian_signs[agent_index][gaussian_idx][env_index]  # Scalar
            magnitude = self.gaussian_magnitudes[agent_index][gaussian_idx][env_index]  # Scalar
            
            # Multiply by sign and magnitude
            contribution = gaussian_value * sign * magnitude  # Shape: (n_points, batch_dim)
            contributions.append(contribution)
        
        # Sum all contributions and extract the environment index
        v = torch.stack(contributions, dim=-1).sum(-1)[:, env_index]  # Shape: (n_points,)
        
        if norm:
            # Normalize to [0, 1] range: (v - min_pdf) / (max_pdf - min_pdf)
            min_pdf = self.min_pdf[env_index, agent_index]  # Scalar
            max_pdf = self.max_pdf[env_index, agent_index]  # Scalar
            pdf_range = max_pdf - min_pdf
            # Avoid division by zero
            epsilon = 1e-8
            if pdf_range < epsilon:
                pdf_range = epsilon
            v = (v - min_pdf) / pdf_range
            # Clamp to [0, 1] to handle any numerical issues
            v = torch.clamp(v, min=0.0, max=1.0)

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
                self.min_pdf[env_index, agent_idx] = sample.min()
            else:
                for x in xpoints:
                    for y in ypoints:
                        pos = torch.tensor(
                            [x, y], device=self.world.device, dtype=torch.float32
                        ).repeat(self.world.batch_dim, 1)
                        sample = self.sample(pos, agent_index=agent_idx, norm=False)
                        self.max_pdf[:, agent_idx] = torch.maximum(self.max_pdf[:, agent_idx], sample)
                        self.min_pdf[:, agent_idx] = torch.minimum(self.min_pdf[:, agent_idx], sample)

    def _calculate_side_plot_extents(self):
        """
        Calculate the maximum extents needed to accommodate all side plots.
        This matches the positioning logic in extra_render() to ensure world bounds
        are set correctly.
        
        Returns:
            tuple: (max_x_extent, max_y_extent) - maximum extent needed in each direction
        """
        if not self.show_side_plots:
            return 0.0, 0.0
        
        # Calculate side plot dimensions (matching extra_render logic)
        side_plot_dim = self.side_plot_size * max(self.xdim, self.ydim)
        side_plot_half_dim = side_plot_dim / 2
        
        # Calculate positions for side plots (matching extra_render logic)
        positions = []
        if self.n_agents >= 1:
            # Top: center at main_plot_top_edge + border_width + half_side_plot_size
            positions.append((0, self.ydim + self.border_width + side_plot_half_dim))
        if self.n_agents >= 2:
            # Right: center at main_plot_right_edge + border_width + half_side_plot_size
            positions.append((self.xdim + self.border_width + side_plot_half_dim, 0))
        if self.n_agents >= 3:
            # Bottom: center at main_plot_bottom_edge - border_width - half_side_plot_size
            positions.append((0, -self.ydim - self.border_width - side_plot_half_dim))
        if self.n_agents >= 4:
            # Left: center at main_plot_left_edge - border_width - half_side_plot_size
            positions.append((-self.xdim - self.border_width - side_plot_half_dim, 0))
        # For more agents, arrange in a grid pattern around corners
        if self.n_agents > 4:
            import math
            # Arrange remaining agents in a grid pattern
            remaining = self.n_agents - 4
            cols = math.ceil(math.sqrt(remaining))
            rows = math.ceil(remaining / cols)
            # Grid extends from edges of main plot + border + side plots
            spacing_x = (2 * self.xdim + 2 * self.border_width + 2 * side_plot_half_dim) / (cols + 1)
            spacing_y = (2 * self.ydim + 2 * self.border_width + 2 * side_plot_half_dim) / (rows + 1)
            start_x = -self.xdim - self.border_width - side_plot_half_dim
            start_y = self.ydim + self.border_width + side_plot_half_dim
            for i in range(4, self.n_agents):
                col = (i - 4) % cols
                row = (i - 4) // cols
                x = start_x + (col + 1) * spacing_x
                y = start_y - (row + 1) * spacing_y
                positions.append((x, y))
        
        # Calculate maximum extent needed
        # For each position, we need to account for the side plot half-dimension in all directions
        # The extent is the distance from center (0,0) to the furthest edge of any side plot
        max_x_extent = 0.0
        max_y_extent = 0.0
        
        for x_pos, y_pos in positions:
            # Calculate the furthest extent in each direction from center
            # For a side plot centered at (x_pos, y_pos), the furthest edge is at:
            # x: abs(x_pos) + side_plot_half_dim
            # y: abs(y_pos) + side_plot_half_dim
            x_extent = abs(x_pos) + side_plot_half_dim
            y_extent = abs(y_pos) + side_plot_half_dim
            
            # Update maximum extents
            max_x_extent = max(max_x_extent, x_extent)
            max_y_extent = max(max_y_extent, y_extent)
        
        # Ensure we also account for the main plot area itself
        # The main plot extends from -xdim to +xdim, so we need at least xdim
        max_x_extent = max(max_x_extent, self.xdim)
        max_y_extent = max(max_y_extent, self.ydim)
        
        return max_x_extent, max_y_extent

    def _apply_ice_physics(self):
        """
        Apply mini rockets physics to all agents - smooth dancing particles with continuous thrust.
        This method modifies agent velocities to simulate rocket-like momentum, minimal damping, 
        and smooth acceleration. Actions act as continuous thrust that builds momentum over time.
        
        Note: This is called in the reward method after VMAS has already updated positions
        based on actions. We need to:
        1. Compute what the velocity should be with rocket physics (thrust accumulation)
        2. Adjust positions to account for the difference between action velocity and rocket physics velocity
        3. Update velocities for the next step
        """
        if not self.ice_physics_enabled:
            # Still update prev_velocities to track state (only for voting agents)
            for agent_idx in range(min(len(self.world.agents), self.n_agents)):
                agent = self.world.agents[agent_idx]
                self.prev_velocities[:, agent_idx, :] = agent.state.vel.clone()
            return
        
        # Only apply physics to the first n_agents (voting agents)
        # Additional agents (like viewport anchors) don't use physics
        for agent_idx in range(min(len(self.world.agents), self.n_agents)):
            agent = self.world.agents[agent_idx]
            # Get current velocity (set by VMAS from actions)
            # This represents the action/impulse that was applied
            action_impulse = agent.state.vel.clone()  # Shape: (batch_dim, 2)
            
            # Get previous velocity (from last step, before ice physics was applied)
            prev_vel = self.prev_velocities[:, agent_idx, :]  # Shape: (batch_dim, 2)
            
            # Apply ice physics to compute new velocity:
            # 1. Actions add impulse to previous velocity (momentum/inertia)
            #    The action_impulse from VMAS represents the desired velocity change
            #    We add it to the previous velocity scaled by impulse_strength
            new_vel = prev_vel + action_impulse * self.impulse_strength
            
            # 2. Apply damping (friction) to reduce velocity over time
            new_vel = new_vel * self.damping_coefficient
            
            # 3. Apply restoration force (pulls velocity toward zero for stability)
            #    This creates a "centering" effect that helps agents stabilize
            restoration_force = -new_vel * self.restoration_strength
            new_vel = new_vel + restoration_force
            
            # 4. Apply maximum velocity limit if specified
            if self.max_velocity is not None:
                vel_magnitude = torch.linalg.vector_norm(new_vel, dim=-1, keepdim=True)
                # Clamp magnitude while preserving direction
                vel_magnitude_clamped = torch.clamp(vel_magnitude, max=self.max_velocity)
                # Avoid division by zero
                vel_magnitude = torch.clamp(vel_magnitude, min=1e-8)
                new_vel = new_vel * (vel_magnitude_clamped / vel_magnitude)
            
            # Adjust position to account for ice physics
            # VMAS updated position with: pos_new = pos_old + action_impulse
            # With ice physics, it should be: pos_new = pos_old + new_vel
            # So we need to adjust: pos_adjusted = pos_current - action_impulse + new_vel
            # Which simplifies to: pos_adjusted = pos_current + (new_vel - action_impulse)
            pos_adjustment = new_vel - action_impulse
            adjusted_pos = agent.state.pos + pos_adjustment
            
            # Clamp positions to main plot arena bounds (not world bounds which include side plots)
            # Account for agent radius to keep agents fully within the arena
            max_x = self.xdim - self.agent_radius
            max_y = self.ydim - self.agent_radius
            
            # Check if position would go out of bounds before clamping
            would_hit_x_min = adjusted_pos[:, X] < -max_x
            would_hit_x_max = adjusted_pos[:, X] > max_x
            would_hit_y_min = adjusted_pos[:, Y] < -max_y
            would_hit_y_max = adjusted_pos[:, Y] > max_y
            
            # Apply bounce effect when hitting boundaries (reverse and dampen velocity)
            # Use gentler bounce for smoother zero-gravity feel
            if would_hit_x_min.any() or would_hit_x_max.any():
                hit_x = would_hit_x_min | would_hit_x_max
                new_vel[hit_x, X] *= -0.3  # Reverse and dampen X velocity (gentler bounce)
            if would_hit_y_min.any() or would_hit_y_max.any():
                hit_y = would_hit_y_min | would_hit_y_max
                new_vel[hit_y, Y] *= -0.3  # Reverse and dampen Y velocity (gentler bounce)
            
            # Now clamp positions to keep agents within bounds
            adjusted_pos[:, X].clamp_(-max_x, max_x)
            adjusted_pos[:, Y].clamp_(-max_y, max_y)
            
            # Directly modify position tensor (set_pos requires batch_index which we don't need here)
            agent.state.pos[:] = adjusted_pos
            
            # Update agent velocity (will be used in next step)
            agent.state.vel[:] = new_vel
            
            # Store current velocity as previous for next step
            self.prev_velocities[:, agent_idx, :] = new_vel.clone()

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

    def _compute_outcome_gradient(self, outcome_pos: Tensor, agent_index: int) -> Tensor:
        """
        Compute gradient of agent's preference function at the outcome position.
        This indicates the direction the agent wants the outcome to move.
        
        Args:
            outcome_pos: Outcome position tensor of shape (batch_dim, 2)
            agent_index: Index of the agent whose preference gradient to compute
            
        Returns:
            Gradient tensor of shape (batch_dim, 2)
        """
        # Use finite differences to compute gradient
        epsilon = 1e-4
        device = outcome_pos.device
        
        # Compute gradient in X direction
        outcome_pos_x_plus = outcome_pos.clone()
        outcome_pos_x_plus[:, X] += epsilon
        outcome_pos_x_minus = outcome_pos.clone()
        outcome_pos_x_minus[:, X] -= epsilon
        
        value_x_plus = self.sample(outcome_pos_x_plus, agent_index=agent_index, norm=self.norm)
        value_x_minus = self.sample(outcome_pos_x_minus, agent_index=agent_index, norm=self.norm)
        grad_x = (value_x_plus - value_x_minus) / (2 * epsilon)
        
        # Compute gradient in Y direction
        outcome_pos_y_plus = outcome_pos.clone()
        outcome_pos_y_plus[:, Y] += epsilon
        outcome_pos_y_minus = outcome_pos.clone()
        outcome_pos_y_minus[:, Y] -= epsilon
        
        value_y_plus = self.sample(outcome_pos_y_plus, agent_index=agent_index, norm=self.norm)
        value_y_minus = self.sample(outcome_pos_y_minus, agent_index=agent_index, norm=self.norm)
        grad_y = (value_y_plus - value_y_minus) / (2 * epsilon)
        
        # Stack gradients
        gradient = torch.stack([grad_x, grad_y], dim=-1)  # Shape: (batch_dim, 2)
        return gradient

    def _compute_position_sensitivity(self, agent_positions: Tensor, agent_index: int) -> Tensor:
        """
        Estimate how much the aggregate outcome changes when an agent moves.
        This is the derivative of outcome position with respect to agent position.
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            agent_index: Index of the agent whose movement sensitivity to compute
            
        Returns:
            Sensitivity tensor of shape (batch_dim, 2, 2) - Jacobian matrix
            sensitivity[b, i, j] = d(outcome[b, i]) / d(agent_pos[agent_index, b, j])
        """
        epsilon = 1e-4
        device = agent_positions.device
        
        # Current outcome
        current_outcome = self._compute_outcome_pos(agent_positions)  # Shape: (batch_dim, 2)
        
        # Compute sensitivity by perturbing agent position in each direction
        sensitivity = torch.zeros(
            (agent_positions.shape[1], 2, 2),
            device=device,
            dtype=torch.float32
        )
        
        for dim in range(2):
            # Perturb agent position in dimension dim
            perturbed_positions = agent_positions.clone()
            perturbed_positions[agent_index, :, dim] += epsilon
            
            # Compute new outcome
            perturbed_outcome = self._compute_outcome_pos(perturbed_positions)  # Shape: (batch_dim, 2)
            
            # Compute derivative: d(outcome) / d(agent_pos[dim])
            sensitivity[:, :, dim] = (perturbed_outcome - current_outcome) / epsilon
        
        return sensitivity

    def _check_equilibrium(self, agent_positions: Tensor, outcome_pos: Tensor) -> Tensor:
        """
        Check if agents are at Nash equilibrium (best-response positions).
        
        At equilibrium, no agent can improve their reward by moving. This means:
        - The gradient of each agent's preference at the outcome position
        - Weighted by how much the outcome changes when they move
        - Should be near zero (no incentive to move)
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            outcome_pos: Outcome position tensor of shape (batch_dim, 2)
            
        Returns:
            Boolean tensor of shape (batch_dim,) indicating convergence for each environment
        """
        batch_dim = agent_positions.shape[1]
        device = agent_positions.device
        
        # Check position stability first (simple convergence check)
        position_stable = torch.ones(batch_dim, device=device, dtype=torch.bool)
        
        for env_idx in range(batch_dim):
            if self.converged[env_idx]:
                # Already converged, skip check
                continue
                
            # Get current positions for this environment
            current_positions = agent_positions[:, env_idx, :]  # Shape: (n_agents, 2)
            
            # Add to history
            self.position_history[env_idx].append(current_positions.clone().cpu())
            
            # Keep only recent history (convergence_window steps)
            if len(self.position_history[env_idx]) > self.convergence_window:
                self.position_history[env_idx] = self.position_history[env_idx][-self.convergence_window:]
            
            # Check if we have enough history
            if len(self.position_history[env_idx]) < self.convergence_window:
                position_stable[env_idx] = False
                continue
            
            # Compute position changes over the window
            oldest_positions = self.position_history[env_idx][0]
            newest_positions = self.position_history[env_idx][-1]
            
            # Compute maximum position change across all agents
            position_changes = torch.linalg.vector_norm(
                newest_positions - oldest_positions, dim=-1
            )  # Shape: (n_agents,)
            max_position_change = position_changes.max().item()
            
            position_stable[env_idx] = max_position_change < self.convergence_threshold
        
        # If positions are stable, check if agents are at best-response positions
        # (i.e., no agent can improve by moving)
        best_response_stable = torch.ones(batch_dim, device=device, dtype=torch.bool)
        
        for agent_idx in range(self.n_agents):
            # Compute gradient of agent's preference at outcome position
            preference_gradient = self._compute_outcome_gradient(outcome_pos, agent_idx)  # Shape: (batch_dim, 2)
            
            # Compute how outcome changes when this agent moves
            sensitivity = self._compute_position_sensitivity(agent_positions, agent_idx)  # Shape: (batch_dim, 2, 2)
            
            # The effective gradient for the agent is: sensitivity^T @ preference_gradient
            # This tells us how much the agent's reward changes when they move
            # Shape: (batch_dim, 2) = (batch_dim, 2, 2) @ (batch_dim, 2, 1) -> (batch_dim, 2)
            effective_gradient = torch.bmm(
                sensitivity,  # (batch_dim, 2, 2)
                preference_gradient.unsqueeze(-1)  # (batch_dim, 2, 1)
            ).squeeze(-1)  # (batch_dim, 2)
            
            # Compute magnitude of effective gradient
            gradient_magnitude = torch.linalg.vector_norm(effective_gradient, dim=-1)  # Shape: (batch_dim,)
            
            # Agent is at best response if gradient magnitude is small
            # (they can't significantly improve by moving)
            agent_stable = gradient_magnitude < self.convergence_threshold
            
            # Update best_response_stable: all agents must be stable
            best_response_stable = best_response_stable & agent_stable
        
        # Equilibrium reached if positions are stable AND agents are at best response
        equilibrium_reached = position_stable & best_response_stable
        
        return equilibrium_reached

    def _compute_ideal_outcome(self, agent_positions: Tensor, env_index: int = None) -> Tensor:
        """
        Compute ideal outcome position based on agent Gaussian distributions.
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            env_index: Optional environment index for single environment computation
            
        Returns:
            Ideal outcome position tensor of shape (batch_dim, 2)
        """
        method = self.ideal_outcome_method
        
        if method == "centroid":
            return agent_positions.mean(dim=0)
        
        elif method == "median":
            return agent_positions.median(dim=0)[0]
        
        elif method == "geometric_median":
            # Use existing geometric median implementation
            outcome_pos = agent_positions.mean(dim=0)  # Shape: (batch_dim, 2)
            max_iterations = 50
            tolerance = 1e-6
            epsilon = 1e-8
            
            for _ in range(max_iterations):
                diff = agent_positions - outcome_pos.unsqueeze(0)  # (n_agents, batch_dim, 2)
                distances = torch.linalg.vector_norm(diff, dim=-1)  # (n_agents, batch_dim)
                distances = torch.clamp(distances, min=epsilon)
                weights = 1.0 / distances  # (n_agents, batch_dim)
                weighted_sum = (agent_positions * weights.unsqueeze(-1)).sum(dim=0)  # (batch_dim, 2)
                weight_sum = weights.sum(dim=0, keepdim=True)  # (1, batch_dim)
                new_outcome_pos = weighted_sum / weight_sum  # (batch_dim, 2)
                change = torch.linalg.vector_norm(new_outcome_pos - outcome_pos, dim=-1)  # (batch_dim,)
                if (change < tolerance).all():
                    break
                outcome_pos = new_outcome_pos
            return outcome_pos
        
        elif method == "maximin":
            # Grid search to find point maximizing minimum utility across all agents
            # Sample points on a grid and find the one with highest minimum utility
            grid_resolution = 50
            xpoints = torch.linspace(-self.xdim, self.xdim, grid_resolution, device=self.world.device)
            ypoints = torch.linspace(-self.ydim, self.ydim, grid_resolution, device=self.world.device)
            
            best_pos = agent_positions.mean(dim=0)  # Initialize with centroid
            best_min_utility = torch.full((self.world.batch_dim,), float('-inf'), device=self.world.device)
            
            for x in xpoints:
                for y in ypoints:
                    test_pos = torch.stack([x, y], dim=-1).unsqueeze(0).expand(self.world.batch_dim, -1)  # (batch_dim, 2)
                    # Compute utility for each agent at this position
                    utilities = []
                    for agent_idx in range(self.n_agents):
                        utility = self.sample(test_pos, agent_index=agent_idx, norm=self.norm)  # (batch_dim,)
                        utilities.append(utility)
                    utilities = torch.stack(utilities, dim=0)  # (n_agents, batch_dim)
                    min_utility = utilities.min(dim=0)[0]  # (batch_dim,)
                    # Update best position where min_utility is better
                    better_mask = min_utility > best_min_utility
                    if better_mask.any():
                        best_pos[better_mask] = test_pos[better_mask]
                        best_min_utility[better_mask] = min_utility[better_mask]
            
            return best_pos
        
        elif method == "minimax_distance":
            # Point minimizing maximum distance to any agent's preferred region (Gaussian centers)
            # Find point that minimizes the maximum distance to any Gaussian center
            # Collect all Gaussian centers
            all_centers = []
            for agent_idx in range(self.n_agents):
                for gaussian_idx in range(self.n_gaussians):
                    if env_index is not None:
                        center = self.locs[agent_idx][gaussian_idx][env_index:env_index+1]  # (1, 2)
                    else:
                        center = self.locs[agent_idx][gaussian_idx]  # (batch_dim, 2)
                    all_centers.append(center)
            
            if not all_centers:
                return agent_positions.mean(dim=0)
            
            # Stack all centers: (n_centers, batch_dim, 2)
            centers = torch.stack(all_centers, dim=0)  # (n_centers, batch_dim, 2)
            
            # Use geometric median of centers as starting point
            ideal_pos = centers.mean(dim=0)  # (batch_dim, 2)
            max_iterations = 50
            tolerance = 1e-6
            epsilon = 1e-8
            
            for _ in range(max_iterations):
                diff = centers - ideal_pos.unsqueeze(0)  # (n_centers, batch_dim, 2)
                distances = torch.linalg.vector_norm(diff, dim=-1)  # (n_centers, batch_dim)
                max_distances = distances.max(dim=0)[0]  # (batch_dim,) - maximum distance to any center
                
                # Find point that minimizes maximum distance using gradient descent-like approach
                # Weight by inverse of distance (closer centers get more weight)
                distances = torch.clamp(distances, min=epsilon)
                weights = 1.0 / distances  # (n_centers, batch_dim)
                weighted_sum = (centers * weights.unsqueeze(-1)).sum(dim=0)  # (batch_dim, 2)
                weight_sum = weights.sum(dim=0, keepdim=True)  # (1, batch_dim)
                new_ideal_pos = weighted_sum / weight_sum  # (batch_dim, 2)
                
                change = torch.linalg.vector_norm(new_ideal_pos - ideal_pos, dim=-1)  # (batch_dim,)
                if (change < tolerance).all():
                    break
                ideal_pos = new_ideal_pos
            
            return ideal_pos
        
        elif method == "minimax_regret":
            # Point minimizing maximum regret (difference from each agent's ideal)
            # First find each agent's ideal point (peak of their utility function)
            grid_resolution = 30
            xpoints = torch.linspace(-self.xdim, self.xdim, grid_resolution, device=self.world.device)
            ypoints = torch.linspace(-self.ydim, self.ydim, grid_resolution, device=self.world.device)
            
            agent_ideals = []
            for agent_idx in range(self.n_agents):
                best_pos = agent_positions[agent_idx]  # Initialize with agent position
                best_utility = torch.full((self.world.batch_dim,), float('-inf'), device=self.world.device)
                
                for x in xpoints:
                    for y in ypoints:
                        test_pos = torch.stack([x, y], dim=-1).unsqueeze(0).expand(self.world.batch_dim, -1)
                        utility = self.sample(test_pos, agent_index=agent_idx, norm=self.norm)
                        better_mask = utility > best_utility
                        if better_mask.any():
                            best_pos[better_mask] = test_pos[better_mask]
                            best_utility[better_mask] = utility[better_mask]
                agent_ideals.append(best_pos)
            
            agent_ideals = torch.stack(agent_ideals, dim=0)  # (n_agents, batch_dim, 2)
            
            # Find point that minimizes maximum distance to any agent's ideal
            ideal_pos = agent_ideals.mean(dim=0)  # Initialize with mean of ideals
            max_iterations = 50
            tolerance = 1e-6
            epsilon = 1e-8
            
            for _ in range(max_iterations):
                diff = agent_ideals - ideal_pos.unsqueeze(0)  # (n_agents, batch_dim, 2)
                distances = torch.linalg.vector_norm(diff, dim=-1)  # (n_agents, batch_dim)
                max_distances = distances.max(dim=0)[0]  # (batch_dim,)
                
                distances = torch.clamp(distances, min=epsilon)
                weights = 1.0 / distances
                weighted_sum = (agent_ideals * weights.unsqueeze(-1)).sum(dim=0)
                weight_sum = weights.sum(dim=0, keepdim=True)
                new_ideal_pos = weighted_sum / weight_sum
                
                change = torch.linalg.vector_norm(new_ideal_pos - ideal_pos, dim=-1)
                if (change < tolerance).all():
                    break
                ideal_pos = new_ideal_pos
            
            return ideal_pos
        
        elif method == "social_welfare":
            # Point maximizing sum of utilities across all agents
            grid_resolution = 50
            xpoints = torch.linspace(-self.xdim, self.xdim, grid_resolution, device=self.world.device)
            ypoints = torch.linspace(-self.ydim, self.ydim, grid_resolution, device=self.world.device)
            
            best_pos = agent_positions.mean(dim=0)
            best_total_utility = torch.full((self.world.batch_dim,), float('-inf'), device=self.world.device)
            
            for x in xpoints:
                for y in ypoints:
                    test_pos = torch.stack([x, y], dim=-1).unsqueeze(0).expand(self.world.batch_dim, -1)
                    utilities = []
                    for agent_idx in range(self.n_agents):
                        utility = self.sample(test_pos, agent_index=agent_idx, norm=self.norm)
                        utilities.append(utility)
                    utilities = torch.stack(utilities, dim=0)  # (n_agents, batch_dim)
                    total_utility = utilities.sum(dim=0)  # (batch_dim,)
                    better_mask = total_utility > best_total_utility
                    if better_mask.any():
                        best_pos[better_mask] = test_pos[better_mask]
                        best_total_utility[better_mask] = total_utility[better_mask]
            
            return best_pos
        
        elif method == "nash":
            # Nash equilibrium: iterative best response
            # Start with centroid and iteratively improve
            ideal_pos = agent_positions.mean(dim=0)  # (batch_dim, 2)
            max_iterations = 20
            tolerance = 1e-4
            
            for iteration in range(max_iterations):
                # For each agent, find their best response to current ideal_pos
                best_responses = []
                grid_resolution = 30
                xpoints = torch.linspace(-self.xdim, self.xdim, grid_resolution, device=self.world.device)
                ypoints = torch.linspace(-self.ydim, self.ydim, grid_resolution, device=self.world.device)
                
                for agent_idx in range(self.n_agents):
                    best_response = ideal_pos.clone()
                    best_utility = torch.full((self.world.batch_dim,), float('-inf'), device=self.world.device)
                    
                    for x in xpoints:
                        for y in ypoints:
                            test_pos = torch.stack([x, y], dim=-1).unsqueeze(0).expand(self.world.batch_dim, -1)
                            utility = self.sample(test_pos, agent_index=agent_idx, norm=self.norm)
                            better_mask = utility > best_utility
                            if better_mask.any():
                                best_response[better_mask] = test_pos[better_mask]
                                best_utility[better_mask] = utility[better_mask]
                    best_responses.append(best_response)
                
                # Update ideal_pos as mean of best responses
                best_responses = torch.stack(best_responses, dim=0)  # (n_agents, batch_dim, 2)
                new_ideal_pos = best_responses.mean(dim=0)  # (batch_dim, 2)
                
                change = torch.linalg.vector_norm(new_ideal_pos - ideal_pos, dim=-1)
                if (change < tolerance).all():
                    break
                ideal_pos = new_ideal_pos
            
            return ideal_pos
        
        else:
            # Fallback to centroid
            return agent_positions.mean(dim=0)

    def _compute_distance(self, pos1: Tensor, pos2: Tensor, env_index: int = None) -> Tensor:
        """
        Compute distance between two positions using the specified distance method.
        
        Args:
            pos1: First position tensor of shape (batch_dim, 2)
            pos2: Second position tensor of shape (batch_dim, 2)
            env_index: Optional environment index for single environment computation
            
        Returns:
            Distance tensor of shape (batch_dim,)
        """
        method = self.distance_method
        
        if method == "euclidean":
            # L2 norm
            diff = pos1 - pos2  # (batch_dim, 2)
            return torch.linalg.vector_norm(diff, dim=-1)  # (batch_dim,)
        
        elif method == "manhattan":
            # L1 norm (sum of absolute differences)
            diff = pos1 - pos2  # (batch_dim, 2)
            return torch.abs(diff).sum(dim=-1)  # (batch_dim,)
        
        elif method == "chebyshev":
            # L∞ norm (max of absolute differences)
            diff = pos1 - pos2  # (batch_dim, 2)
            return torch.abs(diff).max(dim=-1)[0]  # (batch_dim,)
        
        elif method == "minkowski":
            # Lp norm with configurable p parameter
            diff = pos1 - pos2  # (batch_dim, 2)
            p = self.minkowski_p
            return (torch.abs(diff) ** p).sum(dim=-1) ** (1.0 / p)  # (batch_dim,)
        
        elif method == "weighted_euclidean":
            # Weighted Euclidean distance by agent utility preferences
            # Compute weights based on utility at each position
            diff = pos1 - pos2  # (batch_dim, 2)
            
            # Compute average utility at both positions across all agents
            utility1 = torch.zeros((self.world.batch_dim,), device=self.world.device, dtype=torch.float32)
            utility2 = torch.zeros((self.world.batch_dim,), device=self.world.device, dtype=torch.float32)
            
            for agent_idx in range(self.n_agents):
                util1 = self.sample(pos1, agent_index=agent_idx, norm=self.norm)  # (batch_dim,)
                util2 = self.sample(pos2, agent_index=agent_idx, norm=self.norm)  # (batch_dim,)
                utility1 += util1
                utility2 += util2
            
            utility1 = utility1 / self.n_agents  # Average utility
            utility2 = utility2 / self.n_agents
            
            # Weight by inverse of average utility (higher utility = lower weight, so distance matters less)
            # Add small epsilon to avoid division by zero
            epsilon = 1e-8
            weight1 = 1.0 / (utility1 + epsilon)  # (batch_dim,)
            weight2 = 1.0 / (utility2 + epsilon)  # (batch_dim,)
            avg_weight = (weight1 + weight2) / 2.0  # (batch_dim,)
            
            # Weighted Euclidean distance
            weighted_diff = diff * avg_weight.unsqueeze(-1)  # (batch_dim, 2)
            return torch.linalg.vector_norm(weighted_diff, dim=-1)  # (batch_dim,)
        
        else:
            # Fallback to Euclidean
            diff = pos1 - pos2
            return torch.linalg.vector_norm(diff, dim=-1)

    def reward(self, agent: Agent) -> Tensor:
        is_first = self.world.agents.index(agent) == 0
        if is_first:
            # Apply ice physics before computing rewards
            # This modifies velocities and positions to simulate ice-like movement
            self._apply_ice_physics()
            
            # Compute aggregate outcome point using specified aggregation method
            # Only use voting agents (first n_agents), not viewport anchor agents
            agent_positions = torch.stack([self.world.agents[i].state.pos for i in range(self.n_agents)], dim=0)
            outcome_pos = self._compute_outcome_pos(agent_positions)  # Shape: (batch_dim, 2)
            
            # Cache outcome position for info method
            self.outcome_pos_cache = outcome_pos.clone()
            
            # Compute ideal outcome based on agent preferences
            ideal_outcome_pos = self._compute_ideal_outcome(agent_positions)  # Shape: (batch_dim, 2)
            self.ideal_outcome_pos = ideal_outcome_pos
            
            # Compute price of anarchy (distance between current and ideal outcome)
            price_of_anarchy = self._compute_distance(outcome_pos, ideal_outcome_pos)  # Shape: (batch_dim,)
            self.price_of_anarchy = price_of_anarchy
            
            # Store outcome position in history for each environment
            for env_idx in range(self.world.batch_dim):
                outcome_pos_env = outcome_pos[env_idx].cpu().clone()  # Shape: (2,)
                self.outcome_history[env_idx].append(outcome_pos_env)
                
                # Limit history length if specified
                if self.outcome_path_max_length is not None:
                    if len(self.outcome_history[env_idx]) > self.outcome_path_max_length:
                        self.outcome_history[env_idx] = self.outcome_history[env_idx][-self.outcome_path_max_length:]
            
            # Sample each agent's topology at the common outcome point
            # Only process voting agents (first n_agents), not viewport anchor agents
            for agent_idx in range(min(len(self.world.agents), self.n_agents)):
                a = self.world.agents[agent_idx]
                a.sample = self.sample(
                    outcome_pos, agent_index=agent_idx, norm=self.norm
                )
            
            # Utilities per agent at the current outcome
            # Only include voting agents in the stack
            utils = torch.stack(
                [self.world.agents[i].sample for i in range(self.n_agents)],
                dim=-1,  # (batch_dim, n_agents)
            )

            # Maximin-aligned team reward (soft-min; tau small => closer to hard min)
            tau = 0.1
            team_rew = -torch.logsumexp(-utils / tau, dim=-1) * tau  # shape: (batch_dim,)
            self.sampling_rew = team_rew
            
            # Check for Nash equilibrium convergence at specified intervals
            self.step_count += 1
            if self.step_count % self.equilibrium_check_interval == 0:
                equilibrium_reached = self._check_equilibrium(agent_positions, outcome_pos)
                
                # Update convergence state for environments that just converged
                for env_idx in range(self.world.batch_dim):
                    if equilibrium_reached[env_idx] and not self.converged[env_idx]:
                        self.converged[env_idx] = True
                        self.convergence_step[env_idx] = self.step_count

        # Handle viewport anchor agents (they don't have samples)
        agent_index = self.world.agents.index(agent)
        if agent_index >= self.n_agents:
            # Return zero reward for viewport anchor agents
            return torch.zeros(
                self.world.batch_dim,
                device=self.world.device,
                dtype=torch.float32
            )
        
        return self.sampling_rew if self.shared_rew else agent.sample

    def observation(self, agent: Agent) -> Tensor:
        agent_index = self.world.agents.index(agent)
        
        # Check if this is a voting agent (has sensors) or a viewport anchor agent (no sensors)
        # Viewport anchor agents don't need observations, but VMAS calls observation on all agents
        if agent_index >= self.n_agents or not agent.sensors or len(agent.sensors) == 0:
            # Return a dummy observation for non-voting agents (viewport anchors)
            # Shape should match voting agent observations: pos(2) + vel(2) + lidar(12) + samples(8) = 24
            dummy_obs = torch.zeros(
                (self.world.batch_dim, 24),
                device=self.world.device,
                dtype=torch.float32
            )
            return dummy_obs
        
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
        agent_index = self.world.agents.index(agent)
        
        # Check if this is a voting agent or a viewport anchor agent
        # Viewport anchor agents don't have samples or need info
        if agent_index >= self.n_agents:
            # Return minimal info for viewport anchor agents
            return {
                "agent_sample": torch.zeros(
                    self.world.batch_dim,
                    device=self.world.device,
                    dtype=torch.float32
                ),
                "converged": self.converged,
                "convergence_step": self.convergence_step,
                "position_change": torch.zeros(
                    self.world.batch_dim,
                    device=self.world.device,
                    dtype=torch.float32
                ),
                "gradient_magnitude": torch.zeros(
                    self.world.batch_dim,
                    device=self.world.device,
                    dtype=torch.float32
                ),
            }
        
        info_dict = {
            "agent_sample": agent.sample,
            "converged": self.converged,
            "convergence_step": self.convergence_step,
        }
        
        # Compute position changes and gradient magnitudes for analysis
        if len(self.position_history) > 0:
            position_changes = []
            gradient_magnitudes = []
            
            for env_idx in range(self.world.batch_dim):
                if len(self.position_history[env_idx]) >= 2:
                    # Compute recent position change
                    recent_positions = self.position_history[env_idx][-1]
                    prev_positions = self.position_history[env_idx][-2]
                    change = torch.linalg.vector_norm(
                        recent_positions - prev_positions, dim=-1
                    )
                    position_changes.append(change[agent_index].item() if agent_index < len(change) else 0.0)
                else:
                    position_changes.append(0.0)
                
                # Compute gradient magnitude if we have outcome position
                if self.outcome_pos_cache is not None and env_idx < self.outcome_pos_cache.shape[0]:
                    outcome_pos = self.outcome_pos_cache[env_idx:env_idx+1]
                    preference_gradient = self._compute_outcome_gradient(outcome_pos, agent_index)
                    gradient_magnitude = torch.linalg.vector_norm(preference_gradient, dim=-1).item()
                    gradient_magnitudes.append(gradient_magnitude)
                else:
                    gradient_magnitudes.append(0.0)
            
            info_dict["position_change"] = torch.tensor(
                position_changes, device=self.world.device, dtype=torch.float32
            )
            info_dict["gradient_magnitude"] = torch.tensor(
                gradient_magnitudes, device=self.world.device, dtype=torch.float32
            )
        else:
            info_dict["position_change"] = torch.zeros(
                self.world.batch_dim, device=self.world.device, dtype=torch.float32
            )
            info_dict["gradient_magnitude"] = torch.zeros(
                self.world.batch_dim, device=self.world.device, dtype=torch.float32
            )
        
        return info_dict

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

        # Add individual agent topology plots around the main map
        if self.show_side_plots:
            all_colormaps = self._get_colormaps()
            # Make side plots square by using the maximum dimension
            # This ensures they match the square aspect ratio of the main plot
            side_plot_dim = self.side_plot_size * max(self.xdim, self.ydim)
            side_plot_range = (side_plot_dim, side_plot_dim)
            side_plot_half_dim = side_plot_dim / 2
            
            # Calculate positions for side plots
            # Arrange them around the main plot: top, right, bottom, left, etc.
            # Position centers accounting for border thickness so side plots don't overlap
            positions = []
            if self.n_agents >= 1:
                # Top: center at main_plot_top_edge + border_width + half_side_plot_size
                positions.append((0, self.ydim + self.border_width + side_plot_half_dim))
            if self.n_agents >= 2:
                # Right: center at main_plot_right_edge + border_width + half_side_plot_size
                positions.append((self.xdim + self.border_width + side_plot_half_dim, 0))
            if self.n_agents >= 3:
                # Bottom: center at main_plot_bottom_edge - border_width - half_side_plot_size
                positions.append((0, -self.ydim - self.border_width - side_plot_half_dim))
            if self.n_agents >= 4:
                # Left: center at main_plot_left_edge - border_width - half_side_plot_size
                positions.append((-self.xdim - self.border_width - side_plot_half_dim, 0))
            # For more agents, arrange in a grid pattern around corners
            if self.n_agents > 4:
                import math
                # Arrange remaining agents in a grid pattern
                remaining = self.n_agents - 4
                cols = math.ceil(math.sqrt(remaining))
                rows = math.ceil(remaining / cols)
                # Grid extends from edges of main plot + border + side plots
                spacing_x = (2 * self.xdim + 2 * self.border_width + 2 * side_plot_half_dim) / (cols + 1)
                spacing_y = (2 * self.ydim + 2 * self.border_width + 2 * side_plot_half_dim) / (rows + 1)
                start_x = -self.xdim - self.border_width - side_plot_half_dim
                start_y = self.ydim + self.border_width + side_plot_half_dim
                for i in range(4, self.n_agents):
                    col = (i - 4) % cols
                    row = (i - 4) // cols
                    x = start_x + (col + 1) * spacing_x
                    y = start_y - (row + 1) * spacing_y
                    positions.append((x, y))
            
            for agent_idx in range(self.n_agents):
                if agent_idx >= len(positions):
                    break
                
                # Get agent's colormap
                cmap = all_colormaps[agent_idx % len(all_colormaps)]
                
                # Create a function that samples this agent's topology
                # The function receives coordinates in the side plot's coordinate system
                # and needs to map them to the main plot's coordinate system
                # Use default parameter to capture agent_idx by value in closure
                def make_agent_density_func(agent_idx):
                    def f(x, idx=agent_idx):
                        # x is in side plot coordinates (smaller range)
                        # Convert to main plot coordinates by scaling
                        x_tensor = torch.tensor(x, dtype=torch.float32, device=self.world.device)
                        # Scale from side plot range to main plot range
                        # Scale factor: 1 / side_plot_size
                        scale_factor = 1.0 / self.side_plot_size
                        x_scaled = x_tensor.clone()
                        if x_scaled.dim() == 1:
                            x_scaled[0] *= scale_factor
                            x_scaled[1] *= scale_factor
                        else:
                            x_scaled[..., 0] *= scale_factor
                            x_scaled[..., 1] *= scale_factor
                        return self.sample_single_env(
                            x_scaled,
                            env_index=env_index,
                            agent_index=idx,
                        )
                    return f
                
                # Render the agent's topology with their specific colormap
                # Since render_function_util doesn't support custom colormaps,
                # we'll create a custom heatmap using FilledPolygon
                import numpy as np
                
                # Create a grid for the side plot
                side_x_range = side_plot_range[0]
                side_y_range = side_plot_range[1]
                grid_resolution = 25  # Number of grid cells per dimension
                
                # Sample the density function at grid points and find min/max for normalization
                density_func = make_agent_density_func(agent_idx)
                x_coords = np.linspace(-side_x_range, side_x_range, grid_resolution + 1)
                y_coords = np.linspace(-side_y_range, side_y_range, grid_resolution + 1)
                
                # First pass: sample all values to find min/max for proper normalization
                density_values = []
                for i in range(grid_resolution):
                    for j in range(grid_resolution):
                        x_center = (x_coords[i] + x_coords[i + 1]) / 2
                        y_center = (y_coords[j] + y_coords[j + 1]) / 2
                        density_value = float(density_func([x_center, y_center]))
                        density_values.append(density_value)
                
                if density_values:
                    min_density = min(density_values)
                    max_density = max(density_values)
                    density_range = max_density - min_density if max_density > min_density else 1.0
                else:
                    min_density = 0.0
                    max_density = 1.0
                    density_range = 1.0
                
                # Second pass: create colored rectangles
                idx = 0
                for i in range(grid_resolution):
                    for j in range(grid_resolution):
                        # Get cell center
                        x_center = (x_coords[i] + x_coords[i + 1]) / 2
                        y_center = (y_coords[j] + y_coords[j + 1]) / 2
                        
                        # Sample density at center
                        density_value = density_values[idx]
                        idx += 1
                        
                        # Normalize density to [0, 1] for colormap
                        density_normalized = (density_value - min_density) / density_range
                        density_normalized = max(0.0, min(1.0, density_normalized))
                        
                        # Get color from colormap
                        rgba = cmap(density_normalized)
                        # Apply alpha to the color
                        color = (rgba[0], rgba[1], rgba[2])
                        alpha = self.alpha_plot * (rgba[3] if len(rgba) > 3 else 1.0)
                        
                        # Create rectangle vertices
                        x_min = x_coords[i]
                        x_max = x_coords[i + 1]
                        y_min = y_coords[j]
                        y_max = y_coords[j + 1]
                        
                        rect_vertices = [
                            (x_min, y_min),
                            (x_max, y_min),
                            (x_max, y_max),
                            (x_min, y_max),
                        ]
                        
                        # Create filled polygon geometry
                        try:
                            from vmas.simulator.rendering import FilledPolygon
                            poly_geom = FilledPolygon(rect_vertices)
                        except (ImportError, AttributeError):
                            # Fallback: try make_polygon or create manually
                            try:
                                from vmas.simulator.rendering import make_polygon
                                poly_geom = make_polygon(rect_vertices)
                            except (ImportError, AttributeError):
                                # Last resort: use render_function_util without custom colormap
                                agent_geom = render_function_util(
                                    f=make_agent_density_func(agent_idx),
                                    plot_range=side_plot_range,
                                    cmap_alpha=self.alpha_plot,
                                )
                                xform = rendering.Transform()
                                agent_geom.add_attr(xform)
                                xform.set_translation(*positions[agent_idx])
                                geoms.append(agent_geom)
                                break
                        
                        # Set color (FilledPolygon doesn't support set_alpha, so we apply alpha to color if possible)
                        poly_geom.set_color(*color)
                        # Try to set alpha if the method exists, otherwise skip
                        if hasattr(poly_geom, 'set_alpha'):
                            poly_geom.set_alpha(alpha)
                        
                        # Add transform for positioning
                        poly_xform = rendering.Transform()
                        poly_geom.add_attr(poly_xform)
                        poly_xform.set_translation(*positions[agent_idx])
                        geoms.append(poly_geom)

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

        # Perimeter (removed - using spacing instead of border)

        # Render outcome path history
        if self.show_outcome_path and len(self.outcome_history) > env_index:
            history = self.outcome_history[env_index]
            if len(history) > 1:
                # Draw lines connecting consecutive outcome positions
                for i in range(len(history) - 1):
                    pos1 = history[i].numpy()
                    pos2 = history[i + 1].numpy()
                    path_line = rendering.Line(
                        pos1,
                        pos2,
                        width=2,
                    )
                    # Use a semi-transparent color for the path (e.g., gray with alpha)
                    path_line.set_color(0.5, 0.5, 0.5)  # Gray color
                    geoms.append(path_line)

        # Render current outcome point
        if self.show_outcome_point:
            # Compute current outcome position from agent positions
            # Only use voting agents (first n_agents), not viewport anchor agents
            agent_positions = torch.stack([self.world.agents[i].state.pos for i in range(self.n_agents)], dim=0)
            current_outcome_pos = self._compute_outcome_pos(agent_positions)  # Shape: (batch_dim, 2)
            outcome_pos_env = current_outcome_pos[env_index]  # Shape: (2,)
            
            # Create a filled square for the outcome point
            outcome_size = 0.03  # Size of the square (half-width from center)
            x_center = outcome_pos_env[0].item()
            y_center = outcome_pos_env[1].item()
            
            # Create square vertices (centered at outcome position)
            square_vertices = [
                (x_center - outcome_size, y_center - outcome_size),  # Bottom-left
                (x_center + outcome_size, y_center - outcome_size),  # Bottom-right
                (x_center + outcome_size, y_center + outcome_size),  # Top-right
                (x_center - outcome_size, y_center + outcome_size),   # Top-left
            ]
            
            try:
                from vmas.simulator.rendering import FilledPolygon
                outcome_square = FilledPolygon(square_vertices)
                outcome_square.set_color(0.0, 0.0, 0.0)  # Black color for visibility
                geoms.append(outcome_square)
            except (ImportError, AttributeError):
                # Fallback: use a simple filled polygon if FilledPolygon is not available
                try:
                    from vmas.simulator.rendering import make_polygon
                    outcome_square = make_polygon(square_vertices)
                    outcome_square.set_color(0.0, 0.0, 0.0)
                    geoms.append(outcome_square)
                except (ImportError, AttributeError):
                    # Last resort: skip if rendering primitives are not available
                    pass

        # Render ideal outcome point as a star
        if self.show_ideal_outcome:
            ideal_outcome_pos_env = self.ideal_outcome_pos[env_index]  # Shape: (2,)
            x_center = ideal_outcome_pos_env[0].item()
            y_center = ideal_outcome_pos_env[1].item()
            
            # Create a 5-pointed star
            import math
            star_outer_radius = 0.04  # Outer radius of the star
            star_inner_radius = 0.02  # Inner radius of the star
            n_points = 5
            
            star_vertices = []
            for i in range(n_points * 2):
                angle = (i * math.pi) / n_points - math.pi / 2  # Start from top
                if i % 2 == 0:
                    # Outer point
                    radius = star_outer_radius
                else:
                    # Inner point
                    radius = star_inner_radius
                x = x_center + radius * math.cos(angle)
                y = y_center + radius * math.sin(angle)
                star_vertices.append((x, y))
            
            try:
                from vmas.simulator.rendering import FilledPolygon
                ideal_star = FilledPolygon(star_vertices)
                ideal_star.set_color(1.0, 0.84, 0.0)  # Gold/yellow color for high contrast with black square
                geoms.append(ideal_star)
            except (ImportError, AttributeError):
                # Fallback: use a simple filled polygon if FilledPolygon is not available
                try:
                    from vmas.simulator.rendering import make_polygon
                    ideal_star = make_polygon(star_vertices)
                    ideal_star.set_color(1.0, 0.84, 0.0)  # Gold/yellow color
                    geoms.append(ideal_star)
                except (ImportError, AttributeError):
                    # Last resort: skip if rendering primitives are not available
                    pass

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
        show_side_plots=True,
        side_plot_size=0.25,  # Reduced size to make more room
        side_plot_spacing=0.4,
        side_plot_padding=2.0,  # Increase if plots are still cropped (try 2.5 or 3.0)
        border_width=0.2,  # Spacing/gap between main plot and side plots (creates blank space)
        # Convergence detection parameters
        convergence_threshold=0.01,
        convergence_window=10,
        equilibrium_check_interval=5,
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
        obs, rews, dones, infos = env.step(actions)
        
        # Check for convergence
        if hasattr(env.scenario, 'converged') and env.scenario.converged[0]:
            if env.scenario.convergence_step[0] == env.scenario.step_count:
                print(f"\n✓ Nash equilibrium reached at step {env.scenario.step_count}!")
                print(f"  Convergence threshold: {env.scenario.convergence_threshold}")
                print(f"  All agents are at best-response positions.")
        
        # Display convergence info periodically
        if i % 50 == 0 and i > 0:
            if hasattr(env.scenario, 'converged'):
                converged = env.scenario.converged[0].item()
                step = env.scenario.step_count
                if converged:
                    conv_step = env.scenario.convergence_step[0].item()
                    print(f"Step {step}: Converged at step {conv_step}")
                else:
                    print(f"Step {step}: Not yet converged")
        
        env.render(
            mode="human",
            env_index=0,
        )
        
        # Early termination if converged
        if hasattr(env.scenario, 'converged') and env.scenario.converged[0]:
            if env.scenario.convergence_step[0] == env.scenario.step_count:
                print(f"\nTerminating early due to Nash equilibrium convergence.")
                break