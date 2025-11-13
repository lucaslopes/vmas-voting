"""
Multi-Agent Reinforcement Learning (MARL) scenario for collective decision-making through
emergent convergence. Agents "dance" in a 2D preference space, each with a particular Gaussian
mixture preference distribution. Through their movements and interactions, agents collectively
determine an aggregate outcome position (via mean, median, or other aggregation methods).

The goal is to observe whether agents can converge to an ideal outcome point (e.g., Nash
equilibrium, maximin, or other social choice solutions) through decentralized learning.

While this scenario operates in a 2D space with known preference distributions, the underlying
hypothesis is that if this MARL approach successfully converges to ideal outcomes in this
simplified setting, it may also work in realistic conditions: N-dimensional preference spaces
with private (unknown) preference distributions. The 2D case serves as a proof-of-concept that
decentralized agents can discover optimal collective decisions through local interactions.

By default each Gaussian preference lobe uses a covariance of 0.15 on both axes, yielding a
broader spread so randomly sampled preferences cover more of the arena.

Reproducibility note:
    Pass `seed=<int>` when building the scenario to replay identical stochastic initializations
    and physics draws across runs.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

import vmas
from vmas.simulator.core import Agent, Entity, Line, Sphere, World, Landmark
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import Color, ScenarioUtils, X, Y


EPS = 1e-8
SOFTMIN_TAU = 0.1
DEFAULT_NORMALIZATION_INTERVAL = 1
DEFAULT_RENDER_UPDATE_INTERVAL = 1


class PerlinNoise:
    """
    Simplified Perlin noise generator for smooth, natural-looking parameter evolution.
    Similar to p5.js noise() function, generates smooth pseudo-random values.
    """
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize Perlin noise with optional seed."""
        self.rng = random.Random(seed) if seed is not None else random.Random()
        # Permutation table for gradient vectors
        self.permutation = list(range(256))
        self.rng.shuffle(self.permutation)
        self.permutation = self.permutation * 2
    
    def _fade(self, t: float) -> float:
        """Smooth interpolation function (6t^5 - 15t^4 + 10t^3)."""
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    def _lerp(self, a: float, b: float, t: float) -> float:
        """Linear interpolation."""
        return a + t * (b - a)
    
    def _grad(self, hash_val: int, x: float, y: float, z: float = 0.0) -> float:
        """Gradient function for 3D noise."""
        h = hash_val & 15
        u = x if h < 8 else y
        v = y if h < 4 else (x if h == 12 or h == 14 else z)
        return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)
    
    def noise_2d(self, x: float, y: float) -> float:
        """Generate 2D Perlin noise value in range [-1, 1]."""
        # Find unit cube that contains the point
        X = int(x) & 255
        Y = int(y) & 255
        
        # Get relative x, y coordinates of point in that cube
        x -= int(x)
        y -= int(y)
        
        # Compute fade curves for each coordinate
        u = self._fade(x)
        v = self._fade(y)
        
        # Hash coordinates of the 4 square corners
        A = self.permutation[X] + Y
        AA = self.permutation[A]
        AB = self.permutation[A + 1]
        B = self.permutation[X + 1] + Y
        BA = self.permutation[B]
        BB = self.permutation[B + 1]
        
        # And add blended results from 4 corners of the square
        return self._lerp(
            self._lerp(
                self._grad(self.permutation[AA], x, y, 0),
                self._grad(self.permutation[BA], x - 1, y, 0),
                u
            ),
            self._lerp(
                self._grad(self.permutation[AB], x, y - 1, 0),
                self._grad(self.permutation[BB], x - 1, y - 1, 0),
                u
            ),
            v
        )
    
    def noise_3d(self, x: float, y: float, z: float) -> float:
        """Generate 3D Perlin noise value in range [-1, 1]."""
        # Find unit cube that contains the point
        X = int(x) & 255
        Y = int(y) & 255
        Z = int(z) & 255
        
        # Get relative x, y, z coordinates of point in that cube
        x -= int(x)
        y -= int(y)
        z -= int(z)
        
        # Compute fade curves for each coordinate
        u = self._fade(x)
        v = self._fade(y)
        w = self._fade(z)
        
        # Hash coordinates of the 8 cube corners
        A = self.permutation[X] + Y
        AA = self.permutation[A] + Z
        AB = self.permutation[A + 1] + Z
        B = self.permutation[X + 1] + Y
        BA = self.permutation[B] + Z
        BB = self.permutation[B + 1] + Z
        
        # And add blended results from 8 corners of the cube
        return self._lerp(
            self._lerp(
                self._lerp(
                    self._grad(self.permutation[AA], x, y, z),
                    self._grad(self.permutation[BA], x - 1, y, z),
                    u
                ),
                self._lerp(
                    self._grad(self.permutation[AB], x, y - 1, z),
                    self._grad(self.permutation[BB], x - 1, y - 1, z),
                    u
                ),
                v
            ),
            self._lerp(
                self._lerp(
                    self._grad(self.permutation[AA + 1], x, y, z - 1),
                    self._grad(self.permutation[BA + 1], x - 1, y, z - 1),
                    u
                ),
                self._lerp(
                    self._grad(self.permutation[AB + 1], x, y - 1, z - 1),
                    self._grad(self.permutation[BB + 1], x - 1, y - 1, z - 1),
                    u
                ),
                v
            ),
            w
        )
    
    def noise_1d(self, x: float) -> float:
        """Generate 1D Perlin noise value in range [-1, 1]."""
        return self.noise_3d(x, 0.0, 0.0)

NEIGHBOR_OFFSETS = torch.tensor(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
    ],
    dtype=torch.float32,
)


class TopologyView(Enum):
    AVERAGE = "average"
    SINGLE = "single"
    OVERLAY = "overlay"


class AggregationMethod(Enum):
    MEAN = "mean"
    CENTROID = "centroid"
    MEDIAN = "median"
    GEOMETRIC_MEDIAN = "geometric_median"
    L_P = "l_p"
    L_INFINITY = "l_infinity"
    WEIGHTED_MEAN = "weighted_mean"
    MIN = "min"
    MAX = "max"


class IdealOutcomeMethod(Enum):
    MAXIMIN = "maximin"
    MINIMAX_DISTANCE = "minimax_distance"
    MINIMAX_REGRET = "minimax_regret"
    SOCIAL_WELFARE = "social_welfare"
    NASH = "nash"
    GEOMETRIC_MEDIAN = "geometric_median"
    CENTROID = "centroid"
    MEDIAN = "median"


class DistanceMethod(Enum):
    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan"
    WEIGHTED_EUCLIDEAN = "weighted_euclidean"
    CHEBYSHEV = "chebyshev"
    MINKOWSKI = "minkowski"


class RewardScheme(Enum):
    LINEAR = "linear"
    EXPONENTIAL = "exponential"


@dataclass
class WorldConfig:
    n_agents: int
    shared_rew: bool
    comms_range: float
    lidar_range: float
    agent_radius: float
    xdim: float
    ydim: float
    grid_spacing: float
    collisions: bool
    spawn_same_pos: bool
    norm: bool
    wrap_borders: bool


@dataclass
class GaussianConfig:
    n_gaussians: int
    cov: float | List[float]
    negative_gaussian_ratio: float | List[float]
    gaussian_magnitudes_provided: Optional[torch.Tensor]


@dataclass
class VisualizationConfig:
    topology_view: TopologyView
    topology_agent_index: int
    show_side_plots: bool
    side_plot_size: float
    side_plot_spacing: float
    side_plot_padding: float
    border_width: float
    show_outcome_point: bool
    show_outcome_path: bool
    outcome_path_max_length: Optional[int]
    alpha_plot: float


@dataclass
class AggregationConfig:
    method: AggregationMethod
    weights: Optional[torch.Tensor]
    p_value: float


@dataclass
class PhysicsConfig:
    enabled: bool
    impulse_strength: float
    damping_coefficient: float
    restoration_strength: float
    max_velocity: Optional[float]
    time_delta: float
    substeps: int
    max_impulse_magnitude: Optional[float]
    velocity_blend: float


@dataclass
class ConvergenceConfig:
    ideal_outcome_method: IdealOutcomeMethod
    show_ideal_outcome: bool
    convergence_threshold: float
    convergence_window: int
    equilibrium_check_interval: int
    distance_method: DistanceMethod
    minkowski_p: float


def _to_topology_view(value: str) -> TopologyView:
    try:
        return TopologyView(value)
    except ValueError:
        supported = [e.value for e in TopologyView]
        raise ValueError(f"Unsupported topology_view: {value}. Supported views: {supported}")


def _to_aggregation_method(value: str) -> AggregationMethod:
    try:
        return AggregationMethod(value)
    except ValueError:
        supported = [e.value for e in AggregationMethod]
        raise ValueError(f"Unsupported aggregation_method: {value}. Supported methods: {supported}")


def _to_ideal_outcome_method(value: str) -> IdealOutcomeMethod:
    try:
        return IdealOutcomeMethod(value)
    except ValueError:
        supported = [e.value for e in IdealOutcomeMethod]
        raise ValueError(f"Unsupported ideal_outcome_method: {value}. Supported methods: {supported}")


def _to_distance_method(value: str) -> DistanceMethod:
    try:
        return DistanceMethod(value)
    except ValueError:
        supported = [e.value for e in DistanceMethod]
        raise ValueError(f"Unsupported distance_method: {value}. Supported methods: {supported}")


def _to_reward_scheme(value: str) -> RewardScheme:
    try:
        return RewardScheme(value)
    except ValueError:
        supported = [e.value for e in RewardScheme]
        raise ValueError(f"Unsupported reward_scheme: {value}. Supported schemes: {supported}")


class Scenario(BaseScenario):
    """Voting scenario with configurable Gaussian preference fields."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        """Build the VMAS world and wire up all scenario subsystems."""
        self._initialize_configuration(batch_dim=batch_dim, device=device, kwargs=kwargs)
        ScenarioUtils.check_kwargs_consumed(kwargs)
        self._validate_configuration()
        self._prepare_world_geometry(batch_dim, device)

        world = self._build_world(batch_dim, device)

        self._create_voting_agents(world)
        self.central_project = None
        self.central_project_pos = None
        if self.enable_organizational_incentive:
            self._create_central_project_landmark(
                world, batch_dim=batch_dim, device=device
            )
        self._create_viewport_anchors(world, batch_dim=batch_dim, device=device)

        self._init_gaussian_structures(world=world, batch_dim=batch_dim, device=device)
        self._init_gaussian_signs_and_magnitudes(batch_dim=batch_dim, device=device)
        self._refresh_preference_tensors(device=device)

        self._set_agent_colors(world, device)
        self._configure_dispatch_tables()
        self._initialize_runtime_state(world=world, batch_dim=batch_dim, device=device)
        self._world = world
        self.reset_world_at()
        self._maybe_compile_accelerators()

        return world

    # ------------------------------------------------------------------
    # Scenario configuration & initialization helpers
    # ------------------------------------------------------------------
    def _initialize_configuration(self, batch_dim: int, device: torch.device, kwargs: Dict) -> None:
        self.world_batch_dim = batch_dim
        self.world_device = device
        self._parse_kwargs_to_configs(batch_dim=batch_dim, device=device, kwargs=kwargs)
        self._initialize_rngs(device=device)

        self.covs = (
            [self.cov] * self.n_gaussians if isinstance(self.cov, float) else self.cov
        )
        if len(self.covs) != self.n_gaussians:
            raise ValueError(
                f"Expected {self.n_gaussians} covariance values, got {len(self.covs)}"
            )
        
        # Store covariances per-agent, per-gaussian for dynamic preferences
        # Initialize with the same value for all agents/gaussians
        self.gaussian_covs = [
            [
                torch.full((batch_dim,), self.covs[gaussian_idx], device=device, dtype=torch.float32)
                for gaussian_idx in range(self.n_gaussians)
            ]
            for _ in range(self.n_agents)
        ]
        
        # Initialize precision and norm constants
        # For static preferences, use shared values; for dynamic, will be updated per-agent
        if self.dynamic_preferences:
            self._update_precision_and_norm_consts(device)
        else:
            # Static: use shared precision/norm_consts (old structure for backward compatibility)
            cov_tensor = torch.tensor(self.covs, device=device, dtype=torch.float32)
            self._gaussian_precisions = torch.stack(
                (1.0 / cov_tensor, 1.0 / cov_tensor), dim=-1
            )  # shape: (n_gaussians, 2)
            self._gaussian_norm_consts = 1.0 / (2 * math.pi * cov_tensor)  # shape: (n_gaussians,)

        # Convert aggregation/distance configs to enums eagerly
        self.topology_view = (
            _to_topology_view(self.topology_view)
            if isinstance(self.topology_view, str)
            else self.topology_view
        )
        self.aggregation_method = (
            _to_aggregation_method(self.aggregation_method)
            if isinstance(self.aggregation_method, str)
            else self.aggregation_method
        )
        self.ideal_outcome_method = (
            _to_ideal_outcome_method(self.ideal_outcome_method)
            if isinstance(self.ideal_outcome_method, str)
            else self.ideal_outcome_method
        )
        self.distance_method = (
            _to_distance_method(self.distance_method)
            if isinstance(self.distance_method, str)
            else self.distance_method
        )
        self.reward_scheme = (
            _to_reward_scheme(self.reward_scheme)
            if isinstance(self.reward_scheme, str)
            else self.reward_scheme
        )

    def _validate_configuration(self) -> None:
        if self.spawn_same_pos and self.collisions:
            raise ValueError("spawn_same_pos and collisions cannot both be enabled")
        if (self.xdim / self.grid_spacing) % 1 != 0 or (
            self.ydim / self.grid_spacing
        ) % 1 != 0:
            raise ValueError(
                "grid_spacing must divide arena dimensions exactly in both axes"
            )

    def _prepare_world_geometry(self, batch_dim: int, device: torch.device) -> None:
        self.plot_grid = False
        self.visualize_semidims = False
        self.n_x_cells = int((2 * self.xdim) / self.grid_spacing)
        self.n_y_cells = int((2 * self.ydim) / self.grid_spacing)
        self.max_pdf = torch.zeros(
            (batch_dim, self.n_agents), device=device, dtype=torch.float32
        )
        self.min_pdf = torch.full(
            (batch_dim, self.n_agents), float("inf"), device=device, dtype=torch.float32
        )
        self.alpha_plot = 0.5

        self.agent_xspawn_range = 0 if self.spawn_same_pos else self.xdim
        self.agent_yspawn_range = 0 if self.spawn_same_pos else self.ydim
        self.x_semidim = self.xdim - self.agent_radius
        self.y_semidim = self.ydim - self.agent_radius

        if self.show_side_plots:
            max_x_extent, max_y_extent = self._calculate_side_plot_extents()
            max_extent = max(max_x_extent, max_y_extent) * self.side_plot_padding
            self.x_semidim = max(self.x_semidim, max_extent, 10.0)
            self.y_semidim = max(self.y_semidim, max_extent, 10.0)

    def _build_world(self, batch_dim: int, device: torch.device) -> World:
        return World(
            batch_dim,
            device,
            x_semidim=self.x_semidim,
            y_semidim=self.y_semidim,
        )

    def _update_precision_and_norm_consts(self, device: torch.device) -> None:
        """Update precision and norm constants from per-agent, per-gaussian covariances."""
        if not hasattr(self, "gaussian_covs"):
            return
        
        # Stack covariances: (n_agents, n_gaussians, batch_dim)
        covs_tensor = torch.stack(
            [torch.stack(agent_covs, dim=0) for agent_covs in self.gaussian_covs],
            dim=0,
        )  # (n_agents, n_gaussians, batch_dim)
        
        # Compute precisions: 1/cov for each dimension
        self._gaussian_precisions = torch.stack(
            (1.0 / covs_tensor, 1.0 / covs_tensor), dim=-1
        )  # (n_agents, n_gaussians, batch_dim, 2)
        
        # Compute norm constants: 1/(2*pi*cov)
        self._gaussian_norm_consts = 1.0 / (2 * math.pi * covs_tensor)
        # (n_agents, n_gaussians, batch_dim)
    
    def _refresh_preference_tensors(self, device: Optional[torch.device] = None) -> None:
        """Cache stacked Gaussian parameters for fast batched evaluation."""
        if not hasattr(self, "locs"):
            return
        self._gaussian_means = torch.stack(
            [torch.stack(agent_locs, dim=0) for agent_locs in self.locs],
            dim=0,
        )  # (n_agents, n_gaussians, batch_dim, 2)
        self._gaussian_signs_tensor = torch.stack(
            [torch.stack(agent_signs, dim=0) for agent_signs in self.gaussian_signs],
            dim=0,
        )  # (n_agents, n_gaussians, batch_dim)
        self._gaussian_magnitudes_tensor = torch.stack(
            [
                torch.stack(agent_magnitudes, dim=0)
                for agent_magnitudes in self.gaussian_magnitudes
            ],
            dim=0,
        )  # (n_agents, n_gaussians, batch_dim)
        
        # Update precision and norm constants if covariances are dynamic
        if self.dynamic_preferences and hasattr(self, "gaussian_covs"):
            # Use provided device or fall back to self.world.device if available
            if device is None:
                if hasattr(self, "world") and self.world is not None:
                    device = self.world.device
                else:
                    # Fallback: try to get device from one of the tensors
                    if hasattr(self, "locs") and len(self.locs) > 0 and len(self.locs[0]) > 0:
                        device = self.locs[0][0].device
                    else:
                        raise RuntimeError("Cannot determine device for _update_precision_and_norm_consts")
            self._update_precision_and_norm_consts(device)

    def _configure_dispatch_tables(self) -> None:
        self._aggregation_dispatch: Dict[AggregationMethod, Callable[[Tensor], Tensor]] = {
            AggregationMethod.MEAN: self._outcome_mean,
            AggregationMethod.CENTROID: self._outcome_mean,
            AggregationMethod.MEDIAN: self._outcome_median,
            AggregationMethod.GEOMETRIC_MEDIAN: self._outcome_geometric_median,
            AggregationMethod.L_P: self._outcome_l_p,
            AggregationMethod.L_INFINITY: self._outcome_l_infinity,
            AggregationMethod.WEIGHTED_MEAN: self._outcome_weighted_mean,
            AggregationMethod.MIN: self._outcome_min,
            AggregationMethod.MAX: self._outcome_max,
        }

        self._distance_dispatch: Dict[
            DistanceMethod, Callable[[Tensor, Tensor], Tensor]
        ] = {
            DistanceMethod.EUCLIDEAN: self._distance_euclidean,
            DistanceMethod.MANHATTAN: self._distance_manhattan,
            DistanceMethod.CHEBYSHEV: self._distance_chebyshev,
            DistanceMethod.MINKOWSKI: self._distance_minkowski,
            DistanceMethod.WEIGHTED_EUCLIDEAN: self._distance_weighted_euclidean,
        }

        self._sensitivity_dispatch: Dict[
            AggregationMethod, Callable[[Tensor, int], Tensor]
        ] = {
            AggregationMethod.MEAN: self._sensitivity_mean,
            AggregationMethod.CENTROID: self._sensitivity_mean,
            AggregationMethod.WEIGHTED_MEAN: self._sensitivity_weighted_mean,
        }

        # Unified dispatch for ideal outcome methods that overlap with aggregation methods
        self._ideal_outcome_dispatch: Dict[
            IdealOutcomeMethod, Callable[[Tensor], Tensor]
        ] = {
            IdealOutcomeMethod.CENTROID: self._outcome_mean,
            IdealOutcomeMethod.MEDIAN: self._outcome_median,
            IdealOutcomeMethod.GEOMETRIC_MEDIAN: self._outcome_geometric_median,
        }

    def _initialize_runtime_state(
        self, world: World, batch_dim: int, device: torch.device
    ) -> None:
        history_maxlen = self.outcome_path_max_length
        self.outcome_history = [
            deque(maxlen=history_maxlen) for _ in range(batch_dim)
        ]
        self.position_history = [
            deque(maxlen=self.convergence_window) for _ in range(batch_dim)
        ]

        self.prev_velocities = torch.zeros(
            (batch_dim, self.n_agents, world.dim_p),
            device=device,
            dtype=torch.float32,
        )
        self.sampling_rew = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.converged = torch.zeros(batch_dim, device=device, dtype=torch.bool)
        self.convergence_step = torch.full(
            (batch_dim,), -1, device=device, dtype=torch.long
        )
        self.step_count = 0

        self.outcome_pos_cache: Optional[Tensor] = None
        self.ideal_outcome_pos = torch.zeros(
            (batch_dim, world.dim_p), device=device, dtype=torch.float32
        )
        self.price_of_anarchy = torch.zeros(
            (batch_dim,), device=device, dtype=torch.float32
        )
        self.agent_ideal_points = torch.zeros(
            (batch_dim, self.n_agents, world.dim_p),
            device=device,
            dtype=torch.float32,
        )

        self._neighbor_offsets_device = NEIGHBOR_OFFSETS.to(device) * self.grid_spacing
        neighbor_count = self._neighbor_offsets_device.shape[0]
        lidar_dim = (
            self._voting_agents[0].sensors[0].measure().shape[1]
            if self._voting_agents and self._voting_agents[0].sensors
            else 0
        )
        if self.stateless_learning:
            self._observation_dim = 1
        else:
            self._observation_dim = 2 + 2 + lidar_dim
            if self.leak_preferences:
                self._observation_dim += neighbor_count
            if self.communication_in_degree > 0 and self.comm_dim > 0:
                self._observation_dim += self.communication_in_degree * self.comm_dim
        self._normalization_step = 0
        self._last_render_update_step = 0
        self._compiled = False
        self._cached_render_geoms = None
        self._side_plot_geoms_cache = [None] * batch_dim
        self.asi_score = torch.zeros(
            (batch_dim,), device=device, dtype=torch.float32
        )

    def _maybe_compile_accelerators(self) -> None:
        if not getattr(self, "enable_torch_compile", False):
            return
        if self._compiled:
            return
        try:
            self._compiled_sample = torch.compile(
                self._sample_batch, mode="max-autotune"
            )
            self._compiled_gradient = torch.compile(
                self._analytic_preference_gradient, mode="max-autotune"
            )
            self._compiled = True
        except (RuntimeError, AttributeError):
            # torch.compile may be unavailable; silently skip
            self._compiled = False

    def _create_voting_agents(self, world: World) -> None:
        voting_agent_names = {f"agent_{i}" for i in range(self.n_agents)}
        entity_filter_agents: Callable[[Entity], bool] = lambda e: (
            isinstance(e, Agent) and e.name in voting_agent_names
        )
        self._voting_agents = []
        n_adversaries = int(self.n_agents * self.adversarial_ratio)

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
            agent.scenario_index = i
            agent.is_adversarial = i >= (self.n_agents - n_adversaries)
            if agent.is_adversarial:
                agent.color = Color.BLACK
            self._voting_agents.append(agent)
        self._first_voting_agent = self._voting_agents[0] if self._voting_agents else None

    def _create_central_project_landmark(
        self, world: World, batch_dim: int, device: torch.device
    ) -> None:
        """Adds a landmark representing the organization-wide project incentive."""
        self.central_project_pos = torch.zeros(
            (batch_dim, world.dim_p), device=device, dtype=torch.float32
        )
        self.central_project = Landmark(
            name="central_project",
            shape=Sphere(radius=self.agent_radius * 1.5),
            color=Color.GRAY,
            collide=False,
        )
        world.add_landmark(self.central_project)
        self.central_project.set_pos(self.central_project_pos)

    def _create_viewport_anchors(self, world: World, batch_dim: int, device: torch.device) -> None:
        if self.show_side_plots:
            anchors_max_x, anchors_max_y = self._calculate_side_plot_extents()
            anchors_extent = max(anchors_max_x, anchors_max_y) * 1.1
            self.viewport_extent = anchors_extent
            anchor_positions = [
                (-anchors_extent, -anchors_extent),
                (-anchors_extent, anchors_extent),
                (anchors_extent, -anchors_extent),
                (anchors_extent, anchors_extent),
            ]
            self.viewport_anchor_agents = []
            for idx, (ax, ay) in enumerate(anchor_positions):
                anchor_agent = Agent(
                    name=f"viewport_anchor_{idx}",
                    render_action=False,
                    collide=False,
                    shape=Sphere(radius=1e-6),
                )
                world.add_agent(anchor_agent)
                self.viewport_anchor_agents.append(anchor_agent)
                anchor_agent.scenario_index = self.n_agents + idx
                pos = torch.tensor([ax, ay], device=device, dtype=torch.float32)
                for env_idx in range(batch_dim):
                    anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_idx)
        else:
            self.viewport_anchor_agents = []
            self.viewport_extent = None

    def _init_gaussian_structures(self, world: World, batch_dim: int, device: torch.device) -> None:
        # Initialize Gaussian centers to random positions spread across the arena
        # This ensures they start distributed, not all at the center
        self.locs = []
        for agent_idx in range(self.n_agents):
            agent_locs = []
            for gaussian_idx in range(self.n_gaussians):
                x_samples = self._torch_uniform(
                    (batch_dim, 1),
                    low=-self.xdim,
                    high=self.xdim,
                    device=device,
                    dtype=torch.float32,
                )
                y_samples = self._torch_uniform(
                    (batch_dim, 1),
                    low=-self.ydim,
                    high=self.ydim,
                    device=device,
                    dtype=torch.float32,
                )
                initial_loc = torch.cat([x_samples, y_samples], dim=-1)
                agent_locs.append(initial_loc)
            self.locs.append(agent_locs)

    def _init_gaussian_signs_and_magnitudes(self, batch_dim: int, device: torch.device) -> None:
        self.gaussian_signs = []
        self.gaussian_magnitudes = []
        for agent_idx in range(self.n_agents):
            ratio = self.negative_gaussian_ratio if isinstance(self.negative_gaussian_ratio, (int, float)) else self.negative_gaussian_ratio[agent_idx]
            n_negative = int(round(ratio * self.n_gaussians))
            n_positive = self.n_gaussians - n_negative
            signs_list = [-1] * n_negative + [1] * n_positive
            self._python_rng.shuffle(signs_list)
            agent_signs = []
            agent_magnitudes = []
            for gaussian_idx in range(self.n_gaussians):
                sign = signs_list[gaussian_idx]
                sign_tensor = torch.full((batch_dim,), sign, device=device, dtype=torch.float32)
                agent_signs.append(sign_tensor)
                if self.gaussian_magnitudes_provided is not None:
                    magnitude = self.gaussian_magnitudes_provided[agent_idx, gaussian_idx, :]
                else:
                    magnitude = self._torch_uniform(
                        (batch_dim,),
                        low=0.5,
                        high=1.5,
                        device=device,
                        dtype=torch.float32,
                    )
                agent_magnitudes.append(magnitude)
            self.gaussian_signs.append(agent_signs)
            self.gaussian_magnitudes.append(agent_magnitudes)
        
        # Initialize Perlin noise generators and spatial coordinates after Gaussian structures exist
        if self.dynamic_preferences and hasattr(self, "locs"):
            noise_seed = self.seed if self.seed is not None else random.randint(0, 2**31 - 1)
            self._perlin_noise_generators = {}
            self._gaussian_noise_coords = {}
            for agent_idx in range(self.n_agents):
                for gaussian_idx in range(self.n_gaussians):
                    # Separate generators for centers (x, y), covariance, signs, magnitudes
                    key_center = (agent_idx, gaussian_idx, "center")
                    key_cov = (agent_idx, gaussian_idx, "cov")
                    key_sign = (agent_idx, gaussian_idx, "sign")
                    key_magnitude = (agent_idx, gaussian_idx, "magnitude")
                    # Use different seeds for each parameter to ensure independence
                    self._perlin_noise_generators[key_center] = PerlinNoise(seed=noise_seed + hash(key_center) % 10000)
                    self._perlin_noise_generators[key_cov] = PerlinNoise(seed=noise_seed + hash(key_cov) % 10000)
                    self._perlin_noise_generators[key_sign] = PerlinNoise(seed=noise_seed + hash(key_sign) % 10000)
                    self._perlin_noise_generators[key_magnitude] = PerlinNoise(seed=noise_seed + hash(key_magnitude) % 10000)
                    
                    # Use initial Gaussian center position as fixed spatial coordinate for noise
                    # This ensures each Gaussian has unique evolution while staying smooth
                    initial_x = float(self.locs[agent_idx][gaussian_idx][0, X].item())
                    initial_y = float(self.locs[agent_idx][gaussian_idx][0, Y].item())
                    self._gaussian_noise_coords[(agent_idx, gaussian_idx)] = (initial_x, initial_y)

    def _parse_kwargs_to_configs(self, batch_dim: int, device: torch.device, kwargs: Dict):
        # Core world parameters
        self.seed = kwargs.pop("seed", None)
        if self.seed is not None:
            if not isinstance(self.seed, int):
                raise ValueError(f"seed must be an integer, got {type(self.seed)}")
            if self.seed < 0:
                raise ValueError("seed must be non-negative")

        self.n_agents = kwargs.pop("n_agents", 3)
        self.shared_rew = kwargs.pop("shared_rew", False)
        self.comms_range = kwargs.pop("comms_range", 0.0)
        self.lidar_range = kwargs.pop("lidar_range", 0.2)
        self.agent_radius = kwargs.pop("agent_radius", 0.025)
        self.xdim = kwargs.pop("xdim", 1)
        self.ydim = kwargs.pop("ydim", 1)
        self.grid_spacing = kwargs.pop("grid_spacing", 0.05)
        self.collisions = kwargs.pop("collisions", True)
        self.spawn_same_pos = kwargs.pop("spawn_same_pos", False)
        self.norm = kwargs.pop("norm", True)
        self.wrap_borders = kwargs.pop("wrap_borders", False)
        self.communication_in_degree = int(kwargs.pop("communication_in_degree", 3))
        if self.communication_in_degree < 0:
            raise ValueError("communication_in_degree must be non-negative")
        self.comm_dim = int(kwargs.pop("comm_dim", 4))
        if self.comm_dim < 0:
            raise ValueError("comm_dim must be non-negative")

        self.adversarial_ratio = float(kwargs.pop("adversarial_ratio", 0.0))
        if not (0.0 <= self.adversarial_ratio < 1.0):
            raise ValueError("adversarial_ratio must be in [0, 1)")

        self.enable_organizational_incentive = bool(
            kwargs.pop("enable_organizational_incentive", False)
        )
        self.incentive_strength = float(kwargs.pop("incentive_strength", 0.0))
        if self.incentive_strength < 0.0:
            raise ValueError("incentive_strength must be non-negative")

        # Gaussian parameters
        self.n_gaussians = kwargs.pop("n_gaussians", 3)
        # Wider default covariance so random Gaussians cover more of the arena.
        self.cov = kwargs.pop("cov", 0.15)
        self.negative_gaussian_ratio = kwargs.pop("negative_gaussian_ratio", 0.3)
        self.dynamic_preferences = bool(kwargs.pop("dynamic_preferences", False))
        self.preference_drift_speed = float(kwargs.pop("preference_drift_speed", 0.01))
        if self.preference_drift_speed < 0.0:
            raise ValueError("preference_drift_speed must be non-negative")
        
        # Perlin noise parameters for natural preference evolution
        self.perlin_noise_scale = float(kwargs.pop("perlin_noise_scale", 0.15))
        if self.perlin_noise_scale <= 0.0:
            raise ValueError("perlin_noise_scale must be positive")
        self.perlin_noise_speed = float(kwargs.pop("perlin_noise_speed", 0.1))
        if self.perlin_noise_speed < 0.0:
            raise ValueError("perlin_noise_speed must be non-negative")
        
        # Rate of change scales for each Gaussian parameter
        # Controls how fast each parameter evolves (higher = faster changes)
        default_evolution_rates = {
            "center": 1.0,      # Centers evolve at base rate
            "covariance": 0.5,  # Covariance evolves slower (half speed)
            "sign": 0.01,      # Signs evolve very slowly (1% speed)
            "magnitude": 0.8,   # Magnitudes evolve slightly slower
        }
        evolution_rates = kwargs.pop("preference_evolution_rates", default_evolution_rates)
        if not isinstance(evolution_rates, dict):
            raise ValueError("preference_evolution_rates must be a dictionary")
        
        # Validate and set evolution rates with defaults
        self.evolution_rate_center = float(evolution_rates.get("center", default_evolution_rates["center"]))
        self.evolution_rate_covariance = float(evolution_rates.get("covariance", default_evolution_rates["covariance"]))
        self.evolution_rate_sign = float(evolution_rates.get("sign", default_evolution_rates["sign"]))
        self.evolution_rate_magnitude = float(evolution_rates.get("magnitude", default_evolution_rates["magnitude"]))
        
        # Validate all rates are non-negative
        for rate_name, rate_value in [
            ("center", self.evolution_rate_center),
            ("covariance", self.evolution_rate_covariance),
            ("sign", self.evolution_rate_sign),
            ("magnitude", self.evolution_rate_magnitude),
        ]:
            if rate_value < 0.0:
                raise ValueError(f"preference_evolution_rates['{rate_name}'] must be non-negative, got {rate_value}")
        
        # Initialize Perlin noise generators for each (agent, gaussian, parameter) combination
        # This ensures independent evolution paths for each parameter
        if self.dynamic_preferences:
            noise_seed = self.seed if self.seed is not None else random.randint(0, 2**31 - 1)
            self._perlin_noise_generators = {}
            # Store fixed spatial coordinates for each Gaussian center (for smooth evolution)
            # Will be initialized after Gaussian structures are created
            self._gaussian_noise_coords = {}
            
            # Track time/step counter for noise evolution
            self._perlin_time = 0.0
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
            raise ValueError(f"negative_gaussian_ratio must be float or list, got {type(self.negative_gaussian_ratio)}")

        gaussian_magnitudes = kwargs.pop("gaussian_magnitudes", None)
        if gaussian_magnitudes is not None:
            if isinstance(gaussian_magnitudes, torch.Tensor):
                if gaussian_magnitudes.dim() == 2:
                    if gaussian_magnitudes.shape != (self.n_agents, self.n_gaussians):
                        raise ValueError(
                            f"gaussian_magnitudes must have shape ({self.n_agents}, {self.n_gaussians}), "
                            f"got {gaussian_magnitudes.shape}"
                        )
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

        # Visualization / topology
        topology_view_str = kwargs.pop("topology_view", "average")
        self.topology_view = topology_view_str
        _ = _to_topology_view(topology_view_str)  # will raise if invalid

        self.topology_agent_index = kwargs.pop("topology_agent_index", 0)
        if not isinstance(self.topology_agent_index, int):
            raise ValueError("topology_agent_index must be an integer")
        if self.topology_agent_index < 0 or self.topology_agent_index >= self.n_agents:
            raise ValueError(
                f"topology_agent_index must be in range [0, {self.n_agents}), got {self.topology_agent_index}"
            )

        self.show_side_plots = kwargs.pop("show_side_plots", True)
        self.side_plot_size = kwargs.pop("side_plot_size", 0.2)
        self.side_plot_spacing = kwargs.pop("side_plot_spacing", 0.1)
        self.side_plot_padding = kwargs.pop("side_plot_padding", 1.2)
        self.border_width = kwargs.pop("border_width", 0.03)
        self.alpha_plot: float = 0.5

        # Aggregation
        aggregation_method_str = kwargs.pop("aggregation_method", "mean")
        _ = _to_aggregation_method(aggregation_method_str)  # validate
        self.aggregation_method = aggregation_method_str
        if self.aggregation_method == "weighted_mean":
            aggregation_weights = kwargs.pop("aggregation_weights", None)
            if aggregation_weights is None:
                uniform_weights = torch.ones(self.n_agents, device=device, dtype=torch.float32) / self.n_agents
                self.aggregation_weights = uniform_weights.unsqueeze(0).expand(batch_dim, -1)
            else:
                if not isinstance(aggregation_weights, torch.Tensor):
                    aggregation_weights = torch.tensor(aggregation_weights, device=device, dtype=torch.float32)
                if aggregation_weights.dim() == 1:
                    if len(aggregation_weights) != self.n_agents:
                        raise ValueError(f"aggregation_weights must have length {self.n_agents}, got {len(aggregation_weights)}")
                    self.aggregation_weights = aggregation_weights.unsqueeze(0).expand(batch_dim, -1)
                elif aggregation_weights.dim() == 2:
                    if aggregation_weights.shape != (batch_dim, self.n_agents):
                        raise ValueError(
                            f"aggregation_weights must have shape ({batch_dim}, {self.n_agents}), got {aggregation_weights.shape}"
                        )
                    self.aggregation_weights = aggregation_weights
                else:
                    raise ValueError("aggregation_weights must be 1D or 2D tensor")
                self.aggregation_weights = self.aggregation_weights / self.aggregation_weights.sum(dim=-1, keepdim=True)
        else:
            self.aggregation_weights = None
        self.aggregation_p_value = float(kwargs.pop("aggregation_p_value", 2.0))
        if self.aggregation_p_value < 1.0:
            raise ValueError("aggregation_p_value must be >= 1.0")
        self.conviction_weighting = bool(kwargs.pop("conviction_weighting", False))

        # Physics
        self.inertial_mobility = kwargs.pop("inertial_mobility", True)
        self.impulse_strength = kwargs.pop("impulse_strength", 0.4)
        self.damping_coefficient = kwargs.pop("damping_coefficient", 0.98)
        self.restoration_strength = kwargs.pop("restoration_strength", 0.01)
        self.max_velocity = kwargs.pop("max_velocity", None)
        self.physics_dt = float(kwargs.pop("physics_dt", 1.0))
        if self.physics_dt <= 0.0:
            raise ValueError("physics_dt must be > 0")
        self.physics_substeps = int(kwargs.pop("physics_substeps", 4))
        if self.physics_substeps < 1:
            raise ValueError("physics_substeps must be >= 1")
        max_impulse_mag = kwargs.pop("max_impulse_magnitude", None)
        self.max_impulse_magnitude = (
            float(max_impulse_mag) if max_impulse_mag is not None else None
        )
        self.velocity_blend = float(kwargs.pop("physics_velocity_blend", 0.35))
        if not (0.0 < self.velocity_blend <= 1.0):
            raise ValueError("physics_velocity_blend must be in (0, 1]")

        self.enable_social_conformity_force = bool(
            kwargs.pop("enable_social_conformity_force", False)
        )
        self.social_conformity_strength = float(
            kwargs.pop("social_conformity_strength", 0.0)
        )
        if self.social_conformity_strength < 0.0:
            raise ValueError("social_conformity_strength must be non-negative")
        self.liquid_democracy_strength = float(
            kwargs.pop("liquid_democracy_strength", 0.0)
        )
        if self.liquid_democracy_strength < 0.0:
            raise ValueError("liquid_democracy_strength must be non-negative")
        self.social_conformity_neighbors = int(
            kwargs.pop("social_conformity_neighbors", 3)
        )
        if self.social_conformity_neighbors < 0:
            raise ValueError("social_conformity_neighbors must be non-negative")

        # Ideal outcome and convergence
        ideal_method_str = kwargs.pop("ideal_outcome_method", "social_welfare")
        _ = _to_ideal_outcome_method(ideal_method_str)  # validate
        self.ideal_outcome_method = ideal_method_str
        self.distance_method = kwargs.pop("distance_method", "euclidean")
        _ = _to_distance_method(self.distance_method)  # validate
        self.minkowski_p = kwargs.pop("minkowski_p", 2.0)
        self.show_ideal_outcome = kwargs.pop("show_ideal_outcome", True)
        self.convergence_threshold = kwargs.pop("convergence_threshold", 0.01)
        self.convergence_window = kwargs.pop("convergence_window", 10)
        self.equilibrium_check_interval = kwargs.pop("equilibrium_check_interval", 5)

        # Outcome visualization
        self.show_outcome_point = kwargs.pop("show_outcome_point", True)
        self.show_outcome_path = kwargs.pop("show_outcome_path", True)
        self.outcome_path_max_length = kwargs.pop("outcome_path_max_length", None)

        # Performance toggles
        self.stateless_learning = bool(kwargs.pop("stateless_learning", False))
        self.fast_mode = kwargs.pop("fast_mode", False)
        self.normalization_interval = int(
            kwargs.pop("normalization_interval", DEFAULT_NORMALIZATION_INTERVAL)
        )
        if self.normalization_interval < 1:
            raise ValueError("normalization_interval must be >= 1")
        self.render_update_interval = int(
            kwargs.pop("render_update_interval", DEFAULT_RENDER_UPDATE_INTERVAL)
        )
        if self.render_update_interval < 1:
            raise ValueError("render_update_interval must be >= 1")
        self.enable_torch_compile = kwargs.pop("enable_torch_compile", False)
        reward_scheme_str = kwargs.pop("reward_scheme", "linear")
        self.reward_scheme = reward_scheme_str
        _ = _to_reward_scheme(reward_scheme_str)  # validate
        self.reward_exp_k = float(kwargs.pop("reward_exp_k", 5.0))
        self.leak_preferences = bool(kwargs.pop("leak_preferences", False))

        self.world_config = WorldConfig(
            n_agents=self.n_agents,
            shared_rew=self.shared_rew,
            comms_range=self.comms_range,
            lidar_range=self.lidar_range,
            agent_radius=self.agent_radius,
            xdim=self.xdim,
            ydim=self.ydim,
            grid_spacing=self.grid_spacing,
            collisions=self.collisions,
            spawn_same_pos=self.spawn_same_pos,
            norm=self.norm,
            wrap_borders=self.wrap_borders,
        )
        self.gaussian_config = GaussianConfig(
            n_gaussians=self.n_gaussians,
            cov=self.cov,
            negative_gaussian_ratio=self.negative_gaussian_ratio,
            gaussian_magnitudes_provided=self.gaussian_magnitudes_provided,
        )
        self.visualization_config = VisualizationConfig(
            topology_view=_to_topology_view(self.topology_view),
            topology_agent_index=self.topology_agent_index,
            show_side_plots=self.show_side_plots,
            side_plot_size=self.side_plot_size,
            side_plot_spacing=self.side_plot_spacing,
            side_plot_padding=self.side_plot_padding,
            border_width=self.border_width,
            show_outcome_point=self.show_outcome_point,
            show_outcome_path=self.show_outcome_path,
            outcome_path_max_length=self.outcome_path_max_length,
            alpha_plot=self.alpha_plot,
        )
        self.aggregation_config = AggregationConfig(
            method=_to_aggregation_method(self.aggregation_method),
            weights=self.aggregation_weights,
            p_value=self.aggregation_p_value,
        )
        self.physics_config = PhysicsConfig(
            enabled=self.inertial_mobility,
            impulse_strength=self.impulse_strength,
            damping_coefficient=self.damping_coefficient,
            restoration_strength=self.restoration_strength,
            max_velocity=self.max_velocity,
            time_delta=self.physics_dt,
            substeps=self.physics_substeps,
            max_impulse_magnitude=self.max_impulse_magnitude,
            velocity_blend=self.velocity_blend,
        )
        self.convergence_config = ConvergenceConfig(
            ideal_outcome_method=_to_ideal_outcome_method(self.ideal_outcome_method),
            show_ideal_outcome=self.show_ideal_outcome,
            convergence_threshold=self.convergence_threshold,
            convergence_window=self.convergence_window,
            equilibrium_check_interval=self.equilibrium_check_interval,
            distance_method=_to_distance_method(self.distance_method),
            minkowski_p=self.minkowski_p,
        )

    def _initialize_rngs(self, device: torch.device) -> None:
        base_seed = (
            self.seed
            if self.seed is not None
            else random.SystemRandom().randint(0, 2**63 - 1)
        )
        self._base_seed = base_seed
        self._python_rng = random.Random(base_seed)
        self._torch_generators: Dict[Tuple[str, Optional[int]], torch.Generator] = {}
        self._torch_generator_order: List[Tuple[str, Optional[int]]] = []
        self._torch_generator_seeds: Dict[
            Tuple[str, Optional[int]], int
        ] = {}
        self._get_torch_generator(device)

    def _get_torch_generator(self, device: torch.device) -> torch.Generator:
        key = (device.type, device.index)
        generator = self._torch_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator_seed = self._python_rng.randrange(0, 2**63 - 1)
            generator.manual_seed(generator_seed)
            self._torch_generators[key] = generator
            self._torch_generator_seeds[key] = generator_seed
            self._torch_generator_order.append(key)
        return generator

    def _rewind_rngs(self) -> None:
        self._python_rng = random.Random(self._base_seed)
        for key in self._torch_generator_order:
            generator_seed = self._python_rng.randrange(0, 2**63 - 1)
            device_type, device_index = key
            if device_index is None:
                device = torch.device(device_type)
            else:
                device = torch.device(f"{device_type}:{device_index}")
            generator = torch.Generator(device=device)
            generator.manual_seed(generator_seed)
            self._torch_generators[key] = generator
            self._torch_generator_seeds[key] = generator_seed

    def _torch_uniform(
        self,
        shape: Tuple[int, ...],
        low: float,
        high: float,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        generator = self._get_torch_generator(device)
        rand = torch.rand(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        return rand * (high - low) + low

    def _torch_randn(
        self,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        generator = self._get_torch_generator(device)
        return torch.randn(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def _update_dynamic_preferences(self, env_index: int = None) -> None:
        """
        Evolves all Gaussian parameters using Perlin noise for natural, terrain-like changes.
        Updates centers (μ), covariance (σ), signs (s), and magnitudes (m) dynamically.
        """
        if not self.dynamic_preferences:
            return

        batch_dim = self.world.batch_dim
        device = self.world.device
        target_batch = batch_dim if env_index is None else 1
        
        # Update time for Perlin noise evolution
        self._perlin_time += self.perlin_noise_speed * self.physics_dt
        
        # Invalidate side plot cache for dynamic preferences
        if hasattr(self, "_side_plot_geoms_cache"):
            if env_index is None:
                self._side_plot_geoms_cache = [None] * batch_dim
            else:
                self._side_plot_geoms_cache[env_index] = None
        
        # Invalidate main plot cache
        if hasattr(self, "_cached_render_geoms"):
            self._cached_render_geoms = None

        for agent_idx in range(self.n_agents):
            for gaussian_idx in range(self.n_gaussians):
                # Get noise generators for this (agent, gaussian) combination
                key_center = (agent_idx, gaussian_idx, "center")
                key_cov = (agent_idx, gaussian_idx, "cov")
                key_sign = (agent_idx, gaussian_idx, "sign")
                key_magnitude = (agent_idx, gaussian_idx, "magnitude")
                
                noise_center = self._perlin_noise_generators[key_center]
                noise_cov = self._perlin_noise_generators[key_cov]
                noise_sign = self._perlin_noise_generators[key_sign]
                noise_magnitude = self._perlin_noise_generators[key_magnitude]
                
                # Get current values
                loc_tensor = self.locs[agent_idx][gaussian_idx]
                cov_tensor = self.gaussian_covs[agent_idx][gaussian_idx]
                sign_tensor = self.gaussian_signs[agent_idx][gaussian_idx]
                magnitude_tensor = self.gaussian_magnitudes[agent_idx][gaussian_idx]
                
                # Update centers (μ) using 3D noise: (fixed_x, fixed_y, time)
                # Use fixed spatial coordinates for each Gaussian to ensure smooth evolution
                # This prevents jumps when centers move
                fixed_x, fixed_y = self._gaussian_noise_coords[(agent_idx, gaussian_idx)]
                if env_index is None:
                    for batch_idx in range(batch_dim):
                        # Sample noise at fixed spatial coordinates + time
                        noise_x = noise_center.noise_3d(
                            fixed_x * self.perlin_noise_scale,
                            fixed_y * self.perlin_noise_scale,
                            self._perlin_time
                        )
                        noise_y = noise_center.noise_3d(
                            (fixed_x + 100) * self.perlin_noise_scale,  # Offset for independence
                            (fixed_y + 100) * self.perlin_noise_scale,
                            self._perlin_time
                        )
                        
                        # Scale noise by drift speed and apply, with evolution rate scaling
                        drift_x = noise_x * self.preference_drift_speed * self.physics_dt * self.evolution_rate_center
                        drift_y = noise_y * self.preference_drift_speed * self.physics_dt * self.evolution_rate_center
                        loc_tensor[batch_idx, X] += drift_x
                        loc_tensor[batch_idx, Y] += drift_y
                        
                        # Update covariance (σ) using 1D noise (time) with evolution rate scaling
                        noise_cov_val = noise_cov.noise_1d(self._perlin_time * self.evolution_rate_covariance + gaussian_idx * 10)
                        # Map from [-1, 1] to [0.05, 0.3] range
                        # Interpolate smoothly towards target
                        current_cov = float(cov_tensor[batch_idx].item())
                        target_cov = 0.05 + (noise_cov_val + 1.0) / 2.0 * (0.3 - 0.05)
                        new_cov = current_cov + (target_cov - current_cov) * self.evolution_rate_covariance
                        cov_tensor[batch_idx] = new_cov
                        
                        # Update sign (s) using very smooth, gradual interpolation with evolution rate scaling
                        noise_sign_val = noise_sign.noise_1d(self._perlin_time * self.evolution_rate_sign + gaussian_idx * 20)
                        # Current sign value is smoothly interpolated towards target
                        current_sign = float(sign_tensor[batch_idx].item())
                        target_sign = math.tanh(noise_sign_val * 0.5)  # Very gentle target
                        # Smooth interpolation scaled by evolution rate
                        smooth_sign = current_sign + (target_sign - current_sign) * self.evolution_rate_sign
                        sign_tensor[batch_idx] = smooth_sign
                        
                        # Update magnitude (m) using noise with evolution rate scaling
                        noise_mag_val = noise_magnitude.noise_1d(self._perlin_time * self.evolution_rate_magnitude + gaussian_idx * 30)
                        # Interpolate smoothly towards target
                        current_magnitude = float(magnitude_tensor[batch_idx].item())
                        target_magnitude = 0.5 + (noise_mag_val + 1.0) / 2.0 * (1.5 - 0.5)
                        new_magnitude = current_magnitude + (target_magnitude - current_magnitude) * self.evolution_rate_magnitude
                        magnitude_tensor[batch_idx] = new_magnitude
                    
                    # Clamp positions to bounds
                    if self.wrap_borders:
                        self._wrap_position_tensor(loc_tensor, self.xdim, self.ydim)
                    else:
                        loc_tensor[:, X].clamp_(-self.xdim, self.xdim)
                        loc_tensor[:, Y].clamp_(-self.ydim, self.ydim)
                else:
                    # Single environment update
                    # Use fixed spatial coordinates for smooth evolution
                    fixed_x, fixed_y = self._gaussian_noise_coords[(agent_idx, gaussian_idx)]
                    
                    noise_x = noise_center.noise_3d(
                        fixed_x * self.perlin_noise_scale,
                        fixed_y * self.perlin_noise_scale,
                        self._perlin_time
                    )
                    noise_y = noise_center.noise_3d(
                        (fixed_x + 100) * self.perlin_noise_scale,
                        (fixed_y + 100) * self.perlin_noise_scale,
                        self._perlin_time
                    )
                    
                    drift_x = noise_x * self.preference_drift_speed * self.physics_dt * self.evolution_rate_center
                    drift_y = noise_y * self.preference_drift_speed * self.physics_dt * self.evolution_rate_center
                    loc_tensor[env_index, X] += drift_x
                    loc_tensor[env_index, Y] += drift_y
                    
                    # Update covariance with evolution rate scaling
                    noise_cov_val = noise_cov.noise_1d(self._perlin_time * self.evolution_rate_covariance + gaussian_idx * 10)
                    current_cov = float(cov_tensor[env_index].item())
                    target_cov = 0.05 + (noise_cov_val + 1.0) / 2.0 * (0.3 - 0.05)
                    new_cov = current_cov + (target_cov - current_cov) * self.evolution_rate_covariance
                    cov_tensor[env_index] = new_cov
                    
                    # Update sign using smooth interpolation with evolution rate scaling
                    noise_sign_val = noise_sign.noise_1d(self._perlin_time * self.evolution_rate_sign + gaussian_idx * 20)
                    current_sign = float(sign_tensor[env_index].item())
                    target_sign = math.tanh(noise_sign_val * 0.5)  # Very gentle target
                    smooth_sign = current_sign + (target_sign - current_sign) * self.evolution_rate_sign
                    sign_tensor[env_index] = smooth_sign
                    
                    # Update magnitude with evolution rate scaling
                    noise_mag_val = noise_magnitude.noise_1d(self._perlin_time * self.evolution_rate_magnitude + gaussian_idx * 30)
                    current_magnitude = float(magnitude_tensor[env_index].item())
                    target_magnitude = 0.5 + (noise_mag_val + 1.0) / 2.0 * (1.5 - 0.5)
                    new_magnitude = current_magnitude + (target_magnitude - current_magnitude) * self.evolution_rate_magnitude
                    magnitude_tensor[env_index] = new_magnitude
                    
                    # Clamp positions
                    if self.wrap_borders:
                        self._wrap_position_tensor(loc_tensor[env_index:env_index+1], self.xdim, self.ydim)
                    else:
                        loc_tensor[env_index, X].clamp_(-self.xdim, self.xdim)
                        loc_tensor[env_index, Y].clamp_(-self.ydim, self.ydim)

        self._refresh_preference_tensors()
        if self.norm:
            self.normalize_pdfs(env_index=env_index, force=True)
        self._update_agent_ideal_points(env_index=env_index)

    def _update_agent_ideal_points(self, env_index: int = None) -> None:
        """Recompute each agent's ideal point under the current preference landscape."""
        if not hasattr(self, "_density_grid_cache"):
            return
        grid = self._density_grid_cache.get("grid")
        if grid is None:
            return

        env_indices = (
            range(self.world.batch_dim) if env_index is None else [env_index]
        )
        for env_idx in env_indices:
            for agent_idx in range(self.n_agents):
                samples = self.sample_single_env(
                    grid,
                    env_idx,
                    agent_index=agent_idx,
                    norm=False,
                )
                best_grid_idx = torch.argmax(samples)
                ideal_point = grid[best_grid_idx]
                self.agent_ideal_points[env_idx, agent_idx, :] = ideal_point

    def reset_world_at(self, env_index: int = None):
        device = self.world.device
        batch_dim = self.world.batch_dim

        if env_index is None:
            self._rewind_rngs()
            # Don't reset Perlin noise time counter - let it continue smoothly
            # This ensures continuous evolution even after world resets

        def _clear_histories(index: Optional[int]) -> None:
            if index is None:
                for history in self.outcome_history:
                    history.clear()
                for history in self.position_history:
                    history.clear()
                self.converged[:] = False
                self.convergence_step[:] = -1
            else:
                self.outcome_history[index].clear()
                self.position_history[index].clear()
                self.converged[index] = False
                self.convergence_step[index] = -1

        _clear_histories(env_index)
        if env_index is None:
            self.step_count = 0

        # For dynamic preferences, keep current Gaussian parameters and let them evolve smoothly
        # For static preferences, reset to random initial values
        if not self.dynamic_preferences:
            # Randomize Gaussian centers
            target_batch = batch_dim if env_index is None else 1
            for agent_idx in range(self.n_agents):
                for gaussian_idx in range(self.n_gaussians):
                    x_samples = self._torch_uniform(
                        (target_batch, 1),
                        low=-self.xdim,
                        high=self.xdim,
                        device=device,
                        dtype=torch.float32,
                    )
                    y_samples = self._torch_uniform(
                        (target_batch, 1),
                        low=-self.ydim,
                        high=self.ydim,
                        device=device,
                        dtype=torch.float32,
                    )
                    new_loc = torch.cat([x_samples, y_samples], dim=-1)
                    if env_index is None:
                        self.locs[agent_idx][gaussian_idx] = new_loc
                    else:
                        self.locs[agent_idx][gaussian_idx][env_index] = new_loc[0]

            # Re-initialize Gaussian signs and magnitudes on reset
            for agent_idx in range(self.n_agents):
                ratio = (
                    self.negative_gaussian_ratio
                    if isinstance(self.negative_gaussian_ratio, (int, float))
                    else self.negative_gaussian_ratio[agent_idx]
                )
                n_negative = int(round(ratio * self.n_gaussians))
                n_positive = self.n_gaussians - n_negative
                signs_list = [-1] * n_negative + [1] * n_positive
                self._python_rng.shuffle(signs_list)

                for gaussian_idx, sign in enumerate(signs_list):
                    if env_index is None:
                        self.gaussian_signs[agent_idx][gaussian_idx][:] = sign
                        if self.gaussian_magnitudes_provided is None:
                            new_magnitude = self._torch_uniform(
                                (batch_dim,),
                                low=0.5,
                                high=1.5,
                                device=device,
                                dtype=torch.float32,
                            )
                            self.gaussian_magnitudes[agent_idx][gaussian_idx][:] = new_magnitude
                    else:
                        self.gaussian_signs[agent_idx][gaussian_idx][env_index] = sign
                        if self.gaussian_magnitudes_provided is None:
                            new_magnitude = self._torch_uniform(
                                (1,),
                                low=0.5,
                                high=1.5,
                                device=device,
                                dtype=torch.float32,
                            )
                            self.gaussian_magnitudes[agent_idx][gaussian_idx][env_index] = new_magnitude[0]
        # For dynamic preferences, parameters persist and continue evolving - no reset needed

        self._refresh_preference_tensors()

        if env_index is None:
            self.max_pdf[:] = 0
            self.min_pdf[:] = float("inf")
        else:
            self.max_pdf[env_index] = 0
            self.min_pdf[env_index] = float("inf")
        self.normalize_pdfs(env_index=env_index, force=True)

        self._update_agent_ideal_points(env_index=env_index)

        if env_index is None:
            self._side_plot_geoms_cache = [None] * batch_dim
        else:
            self._side_plot_geoms_cache[env_index] = None

        # Reset voting agent positions and velocities
        for agent in self._voting_agents:
            idx = agent.scenario_index
            pos_samples = torch.cat(
                [
                    self._torch_uniform(
                        (batch_dim if env_index is None else 1, 1),
                        low=-self.agent_xspawn_range,
                        high=self.agent_xspawn_range,
                        device=device,
                        dtype=torch.float32,
                    ),
                    self._torch_uniform(
                        (batch_dim if env_index is None else 1, 1),
                        low=-self.agent_yspawn_range,
                        high=self.agent_yspawn_range,
                        device=device,
                        dtype=torch.float32,
                    ),
                ],
                dim=-1,
            )
            agent.set_pos(pos_samples, batch_index=env_index)
            if env_index is None:
                self.prev_velocities[:, idx, :] = 0.0
                agent.state.vel[:] = 0.0
            else:
                self.prev_velocities[env_index, idx, :] = 0.0
                agent.state.vel[env_index] = 0.0

        # Reset viewport anchors
        if (
            hasattr(self, "viewport_anchor_agents")
            and self.viewport_anchor_agents
            and self.viewport_extent is not None
        ):
            anchor_positions = [
                (-self.viewport_extent, -self.viewport_extent),
                (-self.viewport_extent, self.viewport_extent),
                (self.viewport_extent, -self.viewport_extent),
                (self.viewport_extent, self.viewport_extent),
            ]
            for anchor_agent, (ax, ay) in zip(
                self.viewport_anchor_agents, anchor_positions
            ):
                pos = torch.tensor([ax, ay], device=device, dtype=torch.float32)
                if env_index is None:
                    for env_idx in range(batch_dim):
                        anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_idx)
                else:
                    anchor_agent.set_pos(pos.unsqueeze(0), batch_index=env_index)

    # ------------------------------------------------------------------
    # Preference sampling
    # ------------------------------------------------------------------
    def _sample_batch(self, agent_index: int, positions: Tensor, norm: bool) -> Tensor:
        positions = positions.to(self.world.device)
        if self.wrap_borders:
            out_of_bounds = torch.zeros(
                positions.shape[0], device=self.world.device, dtype=torch.bool
            )
        else:
            out_of_bounds = (
                (positions[:, X] < -self.xdim)
                | (positions[:, X] > self.xdim)
                | (positions[:, Y] < -self.ydim)
                | (positions[:, Y] > self.ydim)
            )

        adjusted = positions.clone()
        if self.wrap_borders:
            adjusted = self._wrap_position_tensor(adjusted, self.xdim, self.ydim)
        else:
            adjusted[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
            adjusted[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index]  # (G, B, 2)
        signs = self._gaussian_signs_tensor[agent_index]  # (G, B)
        magnitudes = self._gaussian_magnitudes_tensor[agent_index]  # (G, B)
        
        # Handle both static (shared) and dynamic (per-agent) precision/norm_consts
        if self.dynamic_preferences and hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 4:
            # Dynamic: (n_agents, n_gaussians, batch_dim, 2)
            precision = self._gaussian_precisions[agent_index]  # (G, B, 2)
            norm_consts = self._gaussian_norm_consts[agent_index]  # (G, B)
        else:
            # Static: (n_gaussians, 2) or fallback to old structure
            if hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 2:
                precision = self._gaussian_precisions.unsqueeze(1)  # (G, 1, 2)
                norm_consts = self._gaussian_norm_consts.unsqueeze(1)  # (G, 1)
                # For static, signs and magnitudes need to be broadcast to match
                if signs.dim() == 1:
                    signs = signs.unsqueeze(1)  # (G, 1)
                if magnitudes.dim() == 1:
                    magnitudes = magnitudes.unsqueeze(1)  # (G, 1)
            else:
                # Fallback: use default cov
                cov_tensor = torch.tensor(self.covs, device=self.world.device, dtype=torch.float32)
                precision = torch.stack((1.0 / cov_tensor, 1.0 / cov_tensor), dim=-1).unsqueeze(1)  # (G, 1, 2)
                norm_consts = (1.0 / (2 * math.pi * cov_tensor)).unsqueeze(1)  # (G, 1)
                if signs.dim() == 1:
                    signs = signs.unsqueeze(1)  # (G, 1)
                if magnitudes.dim() == 1:
                    magnitudes = magnitudes.unsqueeze(1)  # (G, 1)

        # adjusted: (N, 2) where N can be batch_dim or grid_size * batch_dim
        # means: (G, batch_dim, 2)
        # We need to handle broadcasting correctly
        N = adjusted.shape[0]
        B = means.shape[1]  # batch_dim
        
        if N == B:
            # Standard case: evaluating batch_dim positions
            diff = adjusted.unsqueeze(0) - means  # (1, B, 2) - (G, B, 2) -> (G, B, 2)
        else:
            # Grid search case: evaluating N positions (N = grid_size * batch_dim)
            # Expand means to match: (G, B, 2) -> (G, 1, B, 2) -> (G, N//B, B, 2) -> (G, N, 2)
            # Actually simpler: expand means to (G, N, 2) by repeating batch_dim
            if N % B == 0:
                # Repeat means along batch dimension
                means_expanded = means.repeat_interleave(N // B, dim=1)  # (G, N, 2)
                diff = adjusted.unsqueeze(0) - means_expanded  # (1, N, 2) - (G, N, 2) -> (G, N, 2)
            else:
                raise ValueError(f"Position tensor length {N} must be a multiple of batch_dim {B}")
        
        diff = self._wrap_difference_tensor(diff)
        
        # Handle precision shape: if (G, B, 2), expand to (G, N, 2); if (G, 1, 2), broadcast
        if precision.dim() == 3:
            if precision.shape[1] == 1:
                # Static: (G, 1, 2) -> expand to (G, N, 2)
                precision_expanded = precision.expand(-1, N, -1)  # (G, N, 2)
                norm_consts_expanded = norm_consts.expand(-1, N)  # (G, N)
            else:
                # Dynamic: (G, B, 2) -> expand to (G, N, 2)
                if N == B:
                    precision_expanded = precision
                    norm_consts_expanded = norm_consts
                else:
                    precision_expanded = precision.repeat_interleave(N // B, dim=1)  # (G, N, 2)
                    norm_consts_expanded = norm_consts.repeat_interleave(N // B, dim=1)  # (G, N)
        else:
            precision_expanded = precision.unsqueeze(1).expand(-1, N, -1)  # (G, N, 2)
            norm_consts_expanded = norm_consts.unsqueeze(1).expand(-1, N)  # (G, N)
        
        quad = (diff * diff * precision_expanded).sum(dim=-1)  # (G, N)
        pdf = torch.exp(-0.5 * quad) * norm_consts_expanded  # (G, N)
        
        # Expand signs and magnitudes to match: (G, B) or (G, 1) -> (G, N)
        if signs.shape[1] == 1:
            signs_expanded = signs.expand(-1, N)  # (G, N)
        elif signs.shape[1] == B:
            if N == B:
                signs_expanded = signs
            else:
                signs_expanded = signs.repeat_interleave(N // B, dim=1)  # (G, N)
        else:
            signs_expanded = signs
        
        if magnitudes.shape[1] == 1:
            magnitudes_expanded = magnitudes.expand(-1, N)  # (G, N)
        elif magnitudes.shape[1] == B:
            if N == B:
                magnitudes_expanded = magnitudes
            else:
                magnitudes_expanded = magnitudes.repeat_interleave(N // B, dim=1)  # (G, N)
        else:
            magnitudes_expanded = magnitudes
        
        values = (pdf * signs_expanded * magnitudes_expanded).sum(dim=0)  # (N,)

        is_adversarial = False
        if (
            hasattr(self, "_voting_agents")
            and 0 <= agent_index < len(self._voting_agents)
        ):
            is_adversarial = getattr(
                self._voting_agents[agent_index], "is_adversarial", False
            )
        if is_adversarial:
            values = -values

        if norm:
            min_pdf = self.min_pdf[:, agent_index]
            max_pdf = self.max_pdf[:, agent_index]
            pdf_range = torch.clamp(max_pdf - min_pdf, min=EPS)
            values = torch.clamp((values - min_pdf) / pdf_range, 0.0, 1.0)

        return torch.where(out_of_bounds, torch.zeros_like(values), values)

    def _invoke_sample_batch(
        self, agent_index: int, positions: Tensor, norm: bool
    ) -> Tensor:
        if getattr(self, "_compiled_sample", None):
            return self._compiled_sample(agent_index, positions, norm)
        return self._sample_batch(agent_index, positions, norm)

    def sample(self, pos: Tensor, agent_index: int, norm: bool = True) -> Tensor:
        device = self.world.device
        pos = pos.view(-1, self.world.dim_p).to(device)
        batch_dim = self.world.batch_dim

        if pos.shape[0] == batch_dim:
            return self._invoke_sample_batch(agent_index, pos, norm)

        if pos.shape[0] % batch_dim != 0:
            raise ValueError(
                "Position tensor length must be a multiple of the environment batch size."
            )

        chunks = pos.view(-1, batch_dim, self.world.dim_p)
        outputs = [
            self._invoke_sample_batch(agent_index, chunk, norm) for chunk in chunks
        ]
        return torch.stack(outputs, dim=0).reshape(-1)

    def sample_single_env(
        self,
        pos: Tensor,
        env_index: int,
        agent_index: int,
        norm: bool = True,
    ) -> Tensor:
        device = self.world.device
        pos = pos.view(-1, self.world.dim_p).to(device)

        if self.wrap_borders:
            out_of_bounds = torch.zeros(
                pos.shape[0], device=device, dtype=torch.bool
            )
        else:
            out_of_bounds = (
                (pos[:, X] < -self.xdim)
                | (pos[:, X] > self.xdim)
                | (pos[:, Y] < -self.ydim)
                | (pos[:, Y] > self.ydim)
            )

        adjusted = pos.clone()
        if self.wrap_borders:
            adjusted = self._wrap_position_tensor(adjusted, self.xdim, self.ydim)
        else:
            adjusted[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
            adjusted[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index, :, env_index, :]  # (G, 2)
        signs = self._gaussian_signs_tensor[agent_index, :, env_index]
        magnitudes = self._gaussian_magnitudes_tensor[agent_index, :, env_index]
        
        # Handle both static (shared) and dynamic (per-agent) precision/norm_consts
        if self.dynamic_preferences and hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 4:
            # Dynamic: (n_agents, n_gaussians, batch_dim, 2)
            precision = self._gaussian_precisions[agent_index, :, env_index, :]  # (G, 2)
            norm_consts = self._gaussian_norm_consts[agent_index, :, env_index]  # (G,)
        else:
            # Static: (n_gaussians, 2) or fallback to old structure
            if hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 2:
                precision = self._gaussian_precisions  # (G, 2)
                norm_consts = self._gaussian_norm_consts  # (G,)
            else:
                # Fallback: use default cov
                cov_tensor = torch.tensor(self.covs, device=device, dtype=torch.float32)
                precision = torch.stack((1.0 / cov_tensor, 1.0 / cov_tensor), dim=-1)  # (G, 2)
                norm_consts = 1.0 / (2 * math.pi * cov_tensor)  # (G,)

        diff = adjusted.unsqueeze(1) - means.unsqueeze(0)  # (N, 1, 2) - (1, G, 2) -> (N, G, 2)
        diff = self._wrap_difference_tensor(diff)
        quad = (diff * diff * precision.unsqueeze(0)).sum(dim=-1)  # (N, G)
        pdf = torch.exp(-0.5 * quad) * norm_consts.unsqueeze(0)  # (N, G)
        # signs and magnitudes are already (G,) for single env, so unsqueeze(0) gives (1, G) which broadcasts correctly
        values = (pdf * signs.unsqueeze(0) * magnitudes.unsqueeze(0)).sum(dim=-1)  # (N,)

        is_adversarial = False
        if (
            hasattr(self, "_voting_agents")
            and 0 <= agent_index < len(self._voting_agents)
        ):
            is_adversarial = getattr(
                self._voting_agents[agent_index], "is_adversarial", False
            )
        if is_adversarial:
            values = -values

        if norm:
            min_pdf = self.min_pdf[env_index, agent_index]
            max_pdf = self.max_pdf[env_index, agent_index]
            pdf_range = torch.clamp(max_pdf - min_pdf, min=EPS)
            values = torch.clamp((values - min_pdf) / pdf_range, 0.0, 1.0)

        return torch.where(out_of_bounds, torch.zeros_like(values), values)

    def normalize_pdfs(self, env_index: int = None, force: bool = False):
        if force:
            self._normalization_step = 0
        else:
            self._normalization_step += 1
            if self.fast_mode and (
                self._normalization_step % self.normalization_interval != 0
            ):
                return

        device = self.world.device
        if (
            not hasattr(self, "_density_grid_cache")
            or self._density_grid_cache["spacing"] != self.grid_spacing
            or self._density_grid_cache["device"] != device
            or self._density_grid_cache["xdim"] != self.xdim
            or self._density_grid_cache["ydim"] != self.ydim
        ):
            xpoints = torch.arange(
                -self.xdim, self.xdim, self.grid_spacing, device=device
            )
            ypoints = torch.arange(
                -self.ydim, self.ydim, self.grid_spacing, device=device
            )
            ygrid, xgrid = torch.meshgrid(ypoints, xpoints, indexing="ij")
            grid = torch.stack((xgrid, ygrid), dim=-1).reshape(-1, 2)
            self._density_grid_cache = {
                "grid": grid,
                "spacing": self.grid_spacing,
                "device": device,
                "xdim": self.xdim,
                "ydim": self.ydim,
            }
        grid = self._density_grid_cache["grid"]

        env_indices = (
            range(self.world.batch_dim) if env_index is None else [env_index]
        )

        for env_idx in env_indices:
            self.max_pdf[env_idx] = 0
            self.min_pdf[env_idx] = float("inf")
            for agent_idx in range(self.n_agents):
                samples = self.sample_single_env(
                    grid, env_idx, agent_index=agent_idx, norm=False
                )
                self.max_pdf[env_idx, agent_idx] = samples.max()
                self.min_pdf[env_idx, agent_idx] = samples.min()

    # Backward-compat alias for original misspelling
    nomrlize_pdf = normalize_pdfs

    def _analytic_preference_gradient(
        self, agent_index: int, positions: Tensor
    ) -> Tensor:
        device = self.world.device
        positions = positions.to(device)
        if self.wrap_borders:
            out_of_bounds = torch.zeros(
                positions.shape[0], device=device, dtype=torch.bool
            )
        else:
            out_of_bounds = (
                (positions[:, X] < -self.xdim)
                | (positions[:, X] > self.xdim)
                | (positions[:, Y] < -self.ydim)
                | (positions[:, Y] > self.ydim)
            )

        adjusted = positions.clone()
        if self.wrap_borders:
            adjusted = self._wrap_position_tensor(adjusted, self.xdim, self.ydim)
        else:
            adjusted[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
            adjusted[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index]
        signs = self._gaussian_signs_tensor[agent_index]
        magnitudes = self._gaussian_magnitudes_tensor[agent_index]
        # Handle both static (shared) and dynamic (per-agent) precision/norm_consts
        if self.dynamic_preferences and hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 4:
            precision = self._gaussian_precisions[agent_index]  # (G, B, 2)
            norm_consts = self._gaussian_norm_consts[agent_index]  # (G, B)
        else:
            if hasattr(self, "_gaussian_precisions") and self._gaussian_precisions.dim() == 2:
                precision = self._gaussian_precisions.unsqueeze(1)  # (G, 1, 2)
                norm_consts = self._gaussian_norm_consts.unsqueeze(1)  # (G, 1)
            else:
                # Fallback: use default cov
                cov_tensor = torch.tensor(self.covs, device=self.world.device, dtype=torch.float32)
                precision = torch.stack((1.0 / cov_tensor, 1.0 / cov_tensor), dim=-1).unsqueeze(1)  # (G, 1, 2)
                norm_consts = (1.0 / (2 * math.pi * cov_tensor)).unsqueeze(1)  # (G, 1)

        diff = adjusted.unsqueeze(0) - means  # (G, B, 2)
        diff = self._wrap_difference_tensor(diff)
        quad = (diff * diff * precision).sum(dim=-1)
        pdf = torch.exp(-0.5 * quad) * norm_consts  # (G, B)
        weights = pdf * signs * magnitudes  # (G, B)
        gradient = -(weights.unsqueeze(-1) * precision * diff).sum(dim=0)  # (B, 2)

        if self.norm:
            pdf_range = torch.clamp(
                self.max_pdf[:, agent_index] - self.min_pdf[:, agent_index], min=EPS
            )
            gradient = gradient / pdf_range.unsqueeze(-1)

        return torch.where(
            out_of_bounds.unsqueeze(-1), torch.zeros_like(gradient), gradient
        )

    def _invoke_gradient(self, agent_index: int, positions: Tensor) -> Tensor:
        if getattr(self, "_compiled_gradient", None):
            return self._compiled_gradient(agent_index, positions)
        return self._analytic_preference_gradient(agent_index, positions)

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
        
        # Calculate positions for side plots via shared helper
        positions = self._side_plot_positions(side_plot_half_dim)
        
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

    def _side_plot_positions(self, side_plot_half_dim: float) -> List[Tuple[float, float]]:
        """
        Compute side plot positions around the main plot.
        Returns a list of (x, y) centers for each agent's side plot.
        """
        positions: List[Tuple[float, float]] = []
        if not self.show_side_plots:
            return positions

        if self.n_agents >= 1:
            positions.append((0, self.ydim + self.border_width + side_plot_half_dim))
        if self.n_agents >= 2:
            positions.append((self.xdim + self.border_width + side_plot_half_dim, 0))
        if self.n_agents >= 3:
            positions.append((0, -self.ydim - self.border_width - side_plot_half_dim))
        if self.n_agents >= 4:
            positions.append((-self.xdim - self.border_width - side_plot_half_dim, 0))
        if self.n_agents > 4:
            import math
            remaining = self.n_agents - 4
            cols = math.ceil(math.sqrt(remaining))
            rows = math.ceil(remaining / cols)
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
        return positions

    def _apply_mobility_model(self):
        """
        Apply the selected mobility model to all agents.

        When inertial mobility is disabled, actions directly select absolute
        positions (classical game theory). Otherwise, agents follow the
        inertial mini-rockets physics model.
        """
        if not self.inertial_mobility:
            max_x = self.xdim - self.agent_radius
            max_y = self.ydim - self.agent_radius
            for agent_idx, agent in enumerate(self._voting_agents):
                action_obj = getattr(agent, "action", None)
                target = getattr(action_obj, "u", None) if action_obj is not None else None
                if target is None:
                    self.prev_velocities[:, agent_idx, :] = agent.state.vel.clone()
                    continue

                target_pos = target.clone()
                target_pos[:, X] = torch.tanh(target_pos[:, X]) * max_x
                target_pos[:, Y] = torch.tanh(target_pos[:, Y]) * max_y

                if self.wrap_borders:
                    target_pos = self._wrap_position_tensor(target_pos, max_x, max_y)
                else:
                    target_pos[:, X].clamp_(-max_x, max_x)
                    target_pos[:, Y].clamp_(-max_y, max_y)

                agent.set_pos(target_pos)
                agent.state.vel[:] = 0.0
                self.prev_velocities[:, agent_idx, :] = 0.0
            return

        max_x = self.xdim - self.agent_radius
        max_y = self.ydim - self.agent_radius

        neighbor_centroid: Optional[Tensor]
        neighbor_centroid = None
        if (
            self.enable_social_conformity_force
            and self.social_conformity_strength > 0.0
            and self.social_conformity_neighbors > 0
            and self.n_agents > 1
        ):
            k = min(self.social_conformity_neighbors, self.n_agents - 1)
            if k > 0:
                all_pos = torch.stack(
                    [a.state.pos for a in self._voting_agents], dim=1
                )  # (batch_dim, n_agents, 2)
                diff = all_pos.unsqueeze(2) - all_pos.unsqueeze(1)
                diff = self._wrap_difference_tensor(diff, max_x=max_x, max_y=max_y)
                dist_sq = torch.sum(diff.pow(2), dim=-1)
                dist_sq.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
                _, nearest_indices = torch.topk(
                    dist_sq, k=k, dim=-1, largest=False
                )
                gather_source = all_pos.unsqueeze(1).expand(
                    -1, self.n_agents, -1, -1
                )
                idx_exp = nearest_indices.unsqueeze(-1).expand(
                    -1, -1, -1, all_pos.shape[-1]
                )
                neighbor_pos = torch.gather(gather_source, 2, idx_exp)
                neighbor_centroid = neighbor_pos.mean(dim=2)

        delegate_pos: Optional[Tensor]
        delegate_pos = None
        if (
            self.liquid_democracy_strength > 0.0
            and hasattr(self, "agent_ideal_points")
            and self.n_agents > 1
        ):
            all_pos = torch.stack(
                [a.state.pos for a in self._voting_agents], dim=1
            )  # (batch_dim, n_agents, 2)
            all_ideals = self.agent_ideal_points  # (batch_dim, n_agents, 2)
            diff_ideal_to_pos = all_pos.unsqueeze(1) - all_ideals.unsqueeze(2)
            diff_ideal_to_pos = self._wrap_difference_tensor(
                diff_ideal_to_pos,
                max_x=max_x,
                max_y=max_y,
            )
            dist_sq_ideal_to_pos = torch.sum(diff_ideal_to_pos.pow(2), dim=-1)
            dist_sq_ideal_to_pos.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
            delegate_indices = torch.argmin(dist_sq_ideal_to_pos, dim=-1)
            delegate_pos = torch.gather(
                all_pos,
                1,
                delegate_indices.unsqueeze(-1).expand(-1, -1, all_pos.shape[-1]),
            )
        
        # Only apply physics to the first n_agents (voting agents)
        # Additional agents (like viewport anchors) don't use physics
        for agent_idx, agent in enumerate(self._voting_agents):
            # Get current velocity (set by VMAS from actions)
            # This represents the action/impulse that was applied
            action_impulse = agent.state.vel.clone()  # Shape: (batch_dim, 2)
            if self.max_impulse_magnitude is not None:
                impulse_norm = torch.linalg.vector_norm(
                    action_impulse, dim=-1, keepdim=True
                )
                clipped_norm = torch.clamp(
                    impulse_norm,
                    max=self.max_impulse_magnitude,
                )
                impulse_norm = torch.clamp(impulse_norm, min=EPS)
                action_impulse = action_impulse * (clipped_norm / impulse_norm)
            
            # Get previous velocity (from last step, before ice physics was applied)
            prev_vel = self.prev_velocities[:, agent_idx, :]  # Shape: (batch_dim, 2)
            
            # Reconstruct pre-VMAS position estimate
            base_pos = agent.state.pos - action_impulse

            dt = self.physics_dt
            substeps = self.physics_substeps
            step_dt = dt / substeps

            new_vel = prev_vel
            adjusted_pos = base_pos.clone()

            for _ in range(substeps):
                if (
                    neighbor_centroid is not None
                    and self.enable_social_conformity_force
                    and self.social_conformity_strength > 0.0
                ):
                    pull_vector = neighbor_centroid[:, agent_idx, :] - adjusted_pos
                    pull_vector = self._wrap_difference_tensor(
                        pull_vector, max_x=max_x, max_y=max_y
                    )
                    accel_conformity = (
                        pull_vector * self.social_conformity_strength
                    )
                else:
                    accel_conformity = torch.zeros_like(new_vel)

                if delegate_pos is not None:
                    delegation_target = delegate_pos[:, agent_idx, :]
                    pull_vector_delegation = delegation_target - adjusted_pos
                    pull_vector_delegation = self._wrap_difference_tensor(
                        pull_vector_delegation,
                        max_x=max_x,
                        max_y=max_y,
                    )
                    accel_delegation = (
                        pull_vector_delegation * self.liquid_democracy_strength
                    )
                else:
                    accel_delegation = torch.zeros_like(new_vel)

                new_vel = self._apply_ice_physics_step(
                    new_vel,
                    action_impulse,
                    step_dt,
                    accel_conformity,
                    accel_delegation,
                )
                trial_pos = adjusted_pos + new_vel * step_dt

                if self.wrap_borders:
                    trial_pos = self._wrap_position_tensor(trial_pos, max_x, max_y)
                else:
                    would_hit_x_min = trial_pos[:, X] < -max_x
                    would_hit_x_max = trial_pos[:, X] > max_x
                    would_hit_y_min = trial_pos[:, Y] < -max_y
                    would_hit_y_max = trial_pos[:, Y] > max_y

                    if would_hit_x_min.any() or would_hit_x_max.any():
                        hit_x = would_hit_x_min | would_hit_x_max
                        new_vel = new_vel.clone()
                        new_vel[hit_x, X] *= -0.3
                    if would_hit_y_min.any() or would_hit_y_max.any():
                        hit_y = would_hit_y_min | would_hit_y_max
                        new_vel = new_vel.clone()
                        new_vel[hit_y, Y] *= -0.3

                    trial_pos[:, X].clamp_(-max_x, max_x)
                    trial_pos[:, Y].clamp_(-max_y, max_y)

                adjusted_pos = trial_pos
            
            # Directly modify position tensor (set_pos requires batch_index which we don't need here)
            agent.state.pos[:] = adjusted_pos
            
            # Update agent velocity (will be used in next step)
            agent.state.vel[:] = new_vel
            
            # Store current velocity as previous for next step
            self.prev_velocities[:, agent_idx, :] = new_vel.clone()

    def _apply_ice_physics_step(
        self,
        prev_vel: Tensor,
        action_impulse: Tensor,
        dt: float,
        accel_conformity: Optional[Tensor] = None,
        accel_delegation: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Stateless physics core computing new velocity given previous velocity and action impulse.
        """
        accel_action = action_impulse * self.impulse_strength
        total_accel = accel_action
        if accel_conformity is not None:
            total_accel = total_accel + accel_conformity
        if accel_delegation is not None:
            total_accel = total_accel + accel_delegation
        new_vel = prev_vel + total_accel * dt

        damping_factor = self.damping_coefficient ** dt
        new_vel = new_vel * damping_factor

        restoration_factor = max(0.0, 1.0 - self.restoration_strength * dt)
        new_vel = new_vel * restoration_factor

        blend = self.velocity_blend
        if blend < 1.0:
            new_vel = prev_vel + (new_vel - prev_vel) * blend

        if self.max_velocity is not None:
            vel_magnitude = torch.linalg.vector_norm(new_vel, dim=-1, keepdim=True)
            vel_magnitude_clamped = torch.clamp(vel_magnitude, max=self.max_velocity)
            vel_magnitude = torch.clamp(vel_magnitude, min=1e-8)
            new_vel = new_vel * (vel_magnitude_clamped / vel_magnitude)
        return new_vel

    def _wrap_position_tensor(self, positions: Tensor, max_x: float, max_y: float) -> Tensor:
        """
        Wrap positions around the arena bounds when wrap_borders is enabled.
        Operates in-place on the provided tensor and returns it for convenience.
        """
        if not self.wrap_borders:
            return positions

        if positions.shape[-1] != self.world.dim_p:
            raise ValueError(
                f"Expected last dimension of positions to match world dim {self.world.dim_p}, "
                f"got {positions.shape[-1]}"
            )

        max_x_val = max(max_x, 0.0)
        max_y_val = max(max_y, 0.0)

        self._wrap_component_(positions[..., X], max_x_val)
        self._wrap_component_(positions[..., Y], max_y_val)
        return positions

    def _wrap_difference_tensor(
        self,
        diff: Tensor,
        max_x: Optional[float] = None,
        max_y: Optional[float] = None,
    ) -> Tensor:
        """
        Return the minimal toroidal difference given a precomputed diff tensor.
        """
        if not self.wrap_borders:
            return diff

        max_x_val = self.xdim if max_x is None else max_x
        max_y_val = self.ydim if max_y is None else max_y

        max_x_val = max(max_x_val, 0.0)
        max_y_val = max(max_y_val, 0.0)

        toroidal = diff.clone()
        self._wrap_component_(toroidal[..., X], max_x_val)
        self._wrap_component_(toroidal[..., Y], max_y_val)
        return toroidal

    @staticmethod
    def _wrap_component_(component: Tensor, max_val: float) -> None:
        span = 2.0 * max_val
        if span <= 0.0:
            component.clamp_(-max_val, max_val)
            return

        span_tensor = component.new_tensor(span)
        offset_tensor = component.new_tensor(max_val)
        wrapped = torch.remainder(component + offset_tensor, span_tensor) - offset_tensor
        component.copy_(wrapped)

    def _compute_outcome_pos(self, agent_positions: Tensor) -> Tensor:
        """
        Compute aggregate outcome position using the specified aggregation method.
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            
        Returns:
            Outcome position tensor of shape (batch_dim, 2)
        """
        aggregation_fn = self._aggregation_dispatch.get(
            self.aggregation_method, self._outcome_mean
        )
        return aggregation_fn(agent_positions)

    def _outcome_mean(self, agent_positions: Tensor) -> Tensor:
        if not self.wrap_borders:
            return agent_positions.mean(dim=0)

        reference = agent_positions[0]
        deltas = agent_positions - reference.unsqueeze(0)
        deltas = self._wrap_difference_tensor(
            deltas,
            max_x=self.xdim - self.agent_radius,
            max_y=self.ydim - self.agent_radius,
        )
        aligned = reference.unsqueeze(0) + deltas
        mean_pos = aligned.mean(dim=0)
        mean_pos = self._wrap_position_tensor(
            mean_pos.clone(),
            self.xdim - self.agent_radius,
            self.ydim - self.agent_radius,
        )
        return mean_pos

    def _outcome_median(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.median(dim=0)[0]

    def _outcome_geometric_median(self, agent_positions: Tensor) -> Tensor:
        outcome_pos = agent_positions.mean(dim=0)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8
        for _ in range(max_iterations):
            diff = agent_positions - outcome_pos.unsqueeze(0)
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (agent_positions * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_outcome_pos = weighted_sum / weight_sum
            change_diff = self._wrap_difference_tensor(
                new_outcome_pos - outcome_pos,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            change = torch.linalg.vector_norm(change_diff, dim=-1)
            if (change < tolerance).all():
                break
            outcome_pos = new_outcome_pos
        return outcome_pos

    def _outcome_l_p(self, agent_positions: Tensor) -> Tensor:
        """
        Generalized L_p aggregation minimizing sum_i ||x - v_i||^p for p >= 1.
        Reduces to geometric median when p=1 and mean when p=2.
        """
        p = getattr(self.aggregation_config, "p_value", self.aggregation_p_value)

        if p == 2.0:
            return self._outcome_mean(agent_positions)

        outcome_pos = self._outcome_mean(agent_positions)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8

        for _ in range(max_iterations):
            diff = agent_positions - outcome_pos.unsqueeze(0)
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)

            weights = distances ** (p - 2.0)
            weights = weights.unsqueeze(-1)

            weighted_sum = (agent_positions * weights).sum(dim=0)
            weight_sum = weights.sum(dim=0)
            new_outcome_pos = weighted_sum / weight_sum

            change_diff = self._wrap_difference_tensor(
                new_outcome_pos - outcome_pos,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            change = torch.linalg.vector_norm(change_diff, dim=-1)

            if (change < tolerance).all():
                break
            outcome_pos = new_outcome_pos

        return outcome_pos

    def _outcome_l_infinity(self, agent_positions: Tensor) -> Tensor:
        """
        L_infinity aggregation minimizing the maximum distance to agent positions.
        Approximates the center of the smallest enclosing circle.
        """
        batch_dim = agent_positions.shape[1]
        device = agent_positions.device
        center = self._outcome_mean(agent_positions)
        max_iterations = 100
        learning_rate = 0.1
        tolerance = 1e-6

        for i in range(max_iterations):
            diff = agent_positions - center.unsqueeze(0)
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            distances_sq = (diff * diff).sum(dim=-1)
            farthest_agent_idx = torch.argmax(distances_sq, dim=0)
            batch_indices = torch.arange(batch_dim, device=device)
            farthest_agents_pos = agent_positions[farthest_agent_idx, batch_indices, :]

            direction = farthest_agents_pos - center
            direction = self._wrap_difference_tensor(
                direction,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )

            step_size = learning_rate / (i + 1.0)
            new_center = center + direction * step_size

            change = self._wrap_difference_tensor(
                new_center - center,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            if (change.norm(dim=-1) < tolerance).all():
                break

            center = self._wrap_position_tensor(
                new_center.clone(),
                self.xdim - self.agent_radius,
                self.ydim - self.agent_radius,
            )

        return center

    def _outcome_weighted_mean(self, agent_positions: Tensor) -> Tensor:
        if self.aggregation_weights is None:
            weights = torch.full(
                (agent_positions.shape[1], self.n_agents),
                1.0 / self.n_agents,
                device=agent_positions.device,
                dtype=agent_positions.dtype,
            )
        elif self.aggregation_weights.dim() == 1:
            weights = self.aggregation_weights.unsqueeze(0).expand(agent_positions.shape[1], -1)
        else:
            weights = self.aggregation_weights  # (batch_dim, n_agents)
        weights = weights.unsqueeze(-1)  # (batch_dim, n_agents, 1)
        agent_positions_t = agent_positions.transpose(0, 1)
        if self.wrap_borders:
            reference = agent_positions[0]
            deltas = agent_positions - reference.unsqueeze(0)
            deltas = self._wrap_difference_tensor(
                deltas,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            aligned = reference.unsqueeze(0) + deltas
            agent_positions_t = aligned.transpose(0, 1)

        weighted_sum = (agent_positions_t * weights).sum(dim=1)
        if self.wrap_borders:
            weighted_sum = self._wrap_position_tensor(
                weighted_sum.clone(),
                self.xdim - self.agent_radius,
                self.ydim - self.agent_radius,
            )
        return weighted_sum

    def _outcome_min(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.min(dim=0)[0]

    def _outcome_max(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.max(dim=0)[0]

    def _compute_outcome_gradient(self, outcome_pos: Tensor, agent_index: int) -> Tensor:
        """Analytic gradient of agent preference field at the outcome position."""
        return self._invoke_gradient(agent_index, outcome_pos)

    def _compute_position_sensitivity(
        self, agent_positions: Tensor, agent_index: int
    ) -> Tensor:
        method = self.aggregation_method
        if method in self._sensitivity_dispatch:
            return self._sensitivity_dispatch[method](agent_positions, agent_index)
        return self._finite_difference_sensitivity(agent_positions, agent_index)

    def _sensitivity_mean(
        self, agent_positions: Tensor, agent_index: int
    ) -> Tensor:
        batch_dim = agent_positions.shape[1]
        device = agent_positions.device
        eye = torch.eye(self.world.dim_p, device=device, dtype=torch.float32)
        return eye.unsqueeze(0).expand(batch_dim, -1, -1) / self.n_agents

    def _sensitivity_weighted_mean(
        self, agent_positions: Tensor, agent_index: int
    ) -> Tensor:
        batch_dim = agent_positions.shape[1]
        device = agent_positions.device
        weights = self.aggregation_weights[:, agent_index]
        eye = torch.eye(self.world.dim_p, device=device, dtype=torch.float32)
        return eye.unsqueeze(0).expand(batch_dim, -1, -1) * weights.view(-1, 1, 1)

    def _finite_difference_sensitivity(
        self, agent_positions: Tensor, agent_index: int
    ) -> Tensor:
        epsilon = 1e-4
        device = agent_positions.device
        current_outcome = self._compute_outcome_pos(agent_positions)
        batch_dim = agent_positions.shape[1]
        sensitivity = torch.zeros(
            (batch_dim, self.world.dim_p, self.world.dim_p),
            device=device,
            dtype=torch.float32,
        )

        for dim in range(self.world.dim_p):
            perturbed_positions = agent_positions.clone()
            perturbed_positions[agent_index, :, dim] += epsilon
            if self.wrap_borders:
                self._wrap_position_tensor(
                    perturbed_positions[agent_index],
                    self.xdim - self.agent_radius,
                    self.ydim - self.agent_radius,
                )
            perturbed_outcome = self._compute_outcome_pos(perturbed_positions)
            delta = perturbed_outcome - current_outcome
            delta = self._wrap_difference_tensor(
                delta,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            sensitivity[:, :, dim] = delta / epsilon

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
            self._update_position_history(env_idx, current_positions)
            # Check if we have enough history
            if len(self.position_history[env_idx]) < self.convergence_window:
                position_stable[env_idx] = False
                continue
            position_stable[env_idx] = self._positions_stable(env_idx)
        
        # If positions are stable, check if agents are at best-response positions
        # (i.e., no agent can improve by moving)
        best_response_stable = torch.ones(batch_dim, device=device, dtype=torch.bool)
        
        for agent_idx in range(self.n_agents):
            # Compute gradient of agent's preference at outcome position
            preference_gradient = self._compute_outcome_gradient(outcome_pos, agent_idx)  # Shape: (batch_dim, 2)
            
            # Compute how outcome changes when this agent moves
            sensitivity = self._compute_position_sensitivity(agent_positions, agent_idx)  # Shape: (batch_dim, 2, 2)
            
            # The effective gradient for the agent is: sensitivity^T @ preference_gradient
            effective_gradient = self._effective_gradient(sensitivity, preference_gradient)
            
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

    def _effective_gradient(self, sensitivity: Tensor, preference_gradient: Tensor) -> Tensor:
        """
        Helper to compute effective gradient given sensitivity and preference gradient.
        """
        return torch.bmm(sensitivity, preference_gradient.unsqueeze(-1)).squeeze(-1)

    def _update_position_history(self, env_idx: int, current_positions: Tensor) -> None:
        """
        Maintain bounded history of positions for stability checks.
        """
        self.position_history[env_idx].append(current_positions.detach().cpu())

    def _positions_stable(self, env_idx: int) -> bool:
        """
        Determine if positions have stabilized within the convergence window.
        """
        if len(self.position_history[env_idx]) < self.convergence_window:
            return False
        oldest_positions = self.position_history[env_idx][0]
        newest_positions = self.position_history[env_idx][-1]
        diff = newest_positions - oldest_positions
        diff = self._wrap_difference_tensor(
            diff,
            max_x=self.xdim - self.agent_radius,
            max_y=self.ydim - self.agent_radius,
        )
        position_changes = torch.linalg.vector_norm(diff, dim=-1)
        max_position_change = position_changes.max().item()
        return max_position_change < self.convergence_threshold

    def _compute_ideal_outcome(self, agent_positions: Tensor, env_index: int = None) -> Tensor:
        """
        Compute ideal outcome position based on agent Gaussian distributions.
        
        Args:
            agent_positions: Stacked agent positions tensor of shape (n_agents, batch_dim, 2)
            env_index: Optional environment index for single environment computation
            
        Returns:
            Ideal outcome position tensor of shape (batch_dim, 2)
        """
        method_enum = self.ideal_outcome_method
        
        # Check if method maps to a unified aggregation method
        if method_enum in self._ideal_outcome_dispatch:
            return self._ideal_outcome_dispatch[method_enum](agent_positions)
        
        # Handle specialized ideal outcome methods
        if method_enum is IdealOutcomeMethod.MAXIMIN:
            return self._ideal_maximin(agent_positions)
        if method_enum is IdealOutcomeMethod.MINIMAX_DISTANCE:
            return self._ideal_minimax_distance(agent_positions, env_index=env_index)
        if method_enum is IdealOutcomeMethod.MINIMAX_REGRET:
            return self._ideal_minimax_regret(agent_positions)
        if method_enum is IdealOutcomeMethod.SOCIAL_WELFARE:
            return self._ideal_social_welfare(agent_positions)
        if method_enum is IdealOutcomeMethod.NASH:
            return self._ideal_nash(agent_positions)
        
        # Default fallback to mean/centroid
        return self._outcome_mean(agent_positions)


    def _grid_search(
        self,
        utility_func: Callable[[Tensor, int, int], Tensor],
        grid_resolution: int,
    ) -> Tensor:
        xpoints = torch.linspace(
            -self.xdim, self.xdim, grid_resolution, device=self.world.device
        )
        ypoints = torch.linspace(
            -self.ydim, self.ydim, grid_resolution, device=self.world.device
        )
        y_grid, x_grid = torch.meshgrid(ypoints, xpoints, indexing="ij")
        grid = torch.stack((x_grid, y_grid), dim=-1)
        test_positions = grid.reshape(-1, 2)
        grid_size = test_positions.shape[0]
        batch_dim = self.world.batch_dim
        expanded_pos = test_positions.unsqueeze(1).expand(grid_size, batch_dim, 2)
        reshaped_pos = expanded_pos.reshape(grid_size * batch_dim, 2)
        utilities = utility_func(reshaped_pos, grid_size, batch_dim)
        reshaped_utilities = utilities.reshape(grid_size, batch_dim)
        best_indices = torch.argmax(reshaped_utilities, dim=0)
        best_pos = test_positions[best_indices]
        return best_pos

    def _ideal_maximin(self, agent_positions: Tensor) -> Tensor:
        grid_resolution = 50

        def utility_func(reshaped_pos, grid_size, batch_dim):
            utilities = torch.stack(
                [
                    self.sample(reshaped_pos, agent_index=i, norm=self.norm)
                    for i in range(self.n_agents)
                ],
                dim=0,
            )
            min_utility, _ = utilities.min(dim=0)
            return min_utility

        return self._grid_search(utility_func, grid_resolution)

    def _ideal_minimax_distance(self, agent_positions: Tensor, env_index: Optional[int] = None) -> Tensor:
        all_centers = []
        for agent_idx in range(self.n_agents):
            for gaussian_idx in range(self.n_gaussians):
                if env_index is not None:
                    center = self.locs[agent_idx][gaussian_idx][env_index:env_index+1]
                else:
                    center = self.locs[agent_idx][gaussian_idx]
                all_centers.append(center)
        if not all_centers:
            return agent_positions.mean(dim=0)
        centers = torch.stack(all_centers, dim=0)
        ideal_pos = centers.mean(dim=0)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8
        for _ in range(max_iterations):
            diff = centers - ideal_pos.unsqueeze(0)
            diff = self._wrap_difference_tensor(diff)
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (centers * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_ideal_pos = weighted_sum / weight_sum
            change_diff = self._wrap_difference_tensor(new_ideal_pos - ideal_pos)
            change = torch.linalg.vector_norm(change_diff, dim=-1)
            if (change < tolerance).all():
                break
            ideal_pos = new_ideal_pos
        return ideal_pos

    def _ideal_minimax_regret(self, agent_positions: Tensor) -> Tensor:
        grid_resolution = 30
        agent_ideals = []
        for agent_idx in range(self.n_agents):

            def utility_func(reshaped_pos, grid_size, batch_dim):
                return self.sample(reshaped_pos, agent_index=agent_idx, norm=self.norm)

            best_pos = self._grid_search(utility_func, grid_resolution)
            agent_ideals.append(best_pos)
        agent_ideals = torch.stack(agent_ideals, dim=0)
        ideal_pos = agent_ideals.mean(dim=0)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8
        for _ in range(max_iterations):
            diff = agent_ideals - ideal_pos.unsqueeze(0)
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (agent_ideals * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_ideal_pos = weighted_sum / weight_sum
            change_diff = self._wrap_difference_tensor(
                new_ideal_pos - ideal_pos,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            change = torch.linalg.vector_norm(change_diff, dim=-1)
            if (change < tolerance).all():
                break
            ideal_pos = new_ideal_pos
        return ideal_pos

    def _ideal_social_welfare(self, agent_positions: Tensor) -> Tensor:
        grid_resolution = 50

        def utility_func(reshaped_pos, grid_size, batch_dim):
            utilities = torch.stack(
                [
                    self.sample(reshaped_pos, agent_index=i, norm=self.norm)
                    for i in range(self.n_agents)
                ],
                dim=0,
            )
            total_utility = utilities.sum(dim=0)
            return total_utility

        return self._grid_search(utility_func, grid_resolution)

    def _ideal_nash(self, agent_positions: Tensor) -> Tensor:
        ideal_pos = agent_positions.mean(dim=0)
        max_iterations = 20
        tolerance = 1e-4
        grid_resolution = 30
        for _ in range(max_iterations):
            best_responses = []
            for agent_idx in range(self.n_agents):

                def utility_func(reshaped_pos, grid_size, batch_dim):
                    return self.sample(
                        reshaped_pos, agent_index=agent_idx, norm=self.norm
                    )

                best_response = self._grid_search(utility_func, grid_resolution)
                best_responses.append(best_response)
            best_responses = torch.stack(best_responses, dim=0)
            new_ideal_pos = best_responses.mean(dim=0)
            change = torch.linalg.vector_norm(
                self._wrap_difference_tensor(
                    new_ideal_pos - ideal_pos,
                    max_x=self.xdim - self.agent_radius,
                    max_y=self.ydim - self.agent_radius,
                ),
                dim=-1,
            )
            if (change < tolerance).all():
                break
            ideal_pos = new_ideal_pos
        return ideal_pos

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
        distance_fn = self._distance_dispatch.get(
            self.distance_method, self._distance_euclidean
        )
        return distance_fn(pos1, pos2)

    def _distance_euclidean(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        diff = self._wrap_difference_tensor(diff)
        return torch.linalg.vector_norm(diff, dim=-1)

    def _distance_manhattan(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        diff = self._wrap_difference_tensor(diff)
        return torch.abs(diff).sum(dim=-1)

    def _distance_chebyshev(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        diff = self._wrap_difference_tensor(diff)
        return torch.abs(diff).max(dim=-1)[0]

    def _distance_minkowski(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        diff = self._wrap_difference_tensor(diff)
        p = self.minkowski_p
        return (torch.abs(diff) ** p).sum(dim=-1) ** (1.0 / p)

    def _distance_weighted_euclidean(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        diff = self._wrap_difference_tensor(diff)
        utility1 = torch.zeros((self.world.batch_dim,), device=self.world.device, dtype=torch.float32)
        utility2 = torch.zeros((self.world.batch_dim,), device=self.world.device, dtype=torch.float32)
        for agent_idx in range(self.n_agents):
            util1 = self.sample(pos1, agent_index=agent_idx, norm=self.norm)
            util2 = self.sample(pos2, agent_index=agent_idx, norm=self.norm)
            utility1 += util1
            utility2 += util2
        utility1 = utility1 / self.n_agents
        utility2 = utility2 / self.n_agents
        epsilon = 1e-8
        weight1 = 1.0 / (utility1 + epsilon)
        weight2 = 1.0 / (utility2 + epsilon)
        avg_weight = (weight1 + weight2) / 2.0
        weighted_diff = diff * avg_weight.unsqueeze(-1)
        return torch.linalg.vector_norm(weighted_diff, dim=-1)

    def reward(self, agent: Agent) -> Tensor:
        agent_index = getattr(agent, "scenario_index", None)
        if agent_index is None or agent_index >= self.n_agents:
            return torch.zeros(
                self.world.batch_dim,
                device=self.world.device,
                dtype=torch.float32,
            )

        if agent is self._first_voting_agent:
            self._apply_mobility_model()
            self._update_dynamic_preferences()

            # --- START: NEW CONVICTION VOTING BLOCK ---
            # [cite_start]Models market-based methods for attention scarcity [cite: 1079-1081]
            if (
                self.conviction_weighting
                and self.aggregation_method == AggregationMethod.WEIGHTED_MEAN
                and hasattr(self, "agent_ideal_points")
                and self.outcome_pos_cache is not None
            ):
                all_ideal_points = self.agent_ideal_points  # (batch_dim, n_agents, 2)
                outcome_pos_exp = self.outcome_pos_cache.unsqueeze(1)  # (batch_dim, 1, 2)
                diff = all_ideal_points - outcome_pos_exp
                diff = self._wrap_difference_tensor(
                    diff,
                    max_x=self.xdim,
                    max_y=self.ydim,
                )
                distances = torch.linalg.vector_norm(diff, dim=-1)  # (batch_dim, n_agents)
                conviction = 1.0 / (distances + EPS)
                conviction_sum = torch.sum(conviction, dim=-1, keepdim=True)
                conviction_sum = torch.clamp(conviction_sum, min=EPS)
                self.aggregation_weights = conviction / conviction_sum
                if hasattr(self, "aggregation_config"):
                    self.aggregation_config.weights = self.aggregation_weights
            # --- END: NEW CONVICTION VOTING BLOCK ---

            agent_positions = torch.stack(
                [a.state.pos for a in self._voting_agents], dim=0
            )
            outcome_pos = self._compute_outcome_pos(agent_positions)
            self.outcome_pos_cache = outcome_pos.detach()

            ideal_outcome_pos = self._compute_ideal_outcome(agent_positions)
            self.ideal_outcome_pos = ideal_outcome_pos
            self.price_of_anarchy = self._compute_distance(
                outcome_pos, ideal_outcome_pos
            )

            for env_idx in range(self.world.batch_dim):
                self.outcome_history[env_idx].append(
                    outcome_pos[env_idx].detach().cpu()
                )

            for idx, voting_agent in enumerate(self._voting_agents):
                utility = self.sample(
                    outcome_pos, agent_index=idx, norm=self.norm
                )

                if self.reward_scheme is RewardScheme.LINEAR:
                    voting_agent.sample = utility
                elif self.reward_scheme is RewardScheme.EXPONENTIAL:
                    voting_agent.sample = torch.exp(
                        self.reward_exp_k * (utility - 1.0)
                    )
                else:
                    raise ValueError(f"Unsupported reward scheme: {self.reward_scheme}")

                if (
                    self.enable_organizational_incentive
                    and self.incentive_strength > 0.0
                    and self.central_project_pos is not None
                ):
                    diff = voting_agent.state.pos - self.central_project_pos
                    diff = self._wrap_difference_tensor(
                        diff,
                        max_x=self.xdim - self.agent_radius,
                        max_y=self.ydim - self.agent_radius,
                    )
                    dist_sq = (diff * diff).sum(dim=-1)
                    max_dist_sq = max(self.xdim**2 + self.ydim**2, EPS)
                    project_reward = (
                        1.0 - (dist_sq / max_dist_sq)
                    ) * self.incentive_strength
                    voting_agent.sample = voting_agent.sample + project_reward

            utils = torch.stack(
                [agent.sample for agent in self._voting_agents], dim=-1
            )

            self.asi_score = utils.mean(dim=-1)
            tau = SOFTMIN_TAU
            self.sampling_rew = -torch.logsumexp(-utils / tau, dim=-1) * tau

            self.step_count += 1
            if (
                not self.fast_mode
                and self.step_count % self.equilibrium_check_interval == 0
            ):
                equilibrium_reached = self._check_equilibrium(
                    agent_positions, outcome_pos
                )
                newly_converged = equilibrium_reached & ~self.converged
                if newly_converged.any():
                    self.converged[newly_converged] = True
                    self.convergence_step[newly_converged] = self.step_count

        return self.sampling_rew if self.shared_rew else agent.sample

    def observation(self, agent: Agent) -> Tensor:
        agent_index = getattr(agent, "scenario_index", None)
        batch_dim = self.world.batch_dim
        device = self.world.device

        if self.stateless_learning:
            return torch.zeros((batch_dim, 1), device=device, dtype=torch.float32)

        if (
            agent_index is None
            or agent_index >= self.n_agents
            or not agent.sensors
            or len(agent.sensors) == 0
        ):
            obs_dim = 1 if self.stateless_learning else self._observation_dim
            return torch.zeros(
                (batch_dim, obs_dim), device=device, dtype=torch.float32
            )

        lidar_measurement = agent.sensors[0].measure()
        base = agent.state.pos
        velocity = agent.state.vel

        obs_components = [base, velocity, lidar_measurement]

        if self.leak_preferences:
            neighbor_positions = (
                base.unsqueeze(1) + self._neighbor_offsets_device.unsqueeze(0)
            ).reshape(-1, self.world.dim_p)
            neighbor_samples = self.sample(
                neighbor_positions, agent_index=agent_index, norm=self.norm
            ).view(batch_dim, -1)
            obs_components.append(neighbor_samples)

        if (
            self.communication_in_degree > 0
            and self.comm_dim > 0
            and self.n_agents > 1
        ):
            neighbor_comms_flat = torch.zeros(
                (batch_dim, self.communication_in_degree * self.comm_dim),
                device=device,
                dtype=torch.float32,
            )
            all_agent_pos = torch.stack(
                [a.state.pos for a in self._voting_agents], dim=1
            )
            my_pos = base.unsqueeze(1)
            diff = all_agent_pos - my_pos
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            dist_sq = torch.sum(diff.pow(2), dim=-1)
            dist_sq[:, agent_index] = float("inf")
            k = min(self.communication_in_degree, self.n_agents - 1)
            all_comms = getattr(agent.state, "c", None)
            if (
                k > 0
                and all_comms is not None
                and all_comms.numel() > 0
                and all_comms.dim() == 3
                and all_comms.shape[-1] == self.comm_dim
            ):
                _, nearest_indices = torch.topk(
                    dist_sq, k=k, dim=-1, largest=False
                )
                idx_exp = nearest_indices.unsqueeze(-1).expand(
                    -1, -1, self.comm_dim
                )
                neighbor_comms = torch.gather(all_comms, 1, idx_exp)
                neighbor_comms = neighbor_comms.reshape(batch_dim, -1)
                neighbor_comms_flat[:, : neighbor_comms.shape[-1]] = neighbor_comms
        else:
            neighbor_comms_flat = torch.zeros(
                (batch_dim, 0), device=device, dtype=torch.float32
            )

        if neighbor_comms_flat.shape[-1] > 0:
            obs_components.append(neighbor_comms_flat)

        return torch.cat(obs_components, dim=-1)

    def info(self, agent: Agent) -> Dict[str, Tensor]:
        agent_index = getattr(agent, "scenario_index", None)
        batch_dim = self.world.batch_dim
        device = self.world.device

        zero = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        if agent_index is None or agent_index >= self.n_agents:
            return {
                "agent_sample": zero,
                "converged": self.converged,
                "convergence_step": self.convergence_step,
                "position_change": zero,
                "gradient_magnitude": zero,
                "asi_score": self.asi_score,
                "compromise_cost": zero,
                "unfairness": zero,
            }

        if self.outcome_pos_cache is not None:
            all_ideal_points = self.agent_ideal_points
            outcome_pos_exp = self.outcome_pos_cache.unsqueeze(1)
            diff = all_ideal_points - outcome_pos_exp
            diff = self._wrap_difference_tensor(
                diff,
                max_x=self.xdim - self.agent_radius,
                max_y=self.ydim - self.agent_radius,
            )
            all_compromise_costs = torch.linalg.vector_norm(diff, dim=-1)
            my_compromise_cost = all_compromise_costs[:, agent_index]
            compromise_mean = all_compromise_costs.mean(dim=-1)
            compromise_std = all_compromise_costs.std(dim=-1)
            unfairness = compromise_std / (compromise_mean + EPS)
        else:
            my_compromise_cost = zero
            unfairness = zero

        info_dict = {
            "agent_sample": agent.sample,
            "converged": self.converged,
            "convergence_step": self.convergence_step,
            "asi_score": self.asi_score,
            "compromise_cost": my_compromise_cost,
            "unfairness": unfairness,
        }

        if self.fast_mode:
            info_dict["position_change"] = zero
            info_dict["gradient_magnitude"] = zero
            return info_dict

        position_change = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        for env_idx in range(batch_dim):
            history = self.position_history[env_idx]
            if len(history) >= 2:
                recent_positions = history[-1].to(device)
                prev_positions = history[-2].to(device)
                delta = recent_positions - prev_positions
                delta = self._wrap_difference_tensor(
                    delta,
                    max_x=self.xdim - self.agent_radius,
                    max_y=self.ydim - self.agent_radius,
                )
                change = torch.linalg.vector_norm(delta, dim=-1)
                if agent_index < change.shape[0]:
                    position_change[env_idx] = change[agent_index].to(device)

        if self.outcome_pos_cache is not None:
            gradients = self._invoke_gradient(agent_index, self.outcome_pos_cache)
            gradient_magnitude = torch.linalg.vector_norm(gradients, dim=-1)
        else:
            gradient_magnitude = torch.zeros(
                batch_dim, device=device, dtype=torch.float32
            )

        info_dict["position_change"] = position_change
        info_dict["gradient_magnitude"] = gradient_magnitude
        return info_dict

    def _aggregate_preference_values(self, preference_samples: Tensor, env_index: int = 0) -> Tensor:
        """
        Aggregate preference values using the configured aggregation_method.
        
        Args:
            preference_samples: Tensor of shape (n_agents, num_points) containing
                               preference values for each agent at given positions
            env_index: Environment index for accessing per-environment weights
                               
        Returns:
            Aggregated preference value tensor of shape (num_points,)
        """
        method = self.aggregation_method
        
        if method is AggregationMethod.MEAN or method is AggregationMethod.CENTROID:
            return preference_samples.mean(dim=0)
        elif method is AggregationMethod.MEDIAN:
            return preference_samples.median(dim=0)[0]
        elif method is AggregationMethod.MIN:
            return preference_samples.min(dim=0)[0]
        elif method is AggregationMethod.MAX:
            return preference_samples.max(dim=0)[0]
        elif method is AggregationMethod.WEIGHTED_MEAN:
            if self.aggregation_weights is None:
                # Fallback to uniform weights
                return preference_samples.mean(dim=0)
            # Use aggregation_weights: shape (batch_dim, n_agents) or (n_agents,)
            if self.aggregation_weights.dim() == 1:
                weights = self.aggregation_weights  # (n_agents,)
            else:
                weights = self.aggregation_weights[env_index]  # (n_agents,)
            # preference_samples: (n_agents, num_points)
            # weights: (n_agents,) -> expand to (n_agents, num_points)
            weights_expanded = weights.unsqueeze(1).expand(-1, preference_samples.shape[1])
            weighted_sum = (preference_samples * weights_expanded).sum(dim=0)
            return weighted_sum
        else:
            # For methods that don't map cleanly to preference aggregation
            # (GEOMETRIC_MEDIAN, L_P, L_INFINITY), fallback to mean
            return preference_samples.mean(dim=0)

    def density_for_plot(self, env_index):
        def f(x):
            if self.topology_view == TopologyView.SINGLE:
                # Return only the specified agent's topology
                return self.sample_single_env(
                    torch.tensor(x, dtype=torch.float32, device=self.world.device),
                    env_index=env_index,
                    agent_index=self.topology_agent_index,
                )
            else:
                # Aggregate all agents' topologies using the configured aggregation_method
                samples = []
                for agent_idx in range(self.n_agents):
                    sample = self.sample_single_env(
                        torch.tensor(x, dtype=torch.float32, device=self.world.device),
                        env_index=env_index,
                        agent_index=agent_idx,
                    )
                    samples.append(sample)
                # Stack samples: (n_agents, num_points) where num_points is the number of points
                samples_tensor = torch.stack(samples, dim=0)
                # Aggregate using the configured method
                aggregated = self._aggregate_preference_values(samples_tensor, env_index=env_index)
                return aggregated

        return f

    def _get_colormaps(self):
        """
        Get the list of colormaps for agent topology visualization.
        Returns both base matplotlib colormaps and custom colormaps.
        """
        from matplotlib.colors import LinearSegmentedColormap
        import matplotlib.pyplot as plt
        
        # Base color-based colormaps from matplotlib
        base_colormap_names = [
            'Reds', 'Greens', 'Blues', 'Purples', 'Oranges',
            'YlOrBr', 'pink', 'copper', 'bone', 'Greys'
        ]
        base_colormaps = [plt.get_cmap(name) for name in base_colormap_names]
        
        # Build custom sequential colormaps anchored around distinct base hues.
        # Each palette moves from a very light tint to a saturated dark tone for contrast.
        custom_palettes = [
            ['#f2f8ff', '#c6dcff', '#8db2ff', '#4a7dff', '#1a43a5'],  # blue
            ['#fff6f0', '#ffc8b5', '#ff9b82', '#ff6c52', '#d9351f'],  # orange-red
            ['#f5fff3', '#d1f8c6', '#9de696', '#62c46a', '#2d8139'],  # green
            ['#fdf0ff', '#ebc0ff', '#cf8cff', '#ac54ff', '#7122b9'],  # purple
            ['#f0fff8', '#bff2dd', '#8ad7c0', '#4ea693', '#1c6b5c'],  # teal
            ['#fffde8', '#ffec8f', '#ffd247', '#f7b500', '#b87300'],  # golden yellow
            ['#fff0f7', '#f5b3d1', '#e178af', '#c43f8c', '#7f1b58'],  # magenta
            ['#f2f5ff', '#c6cff9', '#8ea3e3', '#566dd0', '#23359c'],  # indigo
            ['#f4f7f9', '#cbd6de', '#9aaebb', '#687d92', '#3a4a5f'],  # slate
            ['#fef4f0', '#f2d0c0', '#e0a58b', '#c3715c', '#883d30'],  # copper
        ]
        custom_colormaps = [
            LinearSegmentedColormap.from_list(f"custom_distinct_{i}", colors)
            for i, colors in enumerate(custom_palettes)
        ]
        
        return base_colormaps + custom_colormaps
    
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
        all_colormaps = self._get_colormaps()
        
        for agent_idx, agent in enumerate(world.agents):
            if getattr(agent, "is_adversarial", False):
                continue
            if self.topology_view == TopologyView.SINGLE and agent_idx != self.topology_agent_index:
                continue
            
            cmap_index = (
                self.topology_agent_index if self.topology_view == TopologyView.SINGLE else agent_idx
            )
            cmap = all_colormaps[cmap_index % len(all_colormaps)]
            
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
            
            if hasattr(agent, "sensors") and agent.sensors:
                for sensor in agent.sensors:
                    if hasattr(sensor, "_render_color"):
                        sensor._render_color = color_tuple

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

    def _get_side_plot_geoms(
        self,
        rendering_module,
        render_function_util,
        env_index: int,
    ):
        if not self.show_side_plots:
            return ()

        # For static preferences, cache permanently (don't regenerate)
        # For dynamic preferences, cache is invalidated in _update_dynamic_preferences
        cached = self._side_plot_geoms_cache[env_index]
        if cached is not None and not self.dynamic_preferences:
            return cached

        import numpy as np

        geoms = []
        all_colormaps = self._get_colormaps()
        side_plot_dim = self.side_plot_size * max(self.xdim, self.ydim)
        side_plot_range = (side_plot_dim, side_plot_dim)
        side_plot_half_dim = side_plot_dim / 2
        positions = self._side_plot_positions(side_plot_half_dim)
        grid_resolution = 25

        for agent_idx in range(self.n_agents):
            if agent_idx >= len(positions):
                break

            cmap = all_colormaps[agent_idx % len(all_colormaps)]

            def make_agent_density_func(agent_idx: int):
                def f(x, idx=agent_idx):
                    x_tensor = torch.tensor(
                        x, dtype=torch.float32, device=self.world.device
                    )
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

            density_func = make_agent_density_func(agent_idx)
            x_coords = np.linspace(-side_plot_range[0], side_plot_range[0], grid_resolution + 1)
            y_coords = np.linspace(-side_plot_range[1], side_plot_range[1], grid_resolution + 1)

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
                density_range = 1.0

            value_index = 0
            fallback_used = False

            for i in range(grid_resolution):
                for j in range(grid_resolution):
                    x_min = x_coords[i]
                    x_max = x_coords[i + 1]
                    y_min = y_coords[j]
                    y_max = y_coords[j + 1]

                    x_center = (x_min + x_max) / 2
                    y_center = (y_min + y_max) / 2
                    density_value = density_values[value_index]
                    value_index += 1

                    density_normalized = (density_value - min_density) / density_range
                    density_normalized = max(0.0, min(1.0, density_normalized))
                    inverted_value = 1.0 - density_normalized
                    rgba = cmap(inverted_value)
                    color = (rgba[0], rgba[1], rgba[2])
                    alpha = self.alpha_plot * (rgba[3] if len(rgba) > 3 else 1.0)

                    rect_vertices = [
                        (x_min, y_min),
                        (x_max, y_min),
                        (x_max, y_max),
                        (x_min, y_max),
                    ]

                    try:
                        from vmas.simulator.rendering import FilledPolygon

                        poly_geom = FilledPolygon(rect_vertices)
                    except (ImportError, AttributeError):
                        try:
                            from vmas.simulator.rendering import make_polygon

                            poly_geom = make_polygon(rect_vertices)
                        except (ImportError, AttributeError):
                            agent_geom = render_function_util(
                                f=make_agent_density_func(agent_idx),
                                plot_range=side_plot_range,
                                cmap_alpha=self.alpha_plot,
                            )
                            xform = rendering_module.Transform()
                            agent_geom.add_attr(xform)
                            xform.set_translation(*positions[agent_idx])
                            geoms.append(agent_geom)
                            fallback_used = True
                            break

                    if fallback_used:
                        break

                    poly_geom.set_color(*color)
                    if hasattr(poly_geom, "set_alpha"):
                        poly_geom.set_alpha(alpha)

                    poly_xform = rendering_module.Transform()
                    poly_geom.add_attr(poly_xform)
                    poly_xform.set_translation(*positions[agent_idx])
                    geoms.append(poly_geom)

                if fallback_used:
                    break

        self._side_plot_geoms_cache[env_index] = tuple(geoms)
        return self._side_plot_geoms_cache[env_index]

    def extra_render(self, env_index: int = 0):
        from vmas.simulator import rendering
        from vmas.simulator.rendering import render_function_util

        # Topology visualization based on topology_view mode
        # For static preferences, cache permanently; for dynamic, respect update interval
        if (
            self.fast_mode
            and self._cached_render_geoms is not None
            and (
                not self.dynamic_preferences  # Static: always use cache
                or (self.step_count - self._last_render_update_step) < self.render_update_interval  # Dynamic: respect interval
            )
        ):
            return self._cached_render_geoms

        geoms = []
        
        if self.topology_view == TopologyView.OVERLAY:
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
        elif self.topology_view == TopologyView.SINGLE:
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
                cmap_name="gist_earth",
            )
            geoms.append(geom)

        # Add individual agent topology plots around the main map
        geoms.extend(self._get_side_plot_geoms(rendering, render_function_util, env_index))

        # Communication lines
        for i, agent1 in enumerate(self.world.agents):
            for j, agent2 in enumerate(self.world.agents):
                if j <= i:
                    continue
                diff = agent1.state.pos - agent2.state.pos
                diff = self._wrap_difference_tensor(
                    diff,
                    max_x=self.xdim - self.agent_radius,
                    max_y=self.ydim - self.agent_radius,
                )
                agent_dist = torch.linalg.vector_norm(diff, dim=-1)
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
            agent_positions = torch.stack(
                [agent.state.pos for agent in self._voting_agents], dim=0
            )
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

        self._cached_render_geoms = geoms
        self._last_render_update_step = self.step_count
        return geoms


if __name__ == "__main__":
    env = vmas.make_env(
        scenario=Scenario(),
        num_envs=1,
        device="cpu",
        continuous_actions=True,
        max_steps=500,
        # Scenario specific arguments
        n_agents=4,
        shared_rew=False,
        topology_view="average",
        topology_agent_index=0,
        aggregation_method="mean",
        show_side_plots=True,
        side_plot_size=0.25,  # Reduced size to make more room
        side_plot_spacing=0.4,
        side_plot_padding=2.0,  # Increase if plots are still cropped (try 2.5 or 3.0)
        border_width=0.2,  # Spacing/gap between main plot and side plots (creates blank space)
        wrap_borders=False,
        # Dynamic preferences with Perlin noise
        dynamic_preferences=True,
        perlin_noise_scale=0.15,  # Spatial frequency of noise changes
        perlin_noise_speed=0.1,  # Time evolution speed
        preference_drift_speed=0.01,  # Movement speed multiplier
        # Control rate of change for each Gaussian parameter (higher = faster changes)
        preference_evolution_rates={
            "center": 1.0,      # Centers evolve at base rate
            "covariance": 0.5,  # Covariance evolves slower (half speed)
            "sign": 0.01,       # Signs evolve very slowly (1% speed) - practically imperceptible
            "magnitude": 0.8,   # Magnitudes evolve slightly slower
        },
        # Convergence detection parameters
        convergence_threshold=0.01,
        convergence_window=10,
        equilibrium_check_interval=5,
        seed=1234,
        # aggregation_weights=None,
        # alpha_plot=0.5,
    )

    for i in range(500):
        # Generate reproducible actions from the scenario RNG: list of tensors, one per agent
        # Each tensor has shape (num_envs, action_dim) = (1, 2) for 2D velocity
        actions = [
            env.scenario._torch_randn((1, 2), device=env.device) * 0.1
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