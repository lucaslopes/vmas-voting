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


@dataclass
class PhysicsConfig:
    enabled: bool
    impulse_strength: float
    damping_coefficient: float
    restoration_strength: float
    max_velocity: Optional[float]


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
        self._create_viewport_anchors(world, batch_dim=batch_dim, device=device)

        self._init_gaussian_structures(world=world, batch_dim=batch_dim, device=device)
        self._init_gaussian_signs_and_magnitudes(batch_dim=batch_dim, device=device)
        self._refresh_preference_tensors()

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

        self.covs = (
            [self.cov] * self.n_gaussians if isinstance(self.cov, float) else self.cov
        )
        if len(self.covs) != self.n_gaussians:
            raise ValueError(
                f"Expected {self.n_gaussians} covariance values, got {len(self.covs)}"
            )
        cov_tensor = torch.tensor(self.covs, device=device, dtype=torch.float32)
        self._gaussian_precisions = torch.stack(
            (1.0 / cov_tensor, 1.0 / cov_tensor), dim=-1
        )  # shape: (n_gaussians, 2)
        self._gaussian_norm_consts = 1.0 / (2 * math.pi * cov_tensor)

        # Convert aggregation/distance configs to enums eagerly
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

    def _refresh_preference_tensors(self) -> None:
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

    def _configure_dispatch_tables(self) -> None:
        self._aggregation_dispatch: Dict[AggregationMethod, Callable[[Tensor], Tensor]] = {
            AggregationMethod.MEAN: self._outcome_mean,
            AggregationMethod.CENTROID: self._outcome_mean,
            AggregationMethod.MEDIAN: self._outcome_median,
            AggregationMethod.GEOMETRIC_MEDIAN: self._outcome_geometric_median,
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

        self._neighbor_offsets_device = NEIGHBOR_OFFSETS.to(device) * self.grid_spacing
        neighbor_count = self._neighbor_offsets_device.shape[0]
        lidar_dim = (
            self._voting_agents[0].sensors[0].measure().shape[1]
            if self._voting_agents and self._voting_agents[0].sensors
            else 0
        )
        self._observation_dim = 2 + 2 + lidar_dim + neighbor_count
        self._normalization_step = 0
        self._last_render_update_step = 0
        self._compiled = False
        self._cached_render_geoms = None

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
            self._voting_agents.append(agent)
        self._first_voting_agent = self._voting_agents[0] if self._voting_agents else None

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
        self.locs = [
            [
                torch.zeros((batch_dim, world.dim_p), device=device, dtype=torch.float32)
                for _ in range(self.n_gaussians)
            ]
            for _ in range(self.n_agents)
        ]

    def _init_gaussian_signs_and_magnitudes(self, batch_dim: int, device: torch.device) -> None:
        self.gaussian_signs = []
        self.gaussian_magnitudes = []
        for agent_idx in range(self.n_agents):
            ratio = self.negative_gaussian_ratio if isinstance(self.negative_gaussian_ratio, (int, float)) else self.negative_gaussian_ratio[agent_idx]
            n_negative = int(round(ratio * self.n_gaussians))
            n_positive = self.n_gaussians - n_negative
            signs_list = [-1] * n_negative + [1] * n_positive
            random.shuffle(signs_list)
            agent_signs = []
            agent_magnitudes = []
            for gaussian_idx in range(self.n_gaussians):
                sign = signs_list[gaussian_idx]
                sign_tensor = torch.full((batch_dim,), sign, device=device, dtype=torch.float32)
                agent_signs.append(sign_tensor)
                if self.gaussian_magnitudes_provided is not None:
                    magnitude = self.gaussian_magnitudes_provided[agent_idx, gaussian_idx, :]
                else:
                    magnitude = torch.zeros((batch_dim,), device=device, dtype=torch.float32).uniform_(0.5, 1.5)
                agent_magnitudes.append(magnitude)
            self.gaussian_signs.append(agent_signs)
            self.gaussian_magnitudes.append(agent_magnitudes)

    def _parse_kwargs_to_configs(self, batch_dim: int, device: torch.device, kwargs: Dict):
        # Core world parameters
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

        # Gaussian parameters
        self.n_gaussians = kwargs.pop("n_gaussians", 3)
        self.cov = kwargs.pop("cov", 0.05)
        self.negative_gaussian_ratio = kwargs.pop("negative_gaussian_ratio", 0.3)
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

        # Physics
        self.ice_physics_enabled = kwargs.pop("ice_physics_enabled", True)
        self.impulse_strength = kwargs.pop("impulse_strength", 0.4)
        self.damping_coefficient = kwargs.pop("damping_coefficient", 0.98)
        self.restoration_strength = kwargs.pop("restoration_strength", 0.01)
        self.max_velocity = kwargs.pop("max_velocity", None)

        # Ideal outcome and convergence
        ideal_method_str = kwargs.pop("ideal_outcome_method", "maximin")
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
        )
        self.physics_config = PhysicsConfig(
            enabled=self.ice_physics_enabled,
            impulse_strength=self.impulse_strength,
            damping_coefficient=self.damping_coefficient,
            restoration_strength=self.restoration_strength,
            max_velocity=self.max_velocity,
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

    def reset_world_at(self, env_index: int = None):
        device = self.world.device
        batch_dim = self.world.batch_dim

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

        # Randomize Gaussian centers
        target_batch = batch_dim if env_index is None else 1
        for agent_idx in range(self.n_agents):
            for gaussian_idx in range(self.n_gaussians):
                x_samples = torch.zeros(
                    (target_batch, 1), device=device, dtype=torch.float32
                ).uniform_(-self.xdim, self.xdim)
                y_samples = torch.zeros(
                    (target_batch, 1), device=device, dtype=torch.float32
                ).uniform_(-self.ydim, self.ydim)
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
            random.shuffle(signs_list)

            for gaussian_idx, sign in enumerate(signs_list):
                if env_index is None:
                    self.gaussian_signs[agent_idx][gaussian_idx][:] = sign
                    if self.gaussian_magnitudes_provided is None:
                        new_magnitude = torch.zeros(
                            (batch_dim,), device=device, dtype=torch.float32
                        ).uniform_(0.5, 1.5)
                        self.gaussian_magnitudes[agent_idx][gaussian_idx][:] = new_magnitude
                else:
                    self.gaussian_signs[agent_idx][gaussian_idx][env_index] = sign
                    if self.gaussian_magnitudes_provided is None:
                        new_magnitude = torch.zeros(
                            (1,), device=device, dtype=torch.float32
                        ).uniform_(0.5, 1.5)
                        self.gaussian_magnitudes[agent_idx][gaussian_idx][env_index] = new_magnitude[0]

        self._refresh_preference_tensors()

        if env_index is None:
            self.max_pdf[:] = 0
            self.min_pdf[:] = float("inf")
        else:
            self.max_pdf[env_index] = 0
            self.min_pdf[env_index] = float("inf")
        self.normalize_pdfs(env_index=env_index, force=True)

        # Reset voting agent positions and velocities
        for agent in self._voting_agents:
            idx = agent.scenario_index
            pos_samples = torch.cat(
                [
                    torch.zeros(
                        (batch_dim if env_index is None else 1, 1),
                        device=device,
                        dtype=torch.float32,
                    ).uniform_(-self.agent_xspawn_range, self.agent_xspawn_range),
                    torch.zeros(
                        (batch_dim if env_index is None else 1, 1),
                        device=device,
                        dtype=torch.float32,
                    ).uniform_(-self.agent_yspawn_range, self.agent_yspawn_range),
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
        out_of_bounds = (
            (positions[:, X] < -self.xdim)
            | (positions[:, X] > self.xdim)
            | (positions[:, Y] < -self.ydim)
            | (positions[:, Y] > self.ydim)
        )
        clamped = positions.clone()
        clamped[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
        clamped[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index]  # (G, B, 2)
        signs = self._gaussian_signs_tensor[agent_index]
        magnitudes = self._gaussian_magnitudes_tensor[agent_index]
        precision = self._gaussian_precisions.unsqueeze(1)  # (G, 1, 2)
        norm_consts = self._gaussian_norm_consts.unsqueeze(1)  # (G, 1)

        diff = clamped.unsqueeze(0) - means
        quad = (diff * diff * precision).sum(dim=-1)
        pdf = torch.exp(-0.5 * quad) * norm_consts
        values = (pdf * signs * magnitudes).sum(dim=0)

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

        out_of_bounds = (
            (pos[:, X] < -self.xdim)
            | (pos[:, X] > self.xdim)
            | (pos[:, Y] < -self.ydim)
            | (pos[:, Y] > self.ydim)
        )
        clamped = pos.clone()
        clamped[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
        clamped[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index, :, env_index, :]  # (G, 2)
        signs = self._gaussian_signs_tensor[agent_index, :, env_index]
        magnitudes = self._gaussian_magnitudes_tensor[agent_index, :, env_index]
        precision = self._gaussian_precisions  # (G, 2)

        diff = clamped.unsqueeze(1) - means.unsqueeze(0)
        quad = (diff * diff * precision.unsqueeze(0)).sum(dim=-1)
        pdf = torch.exp(-0.5 * quad) * self._gaussian_norm_consts.unsqueeze(0)
        values = (pdf * signs.unsqueeze(0) * magnitudes.unsqueeze(0)).sum(dim=-1)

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
        out_of_bounds = (
            (positions[:, X] < -self.xdim)
            | (positions[:, X] > self.xdim)
            | (positions[:, Y] < -self.ydim)
            | (positions[:, Y] > self.ydim)
        )

        clamped = positions.clone()
        clamped[:, X].clamp_(-self.world.x_semidim, self.world.x_semidim)
        clamped[:, Y].clamp_(-self.world.y_semidim, self.world.y_semidim)

        means = self._gaussian_means[agent_index]
        signs = self._gaussian_signs_tensor[agent_index]
        magnitudes = self._gaussian_magnitudes_tensor[agent_index]
        precision = self._gaussian_precisions.unsqueeze(1)
        norm_consts = self._gaussian_norm_consts.unsqueeze(1)

        diff = clamped.unsqueeze(0) - means  # (G, B, 2)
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
            for agent_idx, agent in enumerate(self._voting_agents):
                self.prev_velocities[:, agent_idx, :] = agent.state.vel.clone()
            return
        
        # Only apply physics to the first n_agents (voting agents)
        # Additional agents (like viewport anchors) don't use physics
        for agent_idx, agent in enumerate(self._voting_agents):
            # Get current velocity (set by VMAS from actions)
            # This represents the action/impulse that was applied
            action_impulse = agent.state.vel.clone()  # Shape: (batch_dim, 2)
            
            # Get previous velocity (from last step, before ice physics was applied)
            prev_vel = self.prev_velocities[:, agent_idx, :]  # Shape: (batch_dim, 2)
            
            # Apply ice physics to compute new velocity using core step
            new_vel = self._apply_ice_physics_step(prev_vel, action_impulse)
            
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

    def _apply_ice_physics_step(self, prev_vel: Tensor, action_impulse: Tensor) -> Tensor:
        """
        Stateless physics core computing new velocity given previous velocity and action impulse.
        """
        new_vel = prev_vel + action_impulse * self.impulse_strength
        new_vel = new_vel * self.damping_coefficient
        restoration_force = -new_vel * self.restoration_strength
        new_vel = new_vel + restoration_force
        if self.max_velocity is not None:
            vel_magnitude = torch.linalg.vector_norm(new_vel, dim=-1, keepdim=True)
            vel_magnitude_clamped = torch.clamp(vel_magnitude, max=self.max_velocity)
            vel_magnitude = torch.clamp(vel_magnitude, min=1e-8)
            new_vel = new_vel * (vel_magnitude_clamped / vel_magnitude)
        return new_vel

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
        return agent_positions.mean(dim=0)

    def _outcome_median(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.median(dim=0)[0]

    def _outcome_geometric_median(self, agent_positions: Tensor) -> Tensor:
        outcome_pos = agent_positions.mean(dim=0)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8
        for _ in range(max_iterations):
            diff = agent_positions - outcome_pos.unsqueeze(0)
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (agent_positions * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_outcome_pos = weighted_sum / weight_sum
            change = torch.linalg.vector_norm(new_outcome_pos - outcome_pos, dim=-1)
            if (change < tolerance).all():
                break
            outcome_pos = new_outcome_pos
        return outcome_pos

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
        weighted_sum = (agent_positions_t * weights).sum(dim=1)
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
            perturbed_outcome = self._compute_outcome_pos(perturbed_positions)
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
        position_changes = torch.linalg.vector_norm(newest_positions - oldest_positions, dim=-1)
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
        if method_enum is IdealOutcomeMethod.CENTROID:
            return self._ideal_centroid(agent_positions)
        if method_enum is IdealOutcomeMethod.MEDIAN:
            return self._ideal_median(agent_positions)
        if method_enum is IdealOutcomeMethod.GEOMETRIC_MEDIAN:
            return self._ideal_geometric_median(agent_positions)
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
        return self._ideal_centroid(agent_positions)

    def _ideal_centroid(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.mean(dim=0)

    def _ideal_median(self, agent_positions: Tensor) -> Tensor:
        return agent_positions.median(dim=0)[0]

    def _ideal_geometric_median(self, agent_positions: Tensor) -> Tensor:
        outcome_pos = agent_positions.mean(dim=0)
        max_iterations = 50
        tolerance = 1e-6
        epsilon = 1e-8
        for _ in range(max_iterations):
            diff = agent_positions - outcome_pos.unsqueeze(0)
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (agent_positions * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_outcome_pos = weighted_sum / weight_sum
            change = torch.linalg.vector_norm(new_outcome_pos - outcome_pos, dim=-1)
            if (change < tolerance).all():
                break
            outcome_pos = new_outcome_pos
        return outcome_pos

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
            distances = torch.linalg.vector_norm(diff, dim=-1)
            distances = torch.clamp(distances, min=epsilon)
            weights = 1.0 / distances
            weighted_sum = (centers * weights.unsqueeze(-1)).sum(dim=0)
            weight_sum = weights.sum(dim=0, keepdim=True)
            new_ideal_pos = weighted_sum / weight_sum
            change = torch.linalg.vector_norm(new_ideal_pos - ideal_pos, dim=-1)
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
            distances = torch.linalg.vector_norm(diff, dim=-1)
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
            change = torch.linalg.vector_norm(new_ideal_pos - ideal_pos, dim=-1)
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
        return torch.linalg.vector_norm(diff, dim=-1)

    def _distance_manhattan(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        return torch.abs(diff).sum(dim=-1)

    def _distance_chebyshev(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        return torch.abs(diff).max(dim=-1)[0]

    def _distance_minkowski(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
        p = self.minkowski_p
        return (torch.abs(diff) ** p).sum(dim=-1) ** (1.0 / p)

    def _distance_weighted_euclidean(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        diff = pos1 - pos2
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
            self._apply_ice_physics()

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
                voting_agent.sample = self.sample(
                    outcome_pos, agent_index=idx, norm=self.norm
                )

            utils = torch.stack(
                [agent.sample for agent in self._voting_agents], dim=-1
            )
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

        if (
            agent_index is None
            or agent_index >= self.n_agents
            or not agent.sensors
            or len(agent.sensors) == 0
        ):
            return torch.zeros(
                (batch_dim, self._observation_dim), device=device, dtype=torch.float32
            )

        lidar_measurement = agent.sensors[0].measure()
        base = agent.state.pos
        velocity = agent.state.vel

        neighbor_positions = (
            base.unsqueeze(1) + self._neighbor_offsets_device.unsqueeze(0)
        ).reshape(-1, self.world.dim_p)
        neighbor_samples = self.sample(
            neighbor_positions, agent_index=agent_index, norm=self.norm
        ).view(batch_dim, -1)

        return torch.cat(
            [base, velocity, lidar_measurement, neighbor_samples], dim=-1
        )

    def info(self, agent: Agent) -> Dict[str, Tensor]:
        agent_index = getattr(agent, "scenario_index", None)
        batch_dim = self.world.batch_dim
        device = self.world.device

        if agent_index is None or agent_index >= self.n_agents:
            zero = torch.zeros(batch_dim, device=device, dtype=torch.float32)
            return {
                "agent_sample": zero,
                "converged": self.converged,
                "convergence_step": self.convergence_step,
                "position_change": zero,
                "gradient_magnitude": zero,
            }

        info_dict = {
            "agent_sample": agent.sample,
            "converged": self.converged,
            "convergence_step": self.convergence_step,
        }

        if self.fast_mode:
            zero = torch.zeros(batch_dim, device=device, dtype=torch.float32)
            info_dict["position_change"] = zero
            info_dict["gradient_magnitude"] = zero
            return info_dict

        position_change = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        for env_idx in range(batch_dim):
            history = self.position_history[env_idx]
            if len(history) >= 2:
                recent_positions = history[-1]
                prev_positions = history[-2]
                change = torch.linalg.vector_norm(
                    recent_positions - prev_positions, dim=-1
                )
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
        if (
            self.fast_mode
            and self._cached_render_geoms is not None
            and (self.step_count - self._last_render_update_step)
            < self.render_update_interval
        ):
            return self._cached_render_geoms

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
            
            # Calculate positions for side plots using shared helper
            positions = self._side_plot_positions(side_plot_half_dim)
            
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