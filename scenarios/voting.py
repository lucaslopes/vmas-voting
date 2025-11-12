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
        self.shared_rew = kwargs.pop("shared_rew", True)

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

    def extra_render(self, env_index: int = 0):
        from vmas.simulator import rendering
        from vmas.simulator.rendering import render_function_util

        # Function
        geoms = [
            render_function_util(
                f=self.density_for_plot(env_index=env_index),
                plot_range=(self.xdim, self.ydim),
                cmap_alpha=self.alpha_plot,
            )
        ]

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
        shared_rew=True,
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