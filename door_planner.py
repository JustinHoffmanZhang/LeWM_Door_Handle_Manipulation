"""Planners for the single-door MPC loop using seven-dimensional pre-tanh controls."""
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_worldmodel.protocols import Actionable
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.solver.utils import prepare_init_action


class ActorPlanner:
    def __init__(self, cost, horizon):
        if not isinstance(cost, Actionable) or not getattr(cost, "v3", False):
            raise ValueError("The actor planner requires an Actionable v3 cost.")
        if horizon < 1:
            raise ValueError("Expected a positive horizon.")
        self.cost = cost
        self.horizon = horizon

    @torch.inference_mode()
    def solve(self, info, init_action=None):
        info_single = {key: value[:1] for key, value in info.items()}
        return {"actions": self.cost.get_action(info_single, horizon=self.horizon).cpu()}


class DoorICEM:
    def __init__(self, cost, horizon, samples, elites, iterations, device, seed):
        self.cost = cost
        self.horizon = horizon
        self.samples = samples
        self.elites = elites
        self.iterations = iterations
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.previous_elites = None

        # A 1/f² power spectrum. Cap the DC gain at the lowest nonzero
        # frequency and normalize the expected marginal variance to one.
        frequencies = torch.fft.fftfreq(horizon, device=device).abs()
        gain = frequencies.clamp_min(1 / horizon).reciprocal()
        self.noise_gain = (gain / gain.square().mean().sqrt())[:horizon // 2 + 1]

    def sample(self, count, mean, std):
        noise = torch.randn(count, 7, self.horizon, device=self.device, generator=self.generator)
        if self.horizon > 1:
            spectrum = torch.fft.rfft(noise)
            noise = torch.fft.irfft(spectrum * self.noise_gain, n=self.horizon)
        return mean + std * noise.transpose(1, 2)

    @torch.inference_mode()
    def solve(self, info, init_action=None):
        actionable = isinstance(self.cost, Actionable) and getattr(self.cost, "v3", True)
        prefix = init_action.shape[1] if init_action is not None else 0
        fresh = None
        prior_tanh = None
        if actionable:
            info_single = {key: value[:1] for key, value in info.items()}
            warm = prepare_init_action(self.cost, info_single,
                                       init_action.to(self.device) if init_action is not None else None,
                                       self.horizon, n_envs=1, action_dim=7).to(self.device)
            mean = warm[0]
            std = torch.full_like(mean, float(getattr(self.cost, "proposal_std", 0.30)))
            if init_action is not None:
                fresh = self.cost.get_action(info_single, horizon=self.horizon,
                                             prefix_actions=None)[0].to(self.device)
            actor = warm[0] if fresh is None else fresh
            if getattr(self.cost, "prior_weight", 0) > 0:
                # The prior starts at the current observation, even with a warm prefix.
                prior_tanh = actor.tanh()[None, None]
        else:
            mean = torch.zeros(self.horizon, 7, device=self.device)
            std = torch.ones_like(mean)
            if init_action is not None:
                mean[:prefix] = init_action[0].to(self.device)

        previous = None
        if prefix and self.previous_elites is not None:
            previous = self.previous_elites[:, -prefix:]

        count = self.samples
        for iteration in range(self.iterations):
            candidates = self.sample(count, mean, std)
            if previous is None or count > 2:
                candidates[0] = mean
            if previous is not None:
                # Keep room for a fresh sample. On the first iteration only
                # the unexecuted prefix is known; the tail is freshly sampled.
                keep = min(self.elites // 2, count - 1)
                start = 0 if count == 2 else 1
                candidates[start:start + keep, :previous.shape[1]] = previous[:keep]
            if iteration == 0 and fresh is not None and count >= 4:
                candidates[-1] = fresh
            expanded = {key: value[:, None].expand(-1, count, *value.shape[1:])
                        for key, value in info.items()}
            if prior_tanh is not None:
                expanded["prior_tanh"] = prior_tanh
            scores = self.cost.get_cost(expanded, candidates[None])[0]
            indices = scores.topk(self.elites, largest=False).indices
            previous = candidates[indices]
            mean = mean.lerp(previous.mean(dim=0), 0.9)
            std = std.lerp(previous.std(dim=0, unbiased=False), 0.9)
            count = min(self.samples, max(2 * self.elites, count // 2))

        self.previous_elites = previous
        best = previous[:1]
        if actionable:
            finalists = torch.stack((actor, mean, best[0]))[None]
            expanded = {key: value[:, None].expand(-1, 3, *value.shape[1:])
                        for key, value in info_single.items()}
            if prior_tanh is not None:
                expanded["prior_tanh"] = prior_tanh
            scores = self.cost.get_cost(expanded, finalists)[0]
            actor_score = scores[0]
            cand_idx = 1 if scores[1] <= scores[2] else 2
            if scores[cand_idx] < actor_score - 0.05 * actor_score.abs():
                best = finalists[:, cand_idx]
            else:
                best = finalists[:, 0]
        return {"actions": best.cpu()}


def make_door_planner(cost, horizon, seed, *, planner="icem", samples=32, elites=6,
                      iterations=3, device="cpu"):
    if planner == "actor":
        return ActorPlanner(cost, horizon)
    if horizon < 1 or iterations < 1 or not 2 <= elites <= samples:
        raise ValueError("Expected a positive horizon and iterations, and 2 <= elites <= samples.")
    if planner == "icem":
        return DoorICEM(cost, horizon, samples, elites, iterations, device, seed)
    if planner != "cem":
        raise ValueError(f"Unknown planner: {planner}")
    var_scale = (
        float(getattr(cost, "proposal_std", 1.0))
        if (isinstance(cost, Actionable) and getattr(cost, "v3", True))
        else 1.0
    )
    solver = CEMSolver(cost, num_samples=samples, topk=elites, n_steps=iterations,
                       var_scale=var_scale, device=device, seed=seed)
    solver.configure(action_space=Box(-1., 1., (1, 7), np.float32), n_envs=1,
                     config=SimpleNamespace(action_block=1, horizon=horizon))
    return solver
