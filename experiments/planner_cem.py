# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""mpc_utils.cem re-implemented for one rank and one goal image, with an optional running cost (`run --running-cost`).

The stock single-goal objective scores the goal distance on the final rollout step only. With `running_cost` the
distance is scored after every rollout step and summed over the horizon, so the first (executed) action is judged
directly, as in MPPI-style running costs. Without it, `cem` reproduces mpc_utils.cem: same random draws in the same
order, same elite selection and mean/std update, same return values.
"""

import numpy as np
import torch


def sample_candidates(mean, std, rollout, samples, num_batches, translation_only, maxnorm, use_gripper, maxgripper):
    """All num_batches * samples candidates [n, rollout, 7], drawing random numbers in mpc_utils.cem's order."""
    batches = []
    for _ in range(num_batches):
        steps = []
        for h in range(rollout):
            r = np.random.uniform(size=samples)
            th1 = np.random.uniform(size=samples) * 2 * np.pi
            th2 = np.random.uniform(size=samples) * 2 * np.pi
            xyz = np.stack([r * np.cos(th1) * np.cos(th2), r * np.cos(th1) * np.sin(th2), r * np.sin(th1)], axis=1)
            rot = torch.from_numpy(np.random.normal(size=(samples, 3))).float()
            a = torch.cat([torch.from_numpy(xyz).float(), rot], dim=1) * std[h][:6] + mean[h][:6]
            if translation_only:
                a[:, 3:6] = 0.0
            norms = a[:, :3].norm(p=2, dim=1, keepdim=True)
            a[:, :3] = torch.where(norms < maxnorm, a[:, :3], a[:, :3] / norms * maxnorm)
            if use_gripper:
                g = torch.randn((samples, 1)) * std[h][6:] + mean[h][6:]
                g.clip_(min=-maxgripper, max=maxgripper)
            else:
                g = torch.zeros((samples, 1))
            steps.append(torch.cat([a, g], dim=1)[:, None])
        batches.append(torch.cat(steps, dim=1))
    return torch.cat(batches)


class Scorer:
    """Per-view rewards [n, rollout, V] of candidates under one model, in batches of `samples` (mpc_utils.cem's
    rollout). The objective is scored on the final step only (mpc_utils.cem), or on every step if `running`."""

    def __init__(self, model, state, goal_features, objective, samples, action_repeat, device, use_cache,
                 running=False):
        self.model, self.state, self.goal = model, state, goal_features
        self.objective, self.samples, self.ar = objective, samples, action_repeat
        self.device, self.use_cache, self.running = device, use_cache, running
        self._rep = {}

    def __call__(self, plans):
        out = []
        for i in range(0, len(plans), self.samples):
            p = plans[i:i + self.samples]
            b = len(p)
            if b not in self._rep:
                self._rep[b] = self.state.repeat(b)
            hist = self._rep[b].to(self.device)  # a fresh cache object per batch, as in mpc_utils.cem
            r = torch.zeros((b, p.shape[1], self.goal.shape[2]))
            for h in range(p.shape[1]):
                for _ in range(self.ar):
                    pred, hist = self.model.step(p[:, h:h + 1] / self.ar, hist, no_grad=True, device=self.device,
                                                 use_cache=self.use_cache, batch=100)
                if self.running or h == p.shape[1] - 1:
                    r[:, h:h + 1] = self.objective(self.goal.flatten(3, 5), pred.flatten(3, 5).to(self.device)).cpu()
            out.append(r)
            del hist
        return torch.cat(out)


def init_mean_std(rollout, action_dim, prev_actions, robot_init_std, gripper_init_std, translation_only):
    """mpc_utils.cem's warm-started mean and initial std [rollout, action_dim]."""
    mean = torch.zeros((rollout, action_dim)) if prev_actions is None else prev_actions
    if len(mean) < rollout:
        mean = torch.cat([mean, torch.zeros((rollout - len(mean), action_dim))])
    std = torch.cat([torch.ones((rollout, action_dim - 1)) * robot_init_std,
                     torch.ones((rollout, 1)) * gripper_init_std], dim=1)
    if translation_only:
        std[:, 3:6] = 0.0
    return mean, std


def select_and_update(plans, reward_batches, mean, std, cutoff_n, view_weights, momentum_mean, momentum_std,
                      momentum_mean_gripper, momentum_std_gripper):
    """mpc_utils.cem's elite selection and mean/std update. Returns (mean, std, elite mean returns [V])."""
    returns = reward_batches.sum(1)
    w = view_weights or [1.0 / returns.shape[1]] * returns.shape[1]
    top = (returns * torch.tensor(w)).sum(1).topk(min(cutoff_n, len(plans)))
    selected = plans[top.indices]
    new_mean, new_std = selected.mean(0), selected.std(0)
    reward_mask = (reward_batches.sum(2) != 0).any(0).flip(0).long().cumsum(0).flip(0).bool()
    mean_update = torch.cat([new_mean[:, :6] * (1 - momentum_mean) + mean[:, :6] * momentum_mean,
                             new_mean[:, 6:] * (1 - momentum_mean_gripper) + mean[:, 6:] * momentum_mean_gripper], 1)
    std_update = torch.cat([new_std[:, :6] * (1 - momentum_std) + std[:, :6] * momentum_std,
                            new_std[:, 6:] * (1 - momentum_std_gripper) + std[:, 6:] * momentum_std_gripper], 1)
    mean = torch.where(reward_mask.unsqueeze(1), mean_update, mean)
    std = torch.where(reward_mask.unsqueeze(1), std_update, std)
    return mean, std, returns[top.indices].mean(0)


def check_supported(world_size, goal_features):
    if world_size != 1:
        raise ValueError("planner_cem: only single-rank planning is supported")
    if isinstance(goal_features, dict):
        raise ValueError("planner_cem: intermediate goals are not supported")


def cem(world_model, wm_state, goal_features, *, running_cost=False,
        rollout=3, cem_steps=5, action_dim=7, action_repeat=1, momentum_mean=0.0, momentum_std=0.25,
        momentum_mean_gripper=0.0, momentum_std_gripper=0.25, samples=100, cutoff=0.95, use_gripper=False,
        maxnorm=0.05, view_weights=None, robot_init_std=0.05, gripper_init_std=0.10, maxgripper=0.10,
        objective=None, translation_only=True, num_batches=1, prev_actions=None, world_size=1,
        device="cuda", use_cache=True, global_step=0, total_steps=100, **_unused):
    """mpc_utils.cem (single rank, single goal image), optionally with a running cost. Returns (rewards, means, stds)."""
    check_supported(world_size, goal_features)
    rollout = min(rollout, total_steps - global_step)
    mean, std = init_mean_std(rollout, action_dim, prev_actions, robot_init_std, gripper_init_std, translation_only)
    n = num_batches * samples
    cutoff_n = int(cutoff) if cutoff > 1 else max(int(n * (1 - cutoff)), 3)
    scorer = Scorer(world_model, wm_state, goal_features, objective, samples, action_repeat, device, use_cache,
                    running_cost)
    mean_list, std_list, rewards = [], [], []
    for _ in range(cem_steps):
        plans = sample_candidates(mean, std, rollout, samples, num_batches, translation_only, maxnorm, use_gripper,
                                  maxgripper)
        mean, std, elite_returns = select_and_update(plans, scorer(plans), mean, std, cutoff_n, view_weights,
                                                     momentum_mean, momentum_std, momentum_mean_gripper,
                                                     momentum_std_gripper)
        mean_list.append(mean.clone())
        std_list.append(std.clone())
        rewards.append(elite_returns)
    return rewards, mean_list, std_list
