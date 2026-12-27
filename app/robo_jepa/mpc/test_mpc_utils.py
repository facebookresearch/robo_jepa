# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from app.robo_jepa.mpc.mpc_utils import cem
from app.robo_jepa.world_model import WorldModelState


@pytest.mark.parametrize("views", [1, 2, 4])
def test_cem_subgoal_scores_stay_with_each_candidate(views):
    samples = 4
    goal = torch.zeros(1, 1, views, 1, 1, 1)
    context = WorldModelState.from_features(goal)

    def predict(action, history, **kwargs):
        candidates = torch.arange(1, samples + 1, dtype=torch.float32)[:, None]
        features = candidates + torch.arange(views)
        return features.reshape_as(history.features), history

    rewards, _, _ = cem(
        None, context, {1: goal}, rollout=1, cem_steps=1, samples=samples, cutoff=2, step_func=predict, device="cpu"
    )

    # L1 averages across the flattened views. Candidates 1 and 2 are closest to the zero subgoal.
    expected = -(1.5 + torch.arange(views, dtype=torch.float32).mean())
    torch.testing.assert_close(rewards[0], expected.expand(views))
