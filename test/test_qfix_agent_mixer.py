from itertools import product

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.algo.qfix import QPlusFixSumMixer, RecurrentQAgent


def test_recurrent_agent_builds_expected_inputs_and_sequence_shapes():
    agent = RecurrentQAgent(3, 2, 4, hidden_dim=8)
    assert isinstance(agent.input_layer, nn.Linear)
    assert isinstance(agent.activation, nn.ReLU)
    assert isinstance(agent.recurrent_layer, nn.GRUCell)
    assert isinstance(agent.output_layer, nn.Linear)
    assert agent.input_layer.in_features == 3 + 4 + 2

    obs = torch.zeros(5, 3, 2, 3)
    previous_actions = torch.zeros(5, 3, 2, 4)
    previous_actions[:, 1:, :, 2] = 1.0
    inputs = agent.build_inputs(obs, previous_actions)

    assert inputs.shape == (5, 3, 2, 9)
    assert torch.equal(inputs[..., :3], obs)
    assert torch.equal(inputs[..., 3:7], previous_actions)
    assert torch.equal(inputs[0, 0, :, -2:], torch.eye(2))

    q_values, last_hidden = agent.unroll(obs, previous_actions)
    assert q_values.shape == (5, 3, 2, 4)
    assert last_hidden.shape == (5, 2, 8)


def test_qplus_fix_sum_matches_formula_and_detaches_advantages():
    mixer = QPlusFixSumMixer(3, 2, 2, hidden_dim=4)
    with torch.no_grad():
        for parameter in mixer.parameters():
            parameter.zero_()
        mixer.weight_network[-1].bias.fill_(1.0)
        mixer.bias_network[-1].bias.fill_(0.5)

    chosen = torch.tensor([[2.0, 1.0]], requires_grad=True)
    maxima = torch.tensor([[3.0, 4.0]], requires_grad=True)
    states = torch.zeros(1, 3)
    actions = F.one_hot(torch.tensor([[0, 1]]), num_classes=2).float()

    weight = mixer.fixing_weight(states, actions)
    result = mixer(chosen, maxima, states, actions)
    expected = chosen.sum(-1) + weight.squeeze(-1) * (
        chosen.detach() - maxima.detach()
    ).sum(-1) + 0.5
    assert torch.allclose(result, expected)

    result.sum().backward()
    assert torch.equal(chosen.grad, torch.ones_like(chosen))
    assert maxima.grad is None


def test_qplus_fix_sum_preserves_individual_global_maximum():
    torch.manual_seed(7)
    mixer = QPlusFixSumMixer(4, 2, 3, hidden_dim=8)
    individual_qs = torch.tensor(
        [[0.1, 2.0, -0.5], [1.5, -1.0, 0.25]]
    )
    maxima = individual_qs.max(dim=-1).values
    state = torch.tensor([[0.25, -0.5, 1.0, 0.75]])

    joint_actions = list(product(range(3), repeat=2))
    totals = []
    for joint_action in joint_actions:
        indices = torch.tensor([joint_action])
        chosen = torch.stack(
            (
                individual_qs[0, joint_action[0]],
                individual_qs[1, joint_action[1]],
            )
        ).unsqueeze(0)
        onehot = F.one_hot(indices, num_classes=3).float()
        totals.append(mixer(chosen, maxima.unsqueeze(0), state, onehot))

    maximizing_action = joint_actions[torch.stack(totals).argmax().item()]
    assert maximizing_action == (1, 0)


def test_agent_rejects_wrong_previous_action_shape():
    agent = RecurrentQAgent(3, 2, 4)
    with pytest.raises(ValueError, match="previous_actions"):
        agent.build_inputs(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3))
