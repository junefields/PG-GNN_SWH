
# -*- coding: utf-8 -*-
"""Physics-guided spatial components for the PG-GNN manuscript.

Implements the spatial operations described in Sections 3.2.1 and 3.2.2:
* Parameter-free 1/2/4-hop neighbor SUM diffusion; scale-specific MLPs;
  learnable node-wise softmax fusion.
* Directed, wind-dependent message gates and eight successive processor layers.
* Each gated edge state is transformed by a message MLP before incoming SUM aggregation.
* Both node and edge latent states are passed from one processor layer to next.

Conventions
-----------
edge_index[0] gives sender nodes and edge_index[1] gives receiver nodes.
The raw U10/V10 vectors at the two edge endpoints are averaged BEFORE
normalization. Edges are directed from sender to receiver. Incoming messages
are SUMMED without degree normalization. The gate is sigmoid(tau * alignment),
with tau=5.0. A zero mean wind vector gives a neutral gate of 0.5.

The script contains the spatial components only, not the temporal predictor,
input/output encoders, training process, or full 72-hour inference pipeline.
A checkpoint trained with a different wind normalization rule may not yield
identical numerical predictions after this code replacement.
"""

# ---------------------------------------------------------------------------
# Code availability
# ---------------------------------------------------------------------------
# This repository releases the spatial components described in the manuscript
# (multi-scale diffusion front-end and wind-direction edge gate), one
# inference checkpoint, and one month of representative input data.
#
# The complete forecasting pipeline (temporal predictor, input/output
# encoders, Gaussian localization, training scripts and recursive 72-h
# inference) and the full development/test datasets are not redistributed
# here. For academic, non-commercial research they are available from the
# corresponding author upon reasonable request:
#
#     Haiqing Yu (corresponding author)  <yuhaiqing@sdu.edu.cn>
#
# Please state your name, affiliation and intended use, and cite the
# manuscript. Redistribution or commercial use requires written permission.
# ---------------------------------------------------------------------------

import torch
from torch import nn


def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    """Two affine layers separated by ReLU."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


def hop_diffuse(x: torch.Tensor, edge_index: torch.Tensor, hop: int) -> torch.Tensor:
    """Perform `hop` rounds of incoming-neighbor summation, without normalization.

    x: [N, D] node embeddings; edge_index: [2, E] sender/receiver indices.
    """
    if hop < 1:
        raise ValueError("hop must be >= 1")
    src, dst = edge_index
    curr = x
    for _ in range(hop):
        nxt = torch.zeros_like(curr)
        nxt.index_add_(0, dst, curr[src])
        curr = nxt
    return curr


class MultiScaleDiffusionFrontEnd(nn.Module):
    """1/2/4-hop diffusion with a separate MLP and learned softmax scale fusion."""

    def __init__(self, dim: int, hops=(1, 2, 4)):
        super().__init__()
        self.hops = tuple(hops)
        if not self.hops or any(h < 1 for h in self.hops):
            raise ValueError("hops must contain positive integers")
        self.scale_nets = nn.ModuleList([_mlp(2 * dim, dim) for _ in self.hops])
        self.fusion_attn = nn.Sequential(
            nn.Linear(dim * len(self.hops), dim),
            nn.ReLU(),
            nn.Linear(dim, len(self.hops)),
            nn.Softmax(dim=-1),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # h is the initially encoded [N, D] node state.
        representations = [
            net(torch.cat((h, hop_diffuse(h, edge_index, k)), dim=-1))
            for net, k in zip(self.scale_nets, self.hops)
        ]
        weights = self.fusion_attn(torch.cat(representations, dim=-1))
        return sum(
            weights[:, idx:idx + 1] * representation
            for idx, representation in enumerate(representations)
        )


def directed_edge_unit_vectors(
    node_xy: torch.Tensor,
    edge_index: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalized sender-to-receiver direction [E,2] in projected planar units."""
    src, dst = edge_index
    displacement = node_xy[dst] - node_xy[src]
    return displacement / (torch.linalg.vector_norm(
        displacement, dim=-1, keepdim=True
    ) + eps)


class WindDirectionEdgeGate(nn.Module):
    """One directed message-passing layer, updating BOTH node and edge states.

    Input:  h [N,D], edge_attr [E,D], raw wind_uv [N,2],
            edge_dir [E,2] (sender->receiver), edge_index [2,E].
    Output: (h_next [N,D], edge_next [E,D]).

    For edge i->j at layer l:
        raw_e_ij^l = edge_MLP([h_i^(l-1), h_j^(l-1), e_ij^(l-1)])
        e_ij^l = beta_ij * raw_e_ij^l
        m_j^l = sum_{i -> j} message_MLP(e_ij^l)
        h_j^l = node_MLP([h_j^(l-1), m_j^l])

    `edge_next` is the edge state consumed by the following layer.
    """

    def __init__(self, dim: int, tau: float = 5.0, eps: float = 1e-8):
        super().__init__()
        self.edge_net = _mlp(3 * dim, dim)
        self.message_net = _mlp(dim, dim)  # MLP(e_ij) before aggregation
        self.node_net = _mlp(2 * dim, dim)
        self.tau = float(tau)
        self.eps = float(eps)
        if self.eps <= 0:
            raise ValueError("eps must be > 0")

    def directional_weights(
        self,
        wind_uv: torch.Tensor,
        edge_dir: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return [E,1] gates based on raw wind average then normalization."""
        src, dst = edge_index
        local_wind = 0.5 * (wind_uv[src] + wind_uv[dst])
        wind_unit = local_wind / (
            torch.linalg.vector_norm(local_wind, dim=-1, keepdim=True)
            + self.eps
        )
        alignment = (wind_unit * edge_dir).sum(dim=-1, keepdim=True)
        alignment = alignment.clamp(-1.0, 1.0)
        return torch.sigmoid(self.tau * alignment)

    def forward(
        self,
        h: torch.Tensor,
        edge_attr: torch.Tensor,
        wind_uv: torch.Tensor,
        edge_dir: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index

        # Compute edge interactions.
        raw_edge = self.edge_net(
            torch.cat((h[src], h[dst], edge_attr), dim=-1)
        )

        # Apply wind-dependent directional gating.
        edge_next = raw_edge * self.directional_weights(
            wind_uv, edge_dir, edge_index
        )

        # Transform edge states before incoming SUM aggregation.
        messages = self.message_net(edge_next)

        incoming = torch.zeros_like(h)
        incoming.index_add_(0, dst, messages)

        # Update node states.
        node_next = self.node_net(
            torch.cat((h, incoming), dim=-1)
        )

        return node_next, edge_next


class EightLayerWindGatedProcessor(nn.Module):
    """Stack 8 separately parametrized edge-gated message passing layers.

    `edge_attr` is encoded once at initialization; after layer 1, the updated
    gated edge state is passed to each subsequent layer, rather than reusing
    the initially encoded static edge features.
    """

    def __init__(self, dim: int, num_layers: int = 8, tau: float = 5.0):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.layers = nn.ModuleList(
            [WindDirectionEdgeGate(dim, tau=tau) for _ in range(num_layers)]
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_attr: torch.Tensor,
        wind_uv: torch.Tensor,
        edge_dir: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            h, edge_attr = layer(
                h, edge_attr, wind_uv, edge_dir, edge_index
            )
        return h, edge_attr


class PG_GNN_SpatialComponents(nn.Module):
    """Spatial front-end + eight-layer processor, for ALREADY ENCODED features.

    Does NOT implement the manuscript's input encoder, SWH output decoder,
    or time-to-space coupling. `wind_uv` contains raw U10/V10 in m/s.
    """

    def __init__(self, dim: int = 128, tau: float = 5.0):
        super().__init__()
        self.diffusion = MultiScaleDiffusionFrontEnd(
            dim, hops=(1, 2, 4)
        )
        self.processor = EightLayerWindGatedProcessor(
            dim, num_layers=8, tau=tau
        )

    def forward(
        self,
        node_latent: torch.Tensor,
        edge_latent: torch.Tensor,
        wind_uv: torch.Tensor,
        node_xy: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_dir = directed_edge_unit_vectors(
            node_xy, edge_index
        )
        fused = self.diffusion(node_latent, edge_index)
        return self.processor(
            fused, edge_latent, wind_uv, edge_dir, edge_index
        )


if __name__ == "__main__":
    # Self-test on a small graph.
    torch.manual_seed(0)
    n_nodes, width = 5, 8

    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4],
        [1, 0, 2, 1, 3, 2, 4, 3],
    ])

    n_edges = edge_index.shape[1]
    node_xy = torch.stack(
        (torch.arange(n_nodes).float(), torch.zeros(n_nodes)), 1
    )

    h = torch.randn(n_nodes, width, requires_grad=True)
    e = torch.randn(n_edges, width, requires_grad=True)
    wind = torch.tensor([[5., 0.]] * n_nodes)

    edge_dir = directed_edge_unit_vectors(
        node_xy, edge_index
    )

    layer = WindDirectionEdgeGate(width)

    # Verify forward and reverse wind alignment.
    beta = layer.directional_weights(
        wind, edge_dir, edge_index
    ).squeeze(-1)

    assert beta[0] > 0.5 and beta[1] < 0.5

    # Verify neutral gating under zero wind.
    assert torch.isclose(
        layer.directional_weights(
            torch.zeros_like(wind), edge_dir, edge_index
        ),
        torch.full((n_edges, 1), 0.5)
    ).all()

    # Verify raw wind averaging before normalization.
    test_idx = torch.tensor([[0], [1]])
    test_w = torch.tensor([
        [10., 0.],
        [0., 1.],
        [0., 0.],
        [0., 0.],
        [0., 0.]
    ])

    score = layer.directional_weights(
        test_w,
        torch.tensor([[1., 0.]]),
        test_idx
    )

    expected = torch.sigmoid(
        torch.tensor(5.0) * 5.0 / (5.0**2 + 0.5**2)**0.5
    )
    torch.testing.assert_close(score.squeeze(), expected)

    # Verify that the message MLP precedes aggregation.
    one_h, one_e = layer(h, e, wind, edge_dir, edge_index)

    expected_incoming = torch.zeros_like(h)
    expected_incoming.index_add_(
        0, edge_index[1], layer.message_net(one_e)
    )

    expected_h = layer.node_net(
        torch.cat((h, expected_incoming), dim=-1)
    )
    torch.testing.assert_close(one_h, expected_h)

    # Verify eight-layer propagation and gradients.
    proc = EightLayerWindGatedProcessor(width)
    h_next, edge_next = proc(
        h, e, wind, edge_dir, edge_index
    )

    assert h_next.shape == (n_nodes, width)
    assert edge_next.shape == (n_edges, width)
    assert not torch.allclose(edge_next, e)

    (h_next.sum() + edge_next.sum()).backward()
    assert h.grad is not None and e.grad is not None

    model = PG_GNN_SpatialComponents(dim=width)
    h_out, e_out = model(
        h.detach(), e.detach(), wind, node_xy, edge_index
    )

    assert h_out.shape == (n_nodes, width)
    assert e_out.shape == (n_edges, width)

    print(
        "Spatial components: 1/2/4-hop diffusion + "
        "8 gated layers + message MLP OK"
    )
