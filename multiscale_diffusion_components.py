# -*- coding: utf-8 -*-
"""
Readable implementation of the spatial components described in manuscript
Sections 3.2.1 (multiscale graph diffusion) and 3.2.2 (directional edge gate).

The underlying mesh graph-network concept is described by Pfaff et al. (2021).
Only the two additional components are provided here; this file is NOT a
complete training or 72 h inference pipeline.

Multiscale diffusion
--------------------
The encoded node features are propagated by parameter-free *summation* over
incoming neighbours. This operation is repeated independently for 1, 2 and
4 graph hops, without degree normalization, matching the equations in
Section 3.2.1. Each scale is concatenated with the original encoded node
features and mapped through its own two-layer MLP. Node-wise softmax
attention fuses the resulting three representations.

Wind-dependent directional message passing
------------------------------------------
For a directed edge i -> j, the *raw* 10 m wind vectors at the two nodes are
first averaged, and the resulting mean wind vector is then normalized:

    w_ij = (w_i + w_j)/2
    w_ij_unit = w_ij/(||w_ij||_2 + epsilon)

The edge direction is d_ij = (x_j-x_i)/(||x_j-x_i||_2 + epsilon), where the
coordinates have been projected to consistent planar distance units. The
edge gate is beta_ij = sigmoid(tau * clamp(<w_ij_unit, d_ij>, -1, 1));
tau = 5.0. Each directed message is gated before being summed at its
receiving node. The reverse edge is a separate directed edge.

IMPORTANT: This script implements the mathematical convention in the
manuscript. An earlier public component example first normalized each node's
wind and *then* averaged the unit vectors; those operations are not equivalent.
A model checkpoint trained with the earlier convention should not be assumed
to produce identical predictions if its inference implementation is changed.
The pre-existing weight file is preserved without modification.
"""

import torch
import torch.nn as nn


def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    """Two-layer MLP used for all scale/edge transforms (Linear-ReLU-Linear)."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


def hop_diffuse(x: torch.Tensor, edge_index: torch.Tensor, hop: int) -> torch.Tensor:
    """Diffuse node features by `hop` rounds of unnormalized incoming sums.

    Args:
        x: [N, D] node features.
        edge_index: [2, E] graph edges (source, target).
        hop: number of aggregation passes (1, 2 or 4 here).

    Returns:
        [N, D] neighbourhood-diffused features.
    """
    if hop < 1:
        raise ValueError("hop must be >= 1")
    curr = x
    for _ in range(hop):
        agg = torch.zeros_like(curr)
        agg.index_add_(0, edge_index[1], curr[edge_index[0]])
        curr = agg
    return curr


class MultiScaleDiffusionFrontEnd(nn.Module):
    """Parallel 1/2/4-hop diffusion with learned per-node scale fusion.

    Replaces the single-hop aggregation that would precede the processor
    in the reference (MeshGraphNets) formulation.
    """

    def __init__(self, dim: int, hops=(1, 2, 4)):
        super().__init__()
        self.hops = tuple(hops)
        # one MLP per diffusion scale: concat(x, diffused_x) -> dim
        self.scale_nets = nn.ModuleList(
            [_mlp(2 * dim, dim) for _ in self.hops]
        )
        # per-node softmax attention over the scale embeddings
        self.fusion_attn = nn.Sequential(
            nn.Linear(len(self.hops) * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, len(self.hops)),
            nn.Softmax(dim=-1),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """h: [N, D] encoded node state; edge_index: [2, E]. -> fused [N, D]."""
        scales = []
        for net, hop in zip(self.scale_nets, self.hops):
            diffused = hop_diffuse(h, edge_index, hop)
            scales.append(net(torch.cat([h, diffused], dim=1)))
        w = self.fusion_attn(torch.cat(scales, dim=1))  # [N, n_hops]
        out = 0
        for i, s in enumerate(scales):
            out = out + w[:, i : i + 1] * s
        return out


def directed_edge_unit_vectors(
    node_xy: torch.Tensor,
    edge_index: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute each directed edge's unit vector from projected node coordinates.

    Args:
        node_xy: [N, 2] projected planar coordinates (same units for x and y).
        edge_index: [2, E], with source i and receiving node j.
        eps: small positive constant in the manuscript normalization formula.

    Returns:
        [E, 2] oriented vectors from source to receiving node. Two opposing
        directed edges have opposing orientations.
    """
    src, dst = edge_index
    delta = node_xy[dst] - node_xy[src]
    return delta / (torch.linalg.vector_norm(delta, dim=1, keepdim=True) + eps)


class WindDirectionEdgeGate(nn.Module):
    """One graph processor layer with the manuscript's directional edge gate.

    Raw messages are computed using a two-layer MLP from the source node,
    receiving node and encoded edge feature. The soft directional weight is
    multiplied into each message before an *unnormalized* incoming sum and a
    two-layer node-update MLP. Section 3.2.2 describes eight such layers.

    `wind_uv` is the RAW zonal/meridional wind vector, not a unit vector.
    `edge_dir` must be directed, source -> receiving node, and normalized
    (see `directed_edge_unit_vectors`).
    """

    def __init__(self, dim: int, tau: float = 5.0, eps: float = 1e-8):
        super().__init__()
        self.edge_net = _mlp(3 * dim, dim)
        self.node_net = _mlp(2 * dim, dim)
        self.tau = float(tau)
        self.eps = float(eps)
        if self.eps <= 0:
            raise ValueError("eps must be positive")

    def directional_weights(
        self,
        wind_uv: torch.Tensor,        # [N, 2], raw (U10, V10) in m/s
        edge_dir: torch.Tensor,       # [E, 2], directed unit edge vectors
        edge_index: torch.Tensor,     # [2, E] (source, receiver)
    ) -> torch.Tensor:
        """Return beta_ij = sigmoid(tau * clip(<w_ij_unit, d_ij>,-1,1))."""
        src, dst = edge_index