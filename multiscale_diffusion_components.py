# -*- coding: utf-8 -*-
"""
Components introduced on top of the reference graph-network formulation.

The base field model follows the mesh-based graph-network processor of
Pfaff et al. (2021, ICLR), "Learning Mesh-Based Simulation with Graph
Networks" (see README, References). This module documents, in readable
source, ONLY the components we introduce beyond that reference
formulation; the full pipeline wiring (input encoding, target anchoring,
two-stage coupling, data handling) is provided in the compiled modules
and is not restated here.

Two components (Sections 3.x of the manuscript):

1. MultiScaleDiffusionFrontEnd
   MeshGraphNets propagates messages one hop per processor step. Here the
   node state is instead diffused in parallel over 1-, 2- and 4-hop
   neighbourhoods (repeated 1-hop index aggregation with shared edge
   attributes), each scale passed through its own MLP, and the three
   scale embeddings are fused per node by a learned softmax attention.
   This exposes far-range wave development (4-hop ~ several grid cells)
   to the first processor step without deepening the network.

2. WindDirectionEdgeGate
   Each edge message in every propagation layer is scaled by a physics-
   based gate: the cosine between the locally interpolated 10 m wind
   direction and the edge direction, clamped to [-1, 1] and squashed by
   sigmoid(tau * cos) with tau = 5.0 (sigmoid(+/-5) = 0.993 / 0.007).
   Downwind edges therefore transmit messages almost unmodified, while
   upwind and cross-wind edges are attenuated, biasing information flow
   along the storm-forcing direction.

These classes are faithful (isolated) extractions of the corresponding
code paths in the released compiled model modules and are intended for
reading; running the forecast does not import this file.

Naming note: in the compiled model modules the front-end scale MLPs are
registered as `c1/c2/c4`, the fusion attention as `attn`, and the gated
propagation layers as `e_nets[i]` / `n_nets[i]` (i = 0..7) inside
nn.ModuleLists; the shapes of `edge_net`/`node_net` here match those
checkpoint entries one-to-one.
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
    """Diffuse node features over `hop` hops by repeated 1-hop aggregation.

    Args:
        x: [N, D] node features.
        edge_index: [2, E] graph edges (source, target).
        hop: number of aggregation passes (1, 2 or 4 here).

    Returns:
        [N, D] neighbourhood-diffused features.
    """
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


class WindDirectionEdgeGate(nn.Module):
    """Directional message passing layer gated by the local wind direction.

    One processor layer: edge MLP -> physics gate -> target-side
    aggregation -> node update MLP.
    """

    def __init__(self, dim: int, tau: float = 5.0):
        super().__init__()
        self.edge_net = _mlp(3 * dim, dim)  # cat(h_src, h_dst, edge_embedding)
        self.node_net = _mlp(2 * dim, dim)  # cat(h, aggregated messages)
        self.tau = float(tau)

    def forward(
        self,
        h: torch.Tensor,          # [N, D] node features
        edge_attr: torch.Tensor,  # [E, D] embedded static edge attributes
        wind_dir_unit: torch.Tensor,  # [N, 2] unit 10 m wind vector at nodes
        edge_dir: torch.Tensor,   # [E, 2] unit edge-direction vectors
        edge_index: torch.Tensor, # [2, E]
    ) -> torch.Tensor:
        src, dst = edge_index
        ep = self.edge_net(torch.cat([h[src], h[dst], edge_attr], dim=1))
        # local wind direction averaged over the two edge endpoints
        wd_edge = 0.5 * (wind_dir_unit[src] + wind_dir_unit[dst])
        cos = torch.sum(wd_edge * edge_dir, dim=1, keepdim=True)
        phys_w = torch.sigmoid(torch.clamp(cos, -1.0, 1.0) * self.tau)
        ep = ep * phys_w
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, ep.type_as(agg))
        return self.node_net(torch.cat([h, agg], dim=1))


if __name__ == "__main__":
    # shape self-check on a tiny synthetic triangle graph (no data needed)
    torch.manual_seed(0)
    N, E, D = 32, 96, 128
    h = torch.randn(N, D)
    edge_index = torch.stack(
        [torch.randint(0, N, (E,)), torch.randint(0, N, (E,))], dim=0
    )
    edge_attr = torch.randn(E, D)
    wind = torch.randn(N, 2)
    wind = wind / wind.norm(dim=1, keepdim=True)
    edir = torch.randn(E, 2)
    edir = edir / edir.norm(dim=1, keepdim=True)

    front = MultiScaleDiffusionFrontEnd(D)
    fused = front(h, edge_index)
    layer = WindDirectionEdgeGate(D, tau=5.0)
    out = layer(fused, edge_attr, wind, edir, edge_index)
    print("front-end:", tuple(fused.shape), " gated layer:", tuple(out.shape))
    assert fused.shape == h.shape and out.shape == h.shape
    print("OK")
