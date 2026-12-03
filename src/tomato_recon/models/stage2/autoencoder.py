from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tomato_recon.data.schemas import OrganType, PlantBatch, TopologyRole
from tomato_recon.models.encoders.base import masked_mean
from tomato_recon.models.stage2.attention import QueryBlock


@dataclass
class Skeleton:
    xyz: Tensor
    valid: Tensor
    parent: Tensor
    organ: Tensor
    role: Tensor

    @classmethod
    def from_batch(cls, batch: PlantBatch) -> Skeleton:
        return cls(
            batch.node_xyz, batch.node_valid, batch.parent_index,
            batch.organ_type, batch.topology_role,
        )

    def to(self, device: torch.device) -> Skeleton:
        return Skeleton(*(value.to(device) for value in vars(self).values()))


class GraphAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: Tensor, bias: Tensor) -> Tensor:
        norm = self.norm(x)
        x = x + self.attention(norm, norm, norm, attn_mask=bias, need_weights=False)[0]
        return x + self.ffn(x)


def graph_structure(graph: Skeleton, xyz: Tensor) -> tuple[Tensor, Tensor]:
    """Return per-node structure and directed pair relations in padded slot space."""
    valid, parent = graph.valid, graph.parent
    slots = torch.arange(xyz.size(1), device=xyz.device).expand_as(parent)
    root = valid & (parent < 0)
    has_parent = valid & (parent >= 0)
    ancestor = torch.where(has_parent, parent, slots)
    depth = has_parent.long()
    for _ in range((xyz.size(1) - 1).bit_length()):
        depth = depth + depth.gather(1, ancestor)
        ancestor = ancestor.gather(1, ancestor)
    root_xyz = xyz.gather(1, ancestor[..., None].expand_as(xyz))
    parent_xyz = xyz.gather(1, torch.where(has_parent, parent, slots)[..., None].expand_as(xyz))
    child_parent = has_parent[:, :, None] & (parent[:, :, None] == slots[:, None, :])
    siblings = (
        has_parent[:, :, None] & has_parent[:, None, :]
        & (parent[:, :, None] == parent[:, None, :])
    )
    relation = siblings.long()
    relation = relation.masked_fill(child_parent, 2)
    relation = relation.masked_fill(child_parent.transpose(1, 2), 3)
    relation = relation.masked_fill(slots[:, :, None] == slots[:, None, :], 4)
    degree = child_parent.sum(dim=1)
    structural = torch.cat((
        xyz - root_xyz, xyz - parent_xyz,
        torch.stack((depth.float().log1p(), degree.float().log1p(), root.float()), dim=-1),
    ), dim=-1)
    return structural, relation


class SkeletonEncoder(nn.Module):
    def __init__(
        self, *, latent_tokens: int, latent_dim: int, hidden_dim: int, heads: int, layers: int,
        global_token: bool = False, topology: bool = True, anatomy_input: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.global_token = global_token
        self.position = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim))
        self.structure = nn.Linear(9, hidden_dim) if topology else None
        self.relations = nn.Embedding(5, heads) if topology else None
        self.organ = nn.Embedding(len(OrganType), hidden_dim) if anatomy_input else None
        self.role = nn.Embedding(len(TopologyRole), hidden_dim) if anatomy_input else None
        self.nodes = nn.ModuleList(GraphAttention(hidden_dim, heads) for _ in range(layers))
        self.queries = nn.Parameter(torch.randn(latent_tokens + int(global_token), latent_dim) * 0.02)
        self.query_projection = nn.Linear(latent_dim, hidden_dim)
        self.pool = QueryBlock(hidden_dim, heads)
        self.latent = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, latent_dim))

    def forward(self, graph: Skeleton) -> Tensor:
        valid = graph.valid
        if not valid.any(dim=1).all():
            raise ValueError("skeleton encoding requires at least one valid node per plant")
        xyz = graph.xyz.masked_fill(~valid[..., None], 0.0)
        x = self.position(xyz)
        batch, nodes, _ = xyz.shape
        if self.structure is not None:
            structure, relations = graph_structure(graph, xyz)
            x = x + self.structure(structure)
            bias = self.relations(relations).permute(0, 3, 1, 2)
        else:
            bias = x.new_zeros((batch, self.heads, nodes, nodes))
        if self.organ is not None:
            x = x + self.organ(graph.organ.masked_fill(~valid, 0))
            x = x + self.role(graph.role.masked_fill(~valid, 0))
        bias = bias.masked_fill(~valid[:, None, None, :], -torch.inf).flatten(0, 1)
        for block in self.nodes:
            x = block(x, bias)
        queries = self.query_projection(self.queries).expand(batch, -1, -1)
        if self.global_token:
            summary = masked_mean(x, valid, dim=1)[:, None]
            queries = torch.cat((queries[:, :-1], queries[:, -1:] + summary), dim=1)
        return self.latent(self.pool(queries, x, valid))


@dataclass
class GraphPrediction:
    xyz: Tensor
    existence: Tensor
    root: Tensor
    parent: Tensor
    junction: Tensor | None = None
    organ: Tensor | None = None
    role: Tensor | None = None


class SkeletonDecoder(nn.Module):
    def __init__(
        self, *, max_nodes: int, latent_dim: int, hidden_dim: int, heads: int, layers: int,
        junction: bool = False, anatomy_output: bool = False,
    ) -> None:
        super().__init__()
        self.node_queries = nn.Parameter(torch.randn(max_nodes, hidden_dim) * 0.02)
        self.memory = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList(QueryBlock(hidden_dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden_dim)
        self.xyz = nn.Linear(hidden_dim, 3)
        self.existence = nn.Linear(hidden_dim, 1)
        self.root = nn.Linear(hidden_dim, 1)
        self.child = nn.Linear(hidden_dim, hidden_dim)
        self.candidate_parent = nn.Linear(hidden_dim, hidden_dim)
        self.relative = nn.Sequential(nn.Linear(4, hidden_dim // 2), nn.GELU(),
                                      nn.Linear(hidden_dim // 2, 1))
        self.junction = nn.Linear(hidden_dim, 1) if junction else None
        self.organ = nn.Linear(hidden_dim, len(OrganType)) if anatomy_output else None
        self.role = nn.Linear(hidden_dim, len(TopologyRole)) if anatomy_output else None

    def forward(self, latent: Tensor) -> GraphPrediction:
        memory = self.memory(latent)
        nodes = self.node_queries.expand(len(latent), -1, -1)
        for block in self.blocks:
            nodes = block(nodes, memory)
        nodes = self.norm(nodes)
        xyz = self.xyz(nodes)
        relative = xyz[:, None, :, :] - xyz[:, :, None, :]
        geometry = torch.cat((relative, relative.norm(dim=-1, keepdim=True)), dim=-1)
        parent = self.child(nodes) @ self.candidate_parent(nodes).transpose(1, 2)
        parent = parent / nodes.size(-1) ** 0.5 + self.relative(geometry).squeeze(-1)
        diagonal = torch.eye(xyz.size(1), dtype=torch.bool, device=xyz.device)
        return GraphPrediction(
            xyz, self.existence(nodes).squeeze(-1), self.root(nodes).squeeze(-1),
            parent.masked_fill(diagonal, -torch.inf),
            self.junction(nodes).squeeze(-1) if self.junction is not None else None,
            self.organ(nodes) if self.organ is not None else None,
            self.role(nodes) if self.role is not None else None,
        )
