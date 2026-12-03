from __future__ import annotations

from torch import Tensor, nn


class QueryBlock(nn.Module):
    """Update a small set of queries from itself and a masked memory."""

    def __init__(self, width: int, heads: int, *, memory_width: int | None = None) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(
            width, heads, kdim=memory_width, vdim=memory_width, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, queries: Tensor, memory: Tensor, valid: Tensor | None = None) -> Tensor:
        norm = self.self_norm(queries)
        queries = queries + self.self_attn(norm, norm, norm, need_weights=False)[0]
        queries = queries + self.cross_attn(
            self.cross_norm(queries), memory, memory,
            key_padding_mask=None if valid is None else ~valid, need_weights=False,
        )[0]
        return queries + self.ffn(queries)
