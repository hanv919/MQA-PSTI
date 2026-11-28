from math import isqrt

import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    """Spatial Attention Block"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=2, out_channels=1,
                              kernel_size=kernel_size, stride=1,
                              padding=kernel_size // 2)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        """
        x: Tensor of shape [B, C, H, W]
        returns: attention map [B, 1, H, W]
        """
        # Compute max-pooling and avg-pooling along channel axis
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)

        # Concatenate along channel axis
        combined = torch.cat([max_pool, avg_pool], dim=1)
        # Apply convolution + sigmoid
        attention_map = self.activation(self.conv(combined))
        return attention_map


class STGI(nn.Module):
    """Apply shared spatial attention to each paired template and to the search pair."""

    def __init__(self, search_cmsa=True, template_cmsa=True):
        super().__init__()
        self.search_cmsa = search_cmsa
        self.template_cmsa = template_cmsa
        self.spatial_attention = SpatialAttention()

    def _enhance_pair(self, visible, infrared):
        batch, tokens, channels = visible.shape
        side = isqrt(tokens)
        if side * side != tokens:
            raise ValueError("STGI requires a square token grid for each image.")
        pair = torch.cat((visible, infrared), dim=-1)
        pair = pair.transpose(1, 2).reshape(batch, 2 * channels, side, side)
        enhanced = pair + pair * self.spatial_attention(pair)
        return enhanced.flatten(2).transpose(1, 2).split(channels, dim=-1)

    def forward(self, x_v, x_i, search_tokens, templates):
        """Process the search grid, then static and dynamic template grids in order."""
        visible, infrared = x_v[:, :search_tokens], x_i[:, :search_tokens]
        if self.search_cmsa:
            visible, infrared = self._enhance_pair(visible, infrared)
        visible_groups, infrared_groups = [visible], [infrared]
        template_v, template_i = x_v[:, search_tokens:], x_i[:, search_tokens:]
        if templates < 1 or template_v.shape[1] % templates:
            raise ValueError("Template tokens must divide evenly among template frames.")
        for visible, infrared in zip(template_v.chunk(templates, 1), template_i.chunk(templates, 1)):
            if self.template_cmsa:
                visible, infrared = self._enhance_pair(visible, infrared)
            visible_groups.append(visible)
            infrared_groups.append(infrared)
        return torch.cat(visible_groups, 1), torch.cat(infrared_groups, 1)
