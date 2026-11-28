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