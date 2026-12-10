"""HSTformer for 3–12 h wind-vector forecasting on a 27×27 ERA5 grid.

Instantiate HierarchicalSTAEformer() and pass a tensor of shape
(batch, 8, 729, 2). The output has shape (batch, 4, 729, 2).
The two channels are u10 and v10 in m/s, in that order.
Spatial attention uses 9×9 query tiles with radius-specific neighborhoods.
"""

import torch
from torch import nn
from torch.nn import functional as F


GRID_HEIGHT = 27
GRID_WIDTH = 27
NUM_NODES = GRID_HEIGHT * GRID_WIDTH
INPUT_STEPS = 8
OUTPUT_STEPS = 4
WIND_COMPONENTS = 2
INPUT_EMBEDDING_DIM = 32
ADAPTIVE_EMBEDDING_DIM = 64
MODEL_DIM = INPUT_EMBEDDING_DIM + ADAPTIVE_EMBEDDING_DIM
FEED_FORWARD_DIM = 128
NUM_HEADS = 4
DROPOUT = 0.1
TEMPORAL_KERNELS = (3, 5)
SPATIAL_KERNEL = 3
TEMPORAL_STRIDES = (1, 2, 4)
TEMPORAL_DEPTHS = (4, 2, 2)
SPATIAL_RADII = (1, 2, 4)
SPATIAL_DEPTH = 4
SPATIAL_TILE_SIZE = 9


class SpatialTileLayout(nn.Module):
    """Collect one tile's queries and the surrounding candidate keys."""

    def __init__(self, radius, spatial_mask):
        super().__init__()
        tile_rows, tile_columns = torch.meshgrid(
            torch.arange(0, GRID_HEIGHT, SPATIAL_TILE_SIZE),
            torch.arange(0, GRID_WIDTH, SPATIAL_TILE_SIZE),
            indexing="ij",
        )
        tile_rows = tile_rows.flatten()[:, None]
        tile_columns = tile_columns.flatten()[:, None]

        def positions(start, stop):
            offsets = torch.arange(start, stop)
            rows, columns = torch.meshgrid(offsets, offsets, indexing="ij")
            return tile_rows + rows.flatten(), tile_columns + columns.flatten()

        query_rows, query_columns = positions(0, SPATIAL_TILE_SIZE)
        key_rows, key_columns = positions(-radius, SPATIAL_TILE_SIZE + radius)
        valid_rows = (key_rows >= 0) & (key_rows < GRID_HEIGHT)
        valid_columns = (key_columns >= 0) & (key_columns < GRID_WIDTH)
        query_indices = query_rows * GRID_WIDTH + query_columns
        key_indices = key_rows.clamp(0, GRID_HEIGHT - 1) * GRID_WIDTH
        key_indices = key_indices + key_columns.clamp(0, GRID_WIDTH - 1)

        # Clamp indices for gathering, then mask the out-of-grid positions.
        keep = spatial_mask[query_indices[:, :, None], key_indices[:, None, :]]
        keep = keep & (valid_rows & valid_columns)[:, None, :]
        self.register_buffer("query_indices", query_indices, persistent=False)
        self.register_buffer("key_indices", key_indices, persistent=False)
        self.register_buffer("keep", keep, persistent=False)
        self.register_buffer("restore_order", query_indices.flatten().argsort(), persistent=False)

    @staticmethod
    def gather(values, indices):
        return values.index_select(-2, indices.flatten()).unflatten(-2, indices.shape)

    def forward(self, query, key, value, head_dim):
        query = self.gather(query, self.query_indices)
        key = self.gather(key, self.key_indices)
        value = self.gather(value, self.key_indices)
        scores = (query @ key.transpose(-1, -2)) / (head_dim ** 0.5)
        output = scores.masked_fill(~self.keep, -torch.inf).softmax(dim=-1) @ value
        return output.flatten(-3, -2).index_select(-2, self.restore_order)


class AttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = MODEL_DIM // NUM_HEADS
        self.FC_Q = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.FC_K = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.FC_V = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.out_proj = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.spatial_mask = None
        self.tile_layout = None

    def forward(self, x):
        batch_size = x.shape[0]
        query = torch.cat(self.FC_Q(x).split(self.head_dim, dim=-1), dim=0)
        key = torch.cat(self.FC_K(x).split(self.head_dim, dim=-1), dim=0)
        value = torch.cat(self.FC_V(x).split(self.head_dim, dim=-1), dim=0)

        if self.tile_layout is None:
            scores = (query @ key.transpose(-1, -2)) / (self.head_dim ** 0.5)
            output = torch.softmax(scores, dim=-1) @ value
        else:
            output = self.tile_layout(query, key, value, self.head_dim)
        return self.out_proj(torch.cat(output.split(batch_size, dim=0), dim=-1))


class SelfAttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = AttentionLayer()
        self.ffn = nn.Sequential(
            nn.Linear(MODEL_DIM, FEED_FORWARD_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(FEED_FORWARD_DIM, MODEL_DIM),
        )
        self.ln1 = nn.LayerNorm(MODEL_DIM)
        self.ln2 = nn.LayerNorm(MODEL_DIM)
        self.dp1 = nn.Dropout(DROPOUT)
        self.dp2 = nn.Dropout(DROPOUT)

    def forward(self, x, axis):
        x = x.transpose(axis, -2)
        x = self.ln1(x + self.dp1(self.attn(x)))
        x = self.ln2(x + self.dp2(self.ffn(x)))
        return x.transpose(axis, -2)


class SpatioTemporalGuidedDecomposition(nn.Module):
    """Separate the embedded wind field into background and perturbation."""

    def __init__(self):
        super().__init__()
        self.temporal_scale_logits = nn.Parameter(torch.zeros(len(TEMPORAL_KERNELS)))
        self.temporal_refine = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.spatial_refine = nn.Linear(MODEL_DIM, MODEL_DIM)
        self.decomp_gate = nn.Sequential(
            nn.Linear(3 * MODEL_DIM, MODEL_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DIM, MODEL_DIM),
            nn.Sigmoid(),
        )

    def _temporal_smooth(self, x):
        batch, steps, nodes, channels = x.shape
        sequence = x.permute(0, 2, 3, 1).reshape(batch * nodes, channels, steps)
        weights = torch.softmax(self.temporal_scale_logits, dim=0)
        smooth = sum(
            weight * F.avg_pool1d(sequence, kernel, stride=1, padding=kernel // 2)
            for weight, kernel in zip(weights, TEMPORAL_KERNELS)
        )
        return smooth.reshape(batch, nodes, channels, steps).permute(0, 3, 1, 2)

    @staticmethod
    def _spatial_smooth(x):
        batch, steps, nodes, channels = x.shape
        grid = x.reshape(batch * steps, GRID_HEIGHT, GRID_WIDTH, channels)
        grid = grid.permute(0, 3, 1, 2)
        smooth = F.avg_pool2d(grid, SPATIAL_KERNEL, stride=1, padding=SPATIAL_KERNEL // 2)
        return smooth.permute(0, 2, 3, 1).reshape(batch, steps, nodes, channels)

    def forward(self, x):
        temporal_base = self.temporal_refine(self._temporal_smooth(x))
        spatial_base = self.spatial_refine(self._spatial_smooth(x))
        smooth_base = 0.5 * (temporal_base + spatial_base)
        gate = self.decomp_gate(torch.cat((x, temporal_base, spatial_base), dim=-1))
        background = gate * smooth_base + (1.0 - gate) * x
        return background, x - background


class MultiScaleTemporalExperts(nn.Module):
    """Model background evolution at three temporal strides."""

    def __init__(self):
        super().__init__()
        self.temporal_experts = nn.ModuleList(
            nn.ModuleList(SelfAttentionLayer() for _ in range(depth))
            for depth in TEMPORAL_DEPTHS
        )
        self.router = nn.Sequential(
            nn.Linear(MODEL_DIM, MODEL_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DIM, len(TEMPORAL_STRIDES)),
            nn.Softmax(dim=-1),
        )

    @staticmethod
    def _upsample(x, target_steps):
        batch, steps, nodes, channels = x.shape
        if steps == target_steps:
            return x
        sequence = x.permute(0, 2, 3, 1).reshape(batch * nodes, channels, steps)
        sequence = F.interpolate(sequence, size=target_steps, mode="linear", align_corners=False)
        return sequence.reshape(batch, nodes, channels, target_steps).permute(0, 3, 1, 2)

    def forward(self, x):
        batch, steps, _, _ = x.shape
        mean_features = x.mean(dim=(1, 2))
        mean_changes = (x[:, 1:] - x[:, :-1]).abs().mean(dim=(1, 2))
        weights = self.router(mean_features + mean_changes)

        output = 0.0
        for index, (stride, layers) in enumerate(zip(TEMPORAL_STRIDES, self.temporal_experts)):
            features = x[:, ::stride]
            for layer in layers:
                features = layer(features, axis=1)
            features = self._upsample(features, steps)
            output = output + weights[:, index].view(batch, 1, 1, 1) * features
        return output


class AdaptiveSpatialExperts(nn.Module):
    """Model perturbations within three square neighborhoods."""

    def __init__(self):
        super().__init__()
        self.spatial_experts = nn.ModuleList(
            nn.ModuleList(SelfAttentionLayer() for _ in range(SPATIAL_DEPTH))
            for _ in SPATIAL_RADII
        )
        rows = torch.arange(GRID_HEIGHT).repeat_interleave(GRID_WIDTH)
        columns = torch.arange(GRID_WIDTH).repeat(GRID_HEIGHT)
        row_distance = (rows[:, None] - rows).abs()
        column_distance = (columns[:, None] - columns).abs()
        # Store the shared masks under the same names as the training checkpoints.
        self.spatial_masks = nn.ParameterList(
            nn.Parameter((row_distance <= radius) & (column_distance <= radius), requires_grad=False)
            for radius in SPATIAL_RADII
        )
        for radius, layers, mask in zip(SPATIAL_RADII, self.spatial_experts, self.spatial_masks):
            layout = SpatialTileLayout(radius, mask)
            for layer in layers:
                layer.attn.spatial_mask = mask
                layer.attn.tile_layout = layout
        self.router = nn.Sequential(
            nn.Linear(MODEL_DIM, MODEL_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DIM, len(SPATIAL_RADII)),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        batch = x.shape[0]
        weights = self.router(x.mean(dim=(1, 2)))
        output = 0.0
        for index, layers in enumerate(self.spatial_experts):
            features = x
            for layer in layers:
                features = layer(features, axis=2)
            output = output + weights[:, index].view(batch, 1, 1, 1) * features
        return output


class TemporalComponentBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_branch = MultiScaleTemporalExperts()
        self.out_norm = nn.LayerNorm(MODEL_DIM)

    def forward(self, x):
        return self.out_norm(x + self.temporal_branch(x))


class SpatialComponentBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_branch = AdaptiveSpatialExperts()
        self.out_norm = nn.LayerNorm(MODEL_DIM)

    def forward(self, x):
        return self.out_norm(x + self.spatial_branch(x))


class HierarchicalSTAEformer(nn.Module):
    """Complete HSTformer with parallel experts and delayed gated fusion."""

    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(WIND_COMPONENTS, INPUT_EMBEDDING_DIM)
        self.adaptive_embedding = nn.Parameter(
            torch.empty(INPUT_STEPS, NUM_NODES, ADAPTIVE_EMBEDDING_DIM)
        )
        nn.init.xavier_uniform_(self.adaptive_embedding)

        self.decomp = SpatioTemporalGuidedDecomposition()
        self.background_block = TemporalComponentBlock()
        self.perturbation_block = SpatialComponentBlock()
        self.delayed_fusion = nn.Sequential(
            nn.Linear(2 * MODEL_DIM, MODEL_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DIM, MODEL_DIM),
            nn.Sigmoid(),
        )
        self.output_proj = nn.Linear(INPUT_STEPS * MODEL_DIM, OUTPUT_STEPS * WIND_COMPONENTS)

    def forward(self, wind):
        if wind.ndim != 4 or wind.shape[1:] != (INPUT_STEPS, NUM_NODES, WIND_COMPONENTS):
            raise ValueError("Expected input of shape (batch, 8, 729, 2).")

        batch = wind.shape[0]
        embedded = self.input_proj(wind)
        adaptive = self.adaptive_embedding.expand(batch, -1, -1, -1)
        background, perturbation = self.decomp(torch.cat((embedded, adaptive), dim=-1))

        background = self.background_block(background)
        perturbation = self.perturbation_block(perturbation)
        gate = self.delayed_fusion(torch.cat((background, perturbation), dim=-1))
        fused = gate * background + (1.0 - gate) * perturbation

        per_node = fused.transpose(1, 2).reshape(batch, NUM_NODES, INPUT_STEPS * MODEL_DIM)
        forecast = self.output_proj(per_node).reshape(batch, NUM_NODES, OUTPUT_STEPS, WIND_COMPONENTS)
        return forecast.transpose(1, 2)


if __name__ == "__main__":
    model = HierarchicalSTAEformer()
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Trainable parameters: {count:,}")
