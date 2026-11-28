"""GEN3D generator: one photo -> occupancy (inside/outside) + colour for any 3D point.

    Generator = Encoder + pixel-aligned sampling + Decoder (occupancy MLP) + Texture field (colour MLP)

Coordinate convention (view-centric, camera POV):
  * points VIEW frame mein hotay hain: object camera ke hisaab se align hota hai aur camera -Z ki taraf dekhta hai.
  * Camera position: p_cam = p_view + t (t = camera translation offset, taqreeban (0, 0, -2))
  * 3D se 2D pixel formula: u = fx * x / (-z) + cx ,  v = cy - fy * y / (-z)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import build_encoder


# ------------------------------------------------------------------ building blocks
class PositionalEncoding(nn.Module):
    """(x, y, z) -> [p, sin(2^k pi p), cos(2^k pi p)] taake MLP sharp geometric details seekh sake."""

    def __init__(self, n_freqs):
        super().__init__()
        # Frequencies: pi * [1, 2, 4, 8, 16, 32...] generate karta hai
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freqs)) * math.pi, persistent=False)
        # out_dim = original 3 coordinates + (3 coordinates * 2 (sin/cos) * n_freqs)
        # e.g., agar n_freqs=6 ho toh: 3 + 3*2*6 = 39 dimensions banti hain!
        self.out_dim = 3 + 3 * 2 * n_freqs

    def forward(self, p):                                   # Input shape: (Batch, N_points, 3)
        x = p[..., None] * self.freqs   # none is used for adding new dimension                    # Shape: (Batch, N, 3, Freqs)
        # Har frequency par sin aur cos calculate kiya
        enc = torch.cat([torch.sin(x), torch.cos(x)], -1).flatten(-2)
        # Original (x,y,z) ke sath frequencies ko jod diya (Concatenate)
        return torch.cat([p, enc], -1)                      # Output shape: (Batch, N, out_dim)

#neural network layer 
class ResBlock(nn.Module):
    """Fully connected residual block: x + fc(relu(fc(relu(x)))). 
    Iska faida yeh hai ke deep layers mein gradients vanish nahi hotay."""

    def __init__(self, dim): # dim ek number hai jo batata hai ke is block mein data ki kitni features hain.
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, x):
        # x + ... ka matlab skip connection hai (Residual Add)
        return x + self.fc2(F.relu(self.fc1(F.relu(x))))


class PointMLP(nn.Module):
    """Per-point MLP jo Occupancy Decoder aur Texture Field dono ke liye use hoti hai."""

    def __init__(self, in_dim, hidden, n_blocks, out_dim):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)               # Input layer: 551 dims -> 256 dims
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(n_blocks)]) # 4 ya 5 ResBlocks
        self.out = nn.Linear(hidden, out_dim)              # Output layer: 256 -> out_dim (1 ya 3)

    def forward(self, x):
        return self.out(F.relu(self.blocks(self.inp(x))))


def project(points_view, t, K):
    """View-frame 3D points ko 2D photo ke pixel (u, v) aur depth mein convert karta hai."""
    p = points_view + t[:, None, :]                        # Camera translation apply ki
    depth = (-p[..., 2]).clamp(min=1e-4)                   # Depth Z coordinate (clamp taake zero division na ho)
    # Camera intrinsic matrix K ke zariye standard pinhole projection
    u = K[:, None, 0, 0] * p[..., 0] / depth + K[:, None, 0, 2]  # Horizontal pixel coordinate
    v = K[:, None, 1, 2] - K[:, None, 1, 1] * p[..., 1] / depth  # Vertical pixel coordinate
    return u, v, depth


def sample_features(fmap, u, v, img_size):
    """2D Feature Map se (u, v) pixel ke mutabiq features uthata hai (Bilinear interpolation)."""
    # Pixel coordinates (0 to 224) ko normalize karke PyTorch grid range (-1 to +1) mein laya
    grid = torch.stack([u / img_size * 2 - 1, v / img_size * 2 - 1], -1)[:, :, None, :]  # (B,N,1,2)
    # Bilinear interpolation se feature extract kiya
    feat = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return feat[..., 0].transpose(1, 2)                    # Shape: (B, N, C)


# ------------------------------------------------------------------ the generator
class Generator(nn.Module):
    """Master Generator: 2D Photo -> 3D Occupancy Field + Texture Field."""

    def __init__(self, cfg):
        super().__init__()
        g = cfg["generator"]
        self.img_size = g["encoder"]["img_size"]
        self.pixel_aligned = g.get("pixel_aligned", True)
        
        # 1. 2D Image Encoder (DINOv2)
        self.encoder = build_encoder(g["encoder"])
        # 2. Positional Encoding
        self.posenc = PositionalEncoding(g["decoder"]["pos_enc_freqs"])

        feat = g["encoder"]["out_dim"]                     # 256
        # in_dim = 39 (PosEnc) + 256 (Global Feature) + 256 (Pixel Aligned Feature) = 551 dimensions!
        in_dim = self.posenc.out_dim + feat + (feat if self.pixel_aligned else 0)
        
        # 3. Occupancy Decoder (out_dim=1: Inside/Outside logit)
        self.decoder = PointMLP(in_dim, g["decoder"]["hidden"], g["decoder"]["layers"], 1)
        # 4. Texture Field (out_dim=3: RGB color)
        self.texture = PointMLP(in_dim, g["texture_field"]["hidden"], g["texture_field"]["layers"], 3)

    def encode(self, image):
        """Image ko ek baar encode karta hai, taake bar bar 100k points ke liye encoder na chalana pare."""
        return self.encoder(image)                          # Returns: global (B, 256), fmap (B, 256, 16, 16)

    def point_features(self, enc, points, t, K):
        """Har 3D point ke liye complete 551-dimensional feature vector banata hai."""
        g, fmap = enc
        # Positional encoding aur global image feature ko joda
        parts = [self.posenc(points), g[:, None, :].expand(-1, points.shape[1], -1)]
        if self.pixel_aligned:
            # 3D point ko photo par project kiya aur local patch feature uthaya
            u, v, _ = project(points, t, K)
            parts.append(sample_features(fmap, u, v, self.img_size))
        return torch.cat(parts, -1)                         # Shape: (B, N, 551)

    def occupancy_logits(self, enc, points, t, K):
        """Points par occupancy predict karta hai (Raw logits: positive = inside, negative = outside)."""
        return self.decoder(self.point_features(enc, points, t, K))[..., 0]      # Shape: (B, N)

    def colour(self, enc, points, t, K):
        """Points par RGB color predict karta hai (Sigmoid se 0 se 1 ke darmiyan range aati hai)."""
        return torch.sigmoid(self.texture(self.point_features(enc, points, t, K)))  # Shape: (B, N, 3)

    def forward(self, image, points, surf_points, t, K):
        """Training ke waqt ek sath occupancy aur texture calculate karta hai."""
        enc = self.encode(image)
        return self.occupancy_logits(enc, points, t, K), self.colour(enc, surf_points, t, K)


def generator_loss(occ_logits, occ_gt, rgb_pred, rgb_gt, lambda_tex):
    """Training Loss: Binary Cross Entropy (Occupancy) + L1 Loss (Color)."""
    # 1. Occupancy Loss: Binary Cross Entropy with Logits
    l_occ = F.binary_cross_entropy_with_logits(occ_logits, occ_gt.float())
    # 2. Texture Loss: Mean Absolute Error (L1 distance)
    l_tex = (rgb_pred - rgb_gt).abs().mean()
    # Total combined loss
    return l_occ + lambda_tex * l_tex, {"occ": l_occ.item(), "tex": l_tex.item()}


@torch.no_grad()
def iou(occ_logits, occ_gt):
    """Evaluation Metric: Intersection-over-Union (IoU) of predicted solid vs actual solid points."""
    pred, gt = occ_logits > 0, occ_gt.bool()
    inter = (pred & gt).sum(1).float()                      # Common solid points
    union = (pred | gt).sum(1).float().clamp(min=1)         # Total solid points
    return (inter / union).mean().item()                    # Average IoU over batch

