"""GEN3D image encoder.

Final choice: DINOv2 ViT-S/14 (pretrained, fine-tuned by us).
Ablation baselines: ResNet-18 (ImageNet-pretrained) and ResNet-18 (from scratch).

Har encoder 2 cheezein return karta hai:
    global_feat : (B, out_dim)          -> Pure image ka overall context (category, style, color)
    feat_map    : (B, out_dim, H', W')  -> Spatial features jo pixel-aligned sampling ke liye use hotay hain
"""
import torch
import torch.nn as nn

# ImageNet dataset ke standard mean aur std deviation (normalization ke liye)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv2Encoder(nn.Module):
    """DINOv2 ViT-S/14 (21M params). 224x224 input -> 16x16 patch grid, 384-d features."""

    def __init__(self, out_dim=256, pretrained=True, freeze_blocks=8, img_size=224):
        super().__init__()
        import timm

        # timm library se Meta ka official pre-trained DINOv2 small model load kiya
        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0,  # classification head nahi chahiye, sirf features chahiye
        )
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1) # CLS token (usually 1)
        self.grid = img_size // 14  # 224 / 14 = 16 (16x16 ka grid banta hai)
        c = self.backbone.embed_dim  # DINOv2-small ka feature dimension 384 hota hai

        # Low-data fine-tuning: Patch embedding aur pehle 8 blocks ko freeze kar diya
        # Is se model purani visual knowledge nahi bhoolta aur GPU memory bachti hai
        if pretrained and freeze_blocks > 0:
            for p in self.backbone.patch_embed.parameters():
                p.requires_grad = False
            for blk in self.backbone.blocks[:freeze_blocks]:
                for p in blk.parameters():
                    p.requires_grad = False

        # Output dimensions ko 384 se hamare desired out_dim (256) par project karne ke layers
        self.global_proj = nn.Linear(c, out_dim)                  # Global CLS vector ke liye
        self.map_proj = nn.Conv2d(c, out_dim, kernel_size=1)     # 2D Feature Map ke liye 1x1 Conv

    def forward(self, img):
        # 1. Image ko DINOv2 transformer backbone se guzara
        tokens = self.backbone.forward_features(img)          # Shape: (B, 1 + 256, 384)

        # 2. Pehla token CLS token hota hai (pure image ka summary token)
        cls = tokens[:, 0]                                    # Shape: (B, 384)

        # 3. Baqi 256 tokens image ke 16x16 patches ke hotay hain
        patches = tokens[:, self.n_prefix:]                   # Shape: (B, 256, 384)
        b, n, c = patches.shape # return three different values and store in three variable

        # 4. In 256 tokens ko wapis 2D feature map grid (16x16) mein reshape kiya
        fmap = patches.transpose(1, 2).reshape(b, c, self.grid, self.grid)  # Shape: (B, 384, 16, 16)

        # 5. Dono ko 256 dimensions mein convert karke return kiya
        return self.global_proj(cls), self.map_proj(fmap)     # (B, 256) aur (B, 256, 16, 16)


class ResNet18Encoder(nn.Module):
    """Ablation baseline (comparison ke liye): Agar DINOv2 ki jagah ResNet use karein."""

    def __init__(self, out_dim=256, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # ResNet ke convolutional layers ko ek sequential block mein rakha
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2, net.layer3, net.layer4)
        self.global_proj = nn.Linear(512, out_dim)
        self.map_proj = nn.Conv2d(512, out_dim, kernel_size=1)

    def forward(self, img):
        fmap = self.stem(img)                                  # Shape: (B, 512, 7, 7)
        # Global feature: Spatial dimensions (7x7) ka average liya (Global Average Pooling)
        return self.global_proj(fmap.mean((2, 3))), self.map_proj(fmap)


def build_encoder(cfg):
    """Config file ke mutabiq sahi encoder create karta hai (Factory function)."""
    name = cfg["name"]
    if name == "dinov2_s14":
        return DINOv2Encoder(cfg["out_dim"], cfg.get("pretrained", True),
                             cfg.get("freeze_blocks", 8), cfg.get("img_size", 224))
    if name == "resnet18":
        return ResNet18Encoder(cfg["out_dim"], cfg.get("pretrained", True))
    raise ValueError(f"Unknown encoder: {name}")


if __name__ == "__main__":
    # Test script: Check karne ke liye ke encoder sahi chal raha hai ya nahi
    enc = DINOv2Encoder()
    g, m = enc(torch.randn(2, 3, 224, 224))
    trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    total = sum(p.numel() for p in enc.parameters())
    print("global:", tuple(g.shape), "map:", tuple(m.shape), f"trainable {trainable/1e6:.1f}M / {total/1e6:.1f}M")

