"""The custom Faster R-CNN, copied from FasterRCNN_Project.ipynb. Only the parts needed for inference are kept."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import (
    FrozenBatchNorm2d,
    MultiScaleRoIAlign,
    nms,
    batched_nms,
    remove_small_boxes,
    clip_boxes_to_image
)

# ============================================================
# 1. RESNET-50 BACKBONE
# ============================================================

class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True, freeze_early_layers=True):
        super().__init__()

        weights = (
            ResNet50_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        net = resnet50(
            weights=weights,
            norm_layer=FrozenBatchNorm2d
        )

        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool
        )
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        if freeze_early_layers:
            for module in (self.stem, self.layer1):
                for p in module.parameters():
                    p.requires_grad_(False)

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


# ============================================================
# 2. CUSTOM FEATURE PYRAMID NETWORK
# ============================================================

class FeaturePyramidNetwork(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()

        channels = [256, 512, 1024, 2048]

        self.inner_blocks = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1)
            for c in channels
        ])

        self.layer_blocks = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in channels
        ])

    def forward(self, features):
        inner = self.inner_blocks[-1](features[-1])
        results = [self.layer_blocks[-1](inner)]

        for i in range(2, -1, -1):
            lateral = self.inner_blocks[i](features[i])
            inner = lateral + F.interpolate(
                inner, size=lateral.shape[-2:], mode="nearest"
            )
            results.insert(0, self.layer_blocks[i](inner))

        results.append(
            F.max_pool2d(results[-1], kernel_size=1, stride=2)
        )

        return {
            f"p{i+2}": feature
            for i, feature in enumerate(results)
        }


# ============================================================
# 3. BOUNDING BOX UTILITIES
# ============================================================


def decode_boxes(deltas, anchors):
    aw = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-6)
    ah = (anchors[:, 3] - anchors[:, 1]).clamp(min=1e-6)

    ax = anchors[:, 0] + aw / 2
    ay = anchors[:, 1] + ah / 2

    dx, dy, dw, dh = deltas.unbind(dim=1)

    # Prevent exponential overflow
    dw = dw.clamp(max=math.log(1000 / 16))
    dh = dh.clamp(max=math.log(1000 / 16))

    px = dx * aw + ax
    py = dy * ah + ay
    pw = torch.exp(dw) * aw
    ph = torch.exp(dh) * ah

    return torch.stack([
        px - pw / 2,
        py - ph / 2,
        px + pw / 2,
        py + ph / 2
    ], dim=1)


# ============================================================
# 4. CUSTOM MULTI-LEVEL ANCHOR GENERATOR
# ============================================================

class AnchorGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = [32, 64, 128, 256, 512]
        self.ratios = [0.5, 1.0, 2.0]
        self.strides = [4, 8, 16, 32, 64]

    def forward(self, features):
        anchors_all = []

        for feature, size, stride in zip(
            features, self.sizes, self.strides
        ):
            h, w = feature.shape[-2:]
            device = feature.device

            base = []
            for ratio in self.ratios:
                bw = size * math.sqrt(ratio)
                bh = size / math.sqrt(ratio)
                base.append([
                    -bw / 2, -bh / 2,
                    bw / 2, bh / 2
                ])

            base = torch.tensor(
                base, device=device, dtype=torch.float32
            )

            yy, xx = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij"
            )

            cx = (xx.flatten() + 0.5) * stride
            cy = (yy.flatten() + 0.5) * stride

            shifts = torch.stack(
                [cx, cy, cx, cy], dim=1
            )

            anchors = (
                shifts[:, None, :] + base[None, :, :]
            ).reshape(-1, 4)

            anchors_all.append(anchors)

        return torch.cat(anchors_all, dim=0)


# ============================================================
# 5. CUSTOM RPN HEAD
# ============================================================

class RPNHead(nn.Module):
    def __init__(self, channels=256, num_anchors=3):
        super().__init__()

        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.cls = nn.Conv2d(channels, num_anchors, 1)
        self.box = nn.Conv2d(channels, num_anchors * 4, 1)

        for layer in (self.conv, self.cls, self.box):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.constant_(layer.bias, 0)

    def forward(self, features):
        logits, deltas = [], []

        for f in features:
            x = F.relu(self.conv(f))
            logits.append(self.cls(x))
            deltas.append(self.box(x))

        batch_size = features[0].shape[0]

        logits = torch.cat([
            x.permute(0, 2, 3, 1).reshape(batch_size, -1)
            for x in logits
        ], dim=1)

        deltas = torch.cat([
            x.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
            for x in deltas
        ], dim=1)

        return logits, deltas


# ============================================================
# 6. CUSTOM TWO-STAGE ROI HEAD
# ============================================================

class MultiLevelRoIHead(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.num_classes = num_classes

        # Uses P2-P5 according to proposal size
        self.pool = MultiScaleRoIAlign(
            featmap_names=["p2", "p3", "p4", "p5"],
            output_size=7,
            sampling_ratio=2
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True)
        )

        self.cls_score = nn.Linear(1024, num_classes)
        self.bbox_pred = nn.Linear(1024, num_classes * 4)

    def forward(self, features, proposals, image_size):
        pooled = self.pool(
            features,
            proposals,
            [image_size] * len(proposals)
        )

        x = self.fc(pooled)
        return self.cls_score(x), self.bbox_pred(x)


# ============================================================
# 7. COMPLETE CUSTOM FASTER R-CNN
# ============================================================

class FasterRCNN(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, score_threshold=0.001):
        super().__init__()

        self.num_classes = num_classes
        self.backbone = ResNet50Backbone(pretrained=pretrained)
        self.score_threshold = score_threshold
        self.fpn = FeaturePyramidNetwork()
        self.anchor_generator = AnchorGenerator()
        self.rpn_head = RPNHead()
        self.roi_head = MultiLevelRoIHead(num_classes)

    def generate_proposals(
        self, logits, deltas, anchors, image_size
    ):
        h, w = image_size
        proposals = []

        # Proposal selection does not backpropagate
        # through NMS or box coordinates.
        with torch.no_grad():
            for scores_i, deltas_i in zip(logits, deltas):
                scores = scores_i.sigmoid()

                # Pre-NMS filtering limits memory and runtime
                topk = min(
                    2000 if self.training else 1000,
                    scores.numel()
                )
                indices = scores.topk(topk).indices

                boxes = decode_boxes(
                    deltas_i[indices], anchors[indices]
                )
                scores = scores[indices]

                boxes = clip_boxes_to_image(boxes, (h, w))

                valid = (
                    torch.isfinite(boxes).all(dim=1)
                    & torch.isfinite(scores)
                )
                boxes = boxes[valid]
                scores = scores[valid]

                keep = remove_small_boxes(boxes, min_size=1)
                boxes = boxes[keep]
                scores = scores[keep]

                keep = nms(boxes, scores, 0.7)
                keep = keep[:(
                    512 if self.training else 300
                )]

                proposals.append(boxes[keep])

        return proposals

    def forward(self, images):
        if images.ndim != 4 or images.shape[1:] != (3, 640, 640):
            raise ValueError('Expected [B, 3, 640, 640] RGB images in [0, 1]')
        _, _, h, w = images.shape
        image_size = (h, w)

        features = self.fpn(self.backbone(images))
        feature_list = [
            features[f"p{i}"] for i in range(2, 7)
        ]

        anchors = self.anchor_generator(feature_list)
        rpn_logits, rpn_deltas = self.rpn_head(feature_list)

        proposals = self.generate_proposals(
            rpn_logits, rpn_deltas, anchors, image_size
        )

        # ====================================================
        # INFERENCE
        # ====================================================

        detections = []

        if sum(len(p) for p in proposals) == 0:
            for _ in proposals:
                detections.append({
                    "boxes": images.new_zeros((0, 4)),
                    "scores": images.new_zeros((0,)),
                    "labels": torch.zeros(
                        0, dtype=torch.long, device=images.device
                    )
                })
            return detections

        cls_scores, bbox_deltas = self.roi_head(
            features, proposals, image_size
        )

        probabilities = F.softmax(cls_scores, dim=1)
        deltas = bbox_deltas.reshape(
            -1, self.num_classes, 4
        )

        offset = 0

        for props in proposals:
            count = len(props)

            probs = probabilities[offset:offset + count]
            changes = deltas[offset:offset + count]

            offset += count

            all_boxes = []
            all_scores = []
            all_labels = []

            for class_id in range(1, self.num_classes):
                scores = probs[:, class_id]
                keep = scores > self.score_threshold

                if not keep.any():
                    continue

                boxes = decode_boxes(
                    changes[keep, class_id],
                    props[keep]
                )

                boxes = clip_boxes_to_image(
                    boxes, image_size
                )
                scores = scores[keep]

                valid = (
                    torch.isfinite(boxes).all(dim=1)
                    & torch.isfinite(scores)
                )

                boxes = boxes[valid]
                scores = scores[valid]

                valid_size = remove_small_boxes(boxes, 1)
                boxes = boxes[valid_size]
                scores = scores[valid_size]

                if len(boxes) == 0:
                    continue

                all_boxes.append(boxes)
                all_scores.append(scores)
                all_labels.append(
                    torch.full(
                        (len(boxes),),
                        class_id,
                        dtype=torch.long,
                        device=boxes.device
                    )
                )

            if all_boxes:
                boxes = torch.cat(all_boxes)
                scores = torch.cat(all_scores)
                labels = torch.cat(all_labels)

                keep = batched_nms(
                    boxes, scores, labels, 0.5
                )[:100]

                boxes = boxes[keep]
                scores = scores[keep]
                labels = labels[keep]
            else:
                boxes = images.new_zeros((0, 4))
                scores = images.new_zeros((0,))
                labels = torch.zeros(
                    0, dtype=torch.long, device=images.device
                )

            detections.append({
                "boxes": boxes,
                "scores": scores,
                "labels": labels
            })

        return detections
