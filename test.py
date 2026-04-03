# -*- coding: utf-8 -*-
"""
统一测试脚本 - 通过命令行参数选择数据集进行测试
用法:
    python test.py --dataset caltech101
    python test.py --dataset eurosat --alpha 0.4 --device cuda:0
    python test.py --dataset food101 --clip_model ViT-B/16 --checkpoint checkpoints/food101_1shot.pth
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import clip
from dino_loader import load_dinov2
from utils import (
    create_few_shot_loader_random,
    test_CLIP, test_DINO,
    evaluate_combined_models,
)
from dataset_loader import DatasetLoader, DATASET_CONFIGS


class TeaNet(nn.Module):
    def __init__(self, input_features, output_features, residual_weight=1.0):
        super(TeaNet, self).__init__()
        self.residual_weight = residual_weight
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_features, input_features * 8),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(input_features * 8, input_features),
            nn.ReLU(),
            nn.Dropout(0.6)
        )
        self.classifier = nn.Linear(input_features, output_features)

    def forward(self, x):
        features = self.feature_extractor(x)
        w = self.residual_weight
        residual_features = w * features + (1 - w) * x if w < 1.0 else features + x
        logits = self.classifier(residual_features)
        return logits


def parse_args():
    parser = argparse.ArgumentParser(description="统一测试脚本")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=list(DATASET_CONFIGS.keys()),
                        help="数据集名称")
    parser.add_argument("--shots", type=int, default=None,
                        help="每类样本数 (few-shot)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="CLIP 和 DINO 组合权重 (默认 0.5)")
    parser.add_argument("--device", type=str, default=None,
                        help="设备 (默认自动选择)")
    parser.add_argument("--clip_model", type=str, default="RN50",
                        help="CLIP 模型名称 (默认 RN50)")
    parser.add_argument("--dino_model", type=str, default="dinov2-large",
                        help="DINO 模型路径 (默认 dinov2-large)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="加载已保存的模型权重 (.pth)")
    parser.add_argument("--train_first", action="store_true",
                        help="先训练再测试 (不加载 checkpoint 时)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="训练轮数 (仅 --train_first 时有效)")
    parser.add_argument("--lr", type=float, default=0.0001,
                        help="学习率")
    parser.add_argument("--sweep_alpha", action="store_true",
                        help="遍历 alpha 从 0.0 到 1.0")
    return parser.parse_args()


def main():
    args = parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ========== 1. 加载数据集 ==========
    print(f"\n{'='*50}")
    print(f"加载数据集: {args.dataset}")
    print(f"{'='*50}")
    loader = DatasetLoader(args.dataset)
    result = loader.load()

    if args.dataset == "food101":
        (train_dataset, test_dataset), (train_targets, test_targets), labels, num_classes = result
    else:
        dataset, targets, labels, num_classes = result
        train_dataset = dataset
        train_targets = targets

    shots = args.shots or loader.get_num_samples_per_class()
    print(f"类别数: {num_classes}, Few-shot: {shots}")

    # ========== 2. 加载模型 ==========
    print(f"\n加载 CLIP 模型: {args.clip_model}")
    clip_model, clip_preprocess = clip.load(args.clip_model, device)
    clip_model.eval()

    print(f"加载 DINO 模型: {args.dino_model}")
    dino_model, processor = load_dinov2(args.dino_model)
    dino_model = dino_model.to(device)
    dino_model.eval()
    input_dim = dino_model.config.hidden_size

    clip_dim = 1024 if "RN50" in args.clip_model else 512

    # ========== 3. 创建 DataLoader ==========
    print("\n创建 few-shot DataLoader...")
    if args.dataset == "food101":
        # Food101: 用 train 训练, test 测试
        train_loader_clip, _, train_loader_dino, _ = \
            create_few_shot_loader_random(train_dataset, train_targets, clip_preprocess, shots, num_classes)
        _, test_loader_clip, _, test_loader_dino = \
            create_few_shot_loader_random(test_dataset, test_targets, clip_preprocess, shots, num_classes)
    else:
        train_loader_clip, test_loader_clip, train_loader_dino, test_loader_dino = \
            create_few_shot_loader_random(train_dataset, train_targets, clip_preprocess, shots, num_classes)

    # ========== 4. 创建/加载模型 ==========
    CLIP_teacher = TeaNet(input_features=clip_dim, output_features=num_classes).to(device)
    DINO_teacher = TeaNet(input_features=input_dim, output_features=num_classes).to(device)

    if args.checkpoint:
        print(f"\n加载 checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        CLIP_teacher.load_state_dict(ckpt["clip_teacher"])
        DINO_teacher.load_state_dict(ckpt["dino_teacher"])
    elif args.train_first:
        from utils import train_CLIP, train_DINO
        print(f"\n先训练模型 ({args.epochs} epochs)...")
        criterion = nn.CrossEntropyLoss()

        optimizer_clip = optim.Adam(CLIP_teacher.parameters(), lr=args.lr)
        train_CLIP(clip_model, CLIP_teacher, train_loader_clip, criterion,
                   optimizer_clip, labels, device, epochs=args.epochs)

        optimizer_dino = optim.Adam(DINO_teacher.parameters(), lr=args.lr)
        train_DINO(dino_model, DINO_teacher, train_loader_dino, criterion,
                   optimizer_dino, processor, device, epochs=args.epochs)
    else:
        print("\n警告: 未指定 --checkpoint 或 --train_first，将使用随机初始化的模型进行测试")

    # ========== 5. 测试 (只提取一次特征，复用) ==========
    from utils import extract_clip_features, extract_dino_features

    print(f"\n{'='*50}")
    print("预提取测试集特征 (只提取一次)")
    print(f"{'='*50}")
    clip_features, clip_labels = extract_clip_features(clip_model, test_loader_clip, device)
    dino_features, dino_labels = extract_dino_features(dino_model, test_loader_dino, processor, device)

    # --- CLIP 模型测试 ---
    CLIP_teacher.eval()
    with torch.no_grad():
        clip_logits = CLIP_teacher(clip_features)
        _, pred_clip = torch.max(clip_logits, 1)
    clip_acc = 100 * (pred_clip == clip_labels).sum().item() / clip_labels.size(0)
    print(f"\nCLIP Accuracy: {clip_acc:.2f}%")

    # --- DINO 模型测试 ---
    DINO_teacher.eval()
    with torch.no_grad():
        dino_logits = DINO_teacher(dino_features)
        _, pred_dino = torch.max(dino_logits, 1)
    dino_acc = 100 * (pred_dino == dino_labels).sum().item() / dino_labels.size(0)
    print(f"DINO Accuracy: {dino_acc:.2f}%")

    # --- 组合测试 (直接复用已有的 logits) ---
    if args.sweep_alpha:
        print("\n--- Alpha Sweep ---")
        for alpha in [i * 0.1 for i in range(11)]:
            combined = clip_logits * alpha + (1 - alpha) * dino_logits
            _, pred = torch.max(combined, 1)
            acc = 100 * (pred == clip_labels).sum().item() / clip_labels.size(0)
            print(f"  Alpha={alpha:.1f} -> Combined: {acc:.2f}%")
    else:
        combined = clip_logits * args.alpha + (1 - args.alpha) * dino_logits
        _, pred = torch.max(combined, 1)
        acc = 100 * (pred == clip_labels).sum().item() / clip_labels.size(0)
        print(f"Combined (alpha={args.alpha}): {acc:.2f}%")

    print(f"\n{'='*50}")
    print(f"测试完成: {args.dataset}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
