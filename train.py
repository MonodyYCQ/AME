# -*- coding: utf-8 -*-
"""
AME train + test script.
L_final = L_clip (cross-modal CE) + L_dino (KD from teacher to student)
All heads jointly optimized in a single backward pass.
Usage: python train.py --dataset caltech101 [--alpha 0.4] [--sweep_alpha] [--no_distill]
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import clip
from torch.utils.data import DataLoader, TensorDataset
from dino_loader import load_dinov2
from utils import (
    create_few_shot_loader_random, distillation_loss,
    extract_clip_features, extract_clip_text_features, extract_dino_features,
)
from dataset_loader import DatasetLoader, DATASET_CONFIGS


class TeaNet(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Linear(in_dim, in_dim * 8), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(in_dim * 8, in_dim), nn.ReLU(), nn.Dropout(0.6))
        self.cl = nn.Linear(in_dim, num_classes)
    def forward(self, x): return self.cl(self.fe(x) + x)


class StudentNet(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Linear(in_dim, in_dim * 4), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(in_dim * 4, in_dim), nn.ReLU())
        self.cl = nn.Linear(in_dim, num_classes)
    def forward(self, x): return self.cl(self.fe(x) + x)


def _init_classifier_with_prototypes(model, features, labels, num_classes):
    with torch.no_grad():
        prototypes = torch.zeros(num_classes, features.shape[1], device=features.device)
        for c in range(num_classes):
            mask = labels == c
            if mask.sum() > 0:
                prototypes[c] = features[mask].mean(dim=0)
        norms = prototypes.norm(dim=1, keepdim=True).clamp(min=1e-6)
        model.cl.weight.copy_(prototypes / norms)
        model.cl.bias.zero_()


def parse_args():
    p = argparse.ArgumentParser(description="AME train + test")
    p.add_argument("--dataset", type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--shots", type=int, default=None)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--alpha", type=float, default=0.6, help="CLIP weight for test combination")
    p.add_argument("--sweep_alpha", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--clip_model", type=str, default="RN50")
    p.add_argument("--dino_model", type=str, default="dinov2-large")
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--distill_T", type=float, default=5.0)
    p.add_argument("--kd_weight", type=float, default=0.5, help="weight of KD loss in L_final")
    p.add_argument("--no_distill", action="store_true", help="skip KD, train DINO head with CE only")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Dataset
    loader = DatasetLoader(args.dataset)
    result = loader.load()
    if args.dataset == "food101":
        (train_ds, _), (train_tgt, _), labels, nc = result
    else:
        train_ds, train_tgt, labels, nc = result
    shots = args.shots or loader.get_num_samples_per_class()
    print(f"Dataset: {args.dataset}, classes: {nc}, shots: {shots}")

    # 2. Backbone
    clip_model, clip_pp = clip.load(args.clip_model, device); clip_model.eval()
    dino_model, proc = load_dinov2(args.dino_model)
    dino_model = dino_model.to(device); dino_model.eval()
    dino_dim = dino_model.config.hidden_size
    clip_dim = 1024 if "RN50" in args.clip_model else 512

    # 3. DataLoader
    train_lc, test_lc, train_ld, test_ld = \
        create_few_shot_loader_random(train_ds, train_tgt, clip_pp, shots, nc)

    # 4. Extract all features once
    print(f"\n{'='*50}\nExtracting features\n{'='*50}")
    tr_cf, tr_cl = extract_clip_features(clip_model, train_lc, device)
    tr_ct = extract_clip_text_features(clip_model, labels, device)
    tr_df, tr_dl = extract_dino_features(dino_model, train_ld, proc, device)
    te_cf, te_cl = extract_clip_features(clip_model, test_lc, device)
    te_df, te_dl = extract_dino_features(dino_model, test_ld, proc, device)

    # 5. Pre-train DINO teacher (needed to provide soft targets for KD)
    print(f"\n{'='*50}\nPre-train DINO Teacher\n{'='*50}")
    DINO_teacher = TeaNet(dino_dim, nc).to(device)
    _init_classifier_with_prototypes(DINO_teacher, tr_df, tr_dl, nc)
    criterion = nn.CrossEntropyLoss()
    opt_pre = optim.Adam(DINO_teacher.parameters(), lr=args.lr)
    pre_loader = DataLoader(TensorDataset(tr_df, tr_dl), batch_size=1024, shuffle=True)
    DINO_teacher.train()
    for ep in range(args.epochs):
        rl = 0.0
        for f, l in pre_loader:
            opt_pre.zero_grad(); loss = criterion(DINO_teacher(f), l)
            loss.backward(); opt_pre.step(); rl += loss.item()
        if (ep+1) % 10 == 0 or ep == 0:
            print(f"  Epoch [{ep+1}/{args.epochs}], Loss: {rl/len(pre_loader):.4f}")
    DINO_teacher.eval()
    for p in DINO_teacher.parameters():
        p.requires_grad_(False)

    # 6. Joint training: L_final = L_clip_ce + λ * L_dino_kd
    #    CLIP head (TeaNet) + DINO student (StudentNet) optimized together
    print(f"\n{'='*50}")
    if args.no_distill:
        print("Joint training: L_final = L_clip_ce + L_dino_ce")
    else:
        print(f"Joint training: L_final = L_clip_ce + {args.kd_weight} * L_dino_kd (T={args.distill_T})")
    print(f"{'='*50}")

    CLIP_head = TeaNet(clip_dim, nc).to(device)
    text_exp = tr_ct[tr_cl]
    clip_all = torch.cat([tr_cf, text_exp], dim=0)
    clip_all_labels = torch.cat([tr_cl, tr_cl], dim=0)
    _init_classifier_with_prototypes(CLIP_head, clip_all, clip_all_labels, nc)

    if args.no_distill:
        DINO_student = TeaNet(dino_dim, nc).to(device)
    else:
        DINO_student = StudentNet(dino_dim, nc).to(device)
    _init_classifier_with_prototypes(DINO_student, tr_df, tr_dl, nc)

    print(f"  CLIP head:    {sum(p.numel() for p in CLIP_head.parameters())} params")
    print(f"  DINO student: {sum(p.numel() for p in DINO_student.parameters())} params")

    all_params = list(CLIP_head.parameters()) + list(DINO_student.parameters())
    optimizer = optim.Adam(all_params, lr=args.lr)

    # Build joint DataLoader: clip_img_feat, clip_text_feat, dino_feat, label
    joint_ds = TensorDataset(tr_cf, text_exp, tr_df, tr_cl)
    joint_loader = DataLoader(joint_ds, batch_size=1024, shuffle=True)

    # Pre-compute teacher logits for KD (frozen, no grad)
    with torch.no_grad():
        teacher_logits_all = DINO_teacher(tr_df)

    CLIP_head.train(); DINO_student.train()
    for ep in range(args.epochs):
        rl_clip, rl_dino, n = 0.0, 0.0, 0
        for batch_idx, (cf_img, cf_txt, df, labs) in enumerate(joint_loader):
            optimizer.zero_grad()

            # L_clip: cross-modal CE (image features + text features)
            clip_logits_img = CLIP_head(cf_img)
            clip_logits_txt = CLIP_head(cf_txt)
            L_clip = 0.5 * criterion(clip_logits_img, labs) + 0.5 * criterion(clip_logits_txt, labs)

            # L_dino: KD loss (student learns from frozen teacher) or plain CE
            dino_student_logits = DINO_student(df)
            if args.no_distill:
                L_dino = criterion(dino_student_logits, labs)
            else:
                # Get teacher logits for this batch
                start = batch_idx * 1024
                end = min(start + len(labs), len(teacher_logits_all))
                t_logits = teacher_logits_all[start:end]
                L_dino = distillation_loss(dino_student_logits, t_logits, labs,
                                           T=args.distill_T, alpha=args.kd_weight)

            # L_final: joint loss, single backward pass
            L_final = L_clip + L_dino
            L_final.backward()
            optimizer.step()

            rl_clip += L_clip.item(); rl_dino += L_dino.item(); n += 1

        if (ep+1) % 10 == 0 or ep == 0:
            print(f"  Epoch [{ep+1}/{args.epochs}], L_clip: {rl_clip/n:.4f}, "
                  f"L_dino: {rl_dino/n:.4f}, L_final: {(rl_clip+rl_dino)/n:.4f}")

    # 7. Save
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"{args.dataset}_{shots}shot.pth")
    torch.save({
        "clip_teacher": CLIP_head.state_dict(),
        "dino_teacher": DINO_teacher.state_dict(),
        "dino_student": DINO_student.state_dict(),
        "config": {
            "dataset": args.dataset, "num_classes": nc,
            "clip_dim": clip_dim, "dino_dim": dino_dim,
            "shots": shots, "clip_model": args.clip_model,
            "distilled": not args.no_distill,
        }
    }, save_path)
    print(f"\nSaved: {save_path}")

    # 8. Test
    print(f"\n{'='*50}\nTest\n{'='*50}")
    CLIP_head.eval(); DINO_student.eval()
    with torch.no_grad():
        clip_logits = CLIP_head(te_cf)
        dino_logits = DINO_student(te_df)
        clip_acc = 100 * (clip_logits.argmax(1) == te_cl).float().mean().item()
        dino_acc = 100 * (dino_logits.argmax(1) == te_dl).float().mean().item()

    print(f"  CLIP Accuracy: {clip_acc:.2f}%")
    print(f"  DINO Accuracy: {dino_acc:.2f}%")

    if args.sweep_alpha:
        print("\n  Alpha Sweep:")
        for a in [i * 0.1 for i in range(11)]:
            combined = a * clip_logits + (1 - a) * dino_logits
            acc = 100 * (combined.argmax(1) == te_cl).float().mean().item()
            print(f"    α={a:.1f} -> {acc:.2f}%")
    else:
        a = args.alpha
        combined = a * clip_logits + (1 - a) * dino_logits
        acc = 100 * (combined.argmax(1) == te_cl).float().mean().item()
        print(f"  Combined (α={a}): {acc:.2f}%")

    print(f"{'='*50}")


if __name__ == "__main__":
    main()
