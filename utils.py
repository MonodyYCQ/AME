# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
import clip
from PIL import Image

def create_few_shot_loader_random(dataset, targets, clip_preprocess,
                                   num_samples_per_class, num_classes=10,
                                   batch_size=256, num_workers=4):
    train_indices = []
    for i in range(num_classes):
        idx = np.where(targets == i)[0]
        num_samples = min(len(idx), num_samples_per_class)
        selected_idx = np.random.choice(idx, num_samples, replace=False)
        train_indices.extend(selected_idx)

    train_subset = Subset(dataset, train_indices)
    all_indices = set(range(len(dataset)))
    test_indices = list(all_indices - set(train_indices))
    test_subset = Subset(dataset, test_indices)

    normal_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor()
    ])

    class TransformedDataset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __getitem__(self, index):
            img, label = self.subset[index]
            if not isinstance(img, Image.Image):
                img = transforms.ToPILImage()(img)
            img = self.transform(img)
            return img, label

        def __len__(self):
            return len(self.subset)

    g = torch.Generator()
    g.manual_seed(0)
    shuffled_test = torch.randperm(len(test_indices), generator=g).tolist()
    test_subset_shuffled = Subset(test_subset, shuffled_test)
    shuffled_train = torch.randperm(len(train_indices), generator=g).tolist()
    train_subset_shuffled = Subset(train_subset, shuffled_train)

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers,
                         pin_memory=True, persistent_workers=num_workers > 0)

    train_loader_clip = DataLoader(
        TransformedDataset(train_subset_shuffled, clip_preprocess),
        shuffle=False, **loader_kwargs)
    train_loader_normal = DataLoader(
        TransformedDataset(train_subset_shuffled, normal_transform),
        shuffle=False, **loader_kwargs)
    test_loader_clip = DataLoader(
        TransformedDataset(test_subset_shuffled, clip_preprocess),
        shuffle=False, **loader_kwargs)
    test_loader_normal = DataLoader(
        TransformedDataset(test_subset_shuffled, normal_transform),
        shuffle=False, **loader_kwargs)

    return train_loader_clip, test_loader_clip, train_loader_normal, test_loader_normal

@torch.no_grad()
def extract_clip_features(clip_model, dataloader, device):
    clip_model.eval()
    all_features, all_labels = [], []
    for images, labels in tqdm(dataloader, desc="提取 CLIP 特征"):
        images = images.to(device, non_blocking=True)
        features = clip_model.encode_image(images).float()
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features)
        all_labels.append(labels.to(device, non_blocking=True))
    return torch.cat(all_features), torch.cat(all_labels)

@torch.no_grad()
def extract_clip_text_features(clip_model, labels_list, device):
    clip_model.eval()
    text_prompts = [f"a photo of a {name}" for name in labels_list]
    tokens = clip.tokenize(text_prompts).to(device)
    text_features = clip_model.encode_text(tokens).float()
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

@torch.no_grad()
def extract_dino_features(dino_model, dataloader, processor, device):
    dino_model.eval()
    all_features, all_labels = [], []
    for images, labels in tqdm(dataloader, desc="提取 DINO 特征"):
        images = processor(images=images, return_tensors="pt",
                           do_rescale=False).pixel_values.to(device, non_blocking=True)
        features = dino_model(images).last_hidden_state[:, 0, :]
        all_features.append(features)
        all_labels.append(labels.to(device, non_blocking=True))
    return torch.cat(all_features), torch.cat(all_labels)

def make_cached_loader(features, labels, batch_size=512, shuffle=True):

    dataset = TensorDataset(features, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def train_CLIP(clip_model, model, train_loader, criterion, optimizer,
               class_names, device, epochs=200):

    print("  预提取 CLIP 图像特征...")
    img_features, img_labels = extract_clip_features(clip_model, train_loader, device)
    print("  预提取 CLIP 文本特征...")
    text_features = extract_clip_text_features(clip_model, class_names, device)

    # 为每个样本查找对应的文本特征
    text_feats_expanded = text_features[img_labels]  # (N, dim)

    # 合并图像特征和文本特征用于训练
    all_features = torch.cat([img_features, text_feats_expanded], dim=0)
    all_labels = torch.cat([img_labels, img_labels], dim=0)

    cached_loader = make_cached_loader(all_features, all_labels, batch_size=1024, shuffle=True)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labels in cached_loader:
            optimizer.zero_grad()
            outputs = model(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(cached_loader):.4f}")

def train_DINO(dino_model, fc_model, train_loader, criterion, optimizer,
               processor, device, epochs=5):

    print("  预提取 DINO 特征...")
    features, labels = extract_dino_features(dino_model, train_loader, processor, device)
    cached_loader = make_cached_loader(features, labels, batch_size=1024, shuffle=True)

    fc_model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labs in cached_loader:
            optimizer.zero_grad()
            outputs = fc_model(feats)
            loss = criterion(outputs, labs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(cached_loader):.4f}")

def test_CLIP(model, test_loader, clip_model, device):

    features, labels = extract_clip_features(clip_model, test_loader, device)
    model.eval()
    with torch.no_grad():
        outputs = model(features)
        _, predicted = torch.max(outputs, 1)
        accuracy = 100 * (predicted == labels).sum().item() / labels.size(0)
    return accuracy

def test_DINO(dino_model, fc_model, test_loader, criterion, device, processor):

    features, labels = extract_dino_features(dino_model, test_loader, processor, device)
    fc_model.eval()
    with torch.no_grad():
        outputs = fc_model(features)
        loss = criterion(outputs, labels).item()
        _, predicted = torch.max(outputs, 1)
        accuracy = 100 * (predicted == labels).sum().item() / labels.size(0)
    print(f"Test Loss: {loss:.4f}, Accuracy: {accuracy:.2f}%")
    return loss, accuracy

def evaluate_combined_models(clip_model, clip_fc_model, dino_model, dino_fc_model,
                              test_loader_clip, test_loader_normal, device, alpha, processor):

    # 预提取
    clip_features, clip_labels = extract_clip_features(clip_model, test_loader_clip, device)
    dino_features, dino_labels = extract_dino_features(dino_model, test_loader_normal, processor, device)

    assert torch.equal(clip_labels, dino_labels), "CLIP 和 DINO 标签不一致！"

    clip_fc_model.eval()
    dino_fc_model.eval()
    with torch.no_grad():
        clip_logits = clip_fc_model(clip_features)
        dino_logits = dino_fc_model(dino_features)

        _, pred_clip = torch.max(clip_logits, 1)
        _, pred_dino = torch.max(dino_logits, 1)

        combined_logits = clip_logits * alpha + (1 - alpha) * dino_logits
        _, pred_combined = torch.max(combined_logits, 1)

    total = clip_labels.size(0)
    acc_clip = 100 * (pred_clip == clip_labels).sum().item() / total
    acc_dino = 100 * (pred_dino == dino_labels).sum().item() / total
    acc_combined = 100 * (pred_combined == clip_labels).sum().item() / total

    print(f"CLIP Model Accuracy: {acc_clip:.2f}%")
    print(f"DINO Model Accuracy: {acc_dino:.2f}%")
    print(f"Combined Model Accuracy: {acc_combined:.2f}%")

    return {"accuracy_clip": acc_clip, "accuracy_dino": acc_dino,
            "accuracy_combined": acc_combined}

def distillation_loss(student_logits, teacher_logits, labels, T, alpha):
    soft_teacher_probs = torch.softmax(teacher_logits / T, dim=1)
    soft_student_probs = torch.log_softmax(student_logits / T, dim=1)
    loss_kl = nn.KLDivLoss(reduction='batchmean')(soft_student_probs, soft_teacher_probs) * (T ** 2)
    loss_ce = nn.CrossEntropyLoss()(student_logits, labels)
    return alpha * loss_ce + (1 - alpha) * loss_kl

def train_student_CLIP(student_model, teacher_model, cached_feats, cached_labels,
                        T, alpha, optimizer, device, epochs=200):

    teacher_model.eval()
    with torch.no_grad():
        teacher_logits = teacher_model(cached_feats)

    cached_ds = TensorDataset(cached_feats, cached_labels, teacher_logits)
    cached_loader = DataLoader(cached_ds, batch_size=1024, shuffle=True)

    student_model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labels, t_logits in cached_loader:
            optimizer.zero_grad()
            s_logits = student_model(feats)
            loss = distillation_loss(s_logits, t_logits, labels, T, alpha)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(cached_loader):.4f}")

def train_student_DINO(student_model, teacher_model, cached_feats, cached_labels,
                        T, alpha, optimizer, device, epochs=200):

    teacher_model.eval()
    with torch.no_grad():
        teacher_logits = teacher_model(cached_feats)

    cached_ds = TensorDataset(cached_feats, cached_labels, teacher_logits)
    cached_loader = DataLoader(cached_ds, batch_size=1024, shuffle=True)

    student_model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labs, t_logits in cached_loader:
            optimizer.zero_grad()
            s_logits = student_model(feats)
            loss = distillation_loss(s_logits, t_logits, labs, T, alpha)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(cached_loader):.4f}")

def train_CLIP_com(clip_model, model, train_loader, criterion, optimizer,
                    class_names, device, epochs=200):

    print("  预提取 CLIP 图像特征...")
    img_features, img_labels = extract_clip_features(clip_model, train_loader, device)
    print("  预提取 CLIP 文本特征...")
    text_features = extract_clip_text_features(clip_model, class_names, device)
    text_feats_expanded = text_features[img_labels]

    all_features = torch.cat([img_features, text_feats_expanded], dim=0)
    all_labels = torch.cat([img_labels, img_labels], dim=0)
    cached_loader = make_cached_loader(all_features, all_labels, batch_size=1024, shuffle=True)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labels in cached_loader:
            optimizer.zero_grad()
            outputs = model(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / len(cached_loader):.4f}")

def train_joint(clip_model, clip_head, dino_model, dino_head,
                train_loader_clip, train_loader_dino,
                class_names, processor, device,
                lr=1e-4, epochs=150):
    """
    两个分类头同时训练 (不学 alpha，alpha 在蒸馏后确定)。
    返回缓存的特征供蒸馏复用。
    """
    # 预提取所有特征
    print("  预提取 CLIP 图像特征...")
    clip_img_feats, clip_labels = extract_clip_features(clip_model, train_loader_clip, device)
    print("  预提取 CLIP 文本特征...")
    text_feats = extract_clip_text_features(clip_model, class_names, device)
    text_expanded = text_feats[clip_labels]

    clip_all_feats = torch.cat([clip_img_feats, text_expanded], dim=0)
    clip_all_labels = torch.cat([clip_labels, clip_labels], dim=0)

    print("  预提取 DINO 特征...")
    dino_feats, dino_labels = extract_dino_features(dino_model, train_loader_dino, processor, device)
    assert torch.equal(clip_labels, dino_labels), "CLIP 和 DINO 标签不一致！"

    optimizer = optim.Adam(
        list(clip_head.parameters()) + list(dino_head.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    joint_ds = TensorDataset(clip_img_feats, dino_feats, clip_labels)
    joint_loader = DataLoader(joint_ds, batch_size=1024, shuffle=True)
    text_ds = TensorDataset(text_expanded, clip_labels)
    text_loader = DataLoader(text_ds, batch_size=1024, shuffle=True)

    clip_head.train(); dino_head.train()
    for epoch in range(epochs):
        running_loss = 0.0; n = 0
        for clip_f, dino_f, labs in joint_loader:
            optimizer.zero_grad()
            loss_clip = criterion(clip_head(clip_f), labs)
            loss_dino = criterion(dino_head(dino_f), labs)
            loss = loss_clip + loss_dino
            loss.backward(); optimizer.step()
            running_loss += loss.item(); n += 1
        for text_f, labs in text_loader:
            optimizer.zero_grad()
            loss = criterion(clip_head(text_f), labs)
            loss.backward(); optimizer.step()
            running_loss += loss.item(); n += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {running_loss / n:.4f}")

    print("  联合训练完成!")
    return {
        "clip_img_feats": clip_img_feats,
        "clip_all_feats": clip_all_feats,
        "clip_all_labels": clip_all_labels,
        "clip_labels": clip_labels,
        "dino_feats": dino_feats,
        "dino_labels": dino_labels,
    }

@torch.no_grad()
def calibrate_alpha(clip_head, dino_head, clip_feats, dino_feats, labels):
    """
    在训练集上遍历 alpha，找到 CLIP head + DINO head 组合准确率最高的 alpha。
    """
    clip_head.eval(); dino_head.eval()
    clip_logits = clip_head(clip_feats)
    dino_logits = dino_head(dino_feats)

    best_alpha, best_acc = 0.5, 0.0
    for a in [i * 0.05 for i in range(21)]:  # 0.00, 0.05, ..., 1.00
        combined = a * clip_logits + (1 - a) * dino_logits
        acc = (combined.argmax(1) == labels).float().mean().item()
        if acc > best_acc:
            best_acc = acc; best_alpha = a

    print(f"  Alpha 校准完成: α = {best_alpha:.2f} (train acc = {best_acc*100:.1f}%)")
    return best_alpha
