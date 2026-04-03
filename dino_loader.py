# -*- coding: utf-8 -*-
"""Pure PyTorch DINOv2 loader — no transformers dependency."""

import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image


class DinoV2Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config["hidden_size"]))
        self.patch_embeddings = nn.Conv2d(
            config["num_channels"], config["hidden_size"],
            kernel_size=config["patch_size"], stride=config["patch_size"]
        )
        num_patches = (config["image_size"] // config["patch_size"]) ** 2
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, num_patches + 1, config["hidden_size"])
        )
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x):
        B = x.shape[0]
        patch_embeds = self.patch_embeddings(x)  # (B, hidden, H', W')
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (B, num_patches, hidden)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        embeddings = torch.cat([cls_tokens, patch_embeds], dim=1)
        embeddings = embeddings + self._interpolate_pos(embeddings)
        return self.dropout(embeddings)

    def _interpolate_pos(self, embeddings):
        num_tokens = embeddings.shape[1]
        if num_tokens == self.position_embeddings.shape[1]:
            return self.position_embeddings
        # 插值位置编码以适配不同分辨率
        cls_pos = self.position_embeddings[:, :1]
        patch_pos = self.position_embeddings[:, 1:]
        dim = patch_pos.shape[-1]
        old_size = int(math.sqrt(patch_pos.shape[1]))
        new_size = int(math.sqrt(num_tokens - 1))
        patch_pos = patch_pos.reshape(1, old_size, old_size, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(new_size, new_size),
                                  mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat([cls_pos, patch_pos], dim=1)


class DinoV2Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config["num_attention_heads"]
        self.head_dim = config["hidden_size"] // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Linear(config["hidden_size"], config["hidden_size"],
                               bias=config.get("qkv_bias", True))
        self.key = nn.Linear(config["hidden_size"], config["hidden_size"],
                             bias=config.get("qkv_bias", True))
        self.value = nn.Linear(config["hidden_size"], config["hidden_size"],
                               bias=config.get("qkv_bias", True))
        self.dropout = nn.Dropout(config["attention_probs_dropout_prob"])

    def forward(self, x):
        B, N, C = x.shape
        q = self.query(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.key(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.value(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return out


class DinoV2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = int(config["hidden_size"] * config["mlp_ratio"])
        self.fc1 = nn.Linear(config["hidden_size"], hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, config["hidden_size"])
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class DinoV2Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.attention = DinoV2Attention(config)
        self.output_dense = nn.Linear(config["hidden_size"], config["hidden_size"])
        self.norm2 = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.mlp = DinoV2MLP(config)
        ls_val = config.get("layerscale_value", 1.0)
        self.lambda1 = nn.Parameter(torch.ones(config["hidden_size"]) * ls_val)
        self.lambda2 = nn.Parameter(torch.ones(config["hidden_size"]) * ls_val)

    def forward(self, x):
        attn_out = self.output_dense(self.attention(self.norm1(x)))
        x = x + self.lambda1 * attn_out
        mlp_out = self.mlp(self.norm2(x))
        x = x + self.lambda2 * mlp_out
        return x


class DinoV2Output:
    """模拟 transformers 的输出格式"""
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class DinoV2Model(nn.Module):
    """纯 torch 实现的 DINOv2 ViT 模型，兼容 transformers 接口"""

    def __init__(self, config):
        super().__init__()
        self.config = type('Config', (), {'hidden_size': config["hidden_size"]})()
        self.embeddings = DinoV2Embeddings(config)
        self.encoder_layers = nn.ModuleList(
            [DinoV2Layer(config) for _ in range(config["num_hidden_layers"])]
        )
        self.layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, pixel_values=None, **kwargs):
        x = pixel_values if pixel_values is not None else kwargs.get("x")
        x = self.embeddings(x)
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.layernorm(x)
        return DinoV2Output(last_hidden_state=x)


class DinoV2Processor:
    """
    模拟 transformers AutoImageProcessor 的接口。
    用法与原来一致: processor(images=tensor, return_tensors="pt", do_rescale=False)
    """

    def __init__(self, image_mean, image_std, size=224):
        self.image_mean = image_mean
        self.image_std = image_std
        self.size = size
        self.normalize = transforms.Normalize(mean=image_mean, std=image_std)

    def __call__(self, images, return_tensors="pt", do_rescale=True, **kwargs):
        """
        处理图像输入。
        images: 可以是 Tensor (B,C,H,W) 或 PIL Image 列表
        do_rescale: 如果 images 已经是 [0,1] 的 tensor，设为 False
        """
        if isinstance(images, torch.Tensor):
            # 已经是 tensor，只做 normalize
            if do_rescale:
                images = images.float() / 255.0
            # Resize if needed
            if images.shape[-1] != self.size or images.shape[-2] != self.size:
                images = F.interpolate(images, size=(self.size, self.size),
                                       mode="bilinear", align_corners=False)
            # Normalize
            mean = torch.tensor(self.image_mean, device=images.device).view(1, 3, 1, 1)
            std = torch.tensor(self.image_std, device=images.device).view(1, 3, 1, 1)
            images = (images - mean) / std
            return type('ProcessorOutput', (), {'pixel_values': images})()
        else:
            # PIL Image 列表
            transform = transforms.Compose([
                transforms.Resize(self.size),
                transforms.CenterCrop(self.size),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.image_mean, std=self.image_std),
            ])
            tensors = torch.stack([transform(img) for img in images])
            return type('ProcessorOutput', (), {'pixel_values': tensors})()


def _map_state_dict(state_dict):
    """将本地保存的 state_dict key 映射到我们的模型结构"""
    new_sd = {}
    for k, v in state_dict.items():
        nk = k
        # 跳过 mask_token（推理不需要）
        if "mask_token" in nk:
            continue
        # embeddings.patch_embeddings.projection -> embeddings.patch_embeddings
        nk = nk.replace("embeddings.patch_embeddings.projection.", "embeddings.patch_embeddings.")
        # encoder.layer.X -> encoder_layers.X
        nk = nk.replace("encoder.layer.", "encoder_layers.")
        # attention.attention.query -> attention.query
        nk = nk.replace(".attention.attention.query.", ".attention.query.")
        nk = nk.replace(".attention.attention.key.", ".attention.key.")
        nk = nk.replace(".attention.attention.value.", ".attention.value.")
        # attention.output.dense -> output_dense
        nk = nk.replace(".attention.output.dense.", ".output_dense.")
        # layer_scale
        nk = nk.replace(".layer_scale1.lambda1", ".lambda1")
        nk = nk.replace(".layer_scale2.lambda1", ".lambda2")
        new_sd[nk] = v
    return new_sd


def load_dinov2(model_path):
    """
    加载本地 DINOv2 模型，返回 (model, processor)
    与 transformers 的 AutoModel / AutoImageProcessor 接口兼容
    """
    config_path = os.path.join(model_path, "config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    model = DinoV2Model(config)

    # 加载权重
    weights_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu")
    else:
        # safetensors
        from safetensors.torch import load_file
        state_dict = load_file(os.path.join(model_path, "model.safetensors"))

    mapped_sd = _map_state_dict(state_dict)

    # 加载，允许部分不匹配（打印警告）
    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)
    if missing:
        print(f"[DINOv2] Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[DINOv2] Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    # 加载 processor 配置
    proc_path = os.path.join(model_path, "preprocessor_config.json")
    with open(proc_path, "r") as f:
        proc_config = json.load(f)

    processor = DinoV2Processor(
        image_mean=proc_config["image_mean"],
        image_std=proc_config["image_std"],
        size=proc_config["crop_size"]["height"],
    )

    return model, processor
