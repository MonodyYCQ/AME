# -*- coding: utf-8 -*-
"""
AME Web Demo - Gradio UI (双页面: 训练 / 推理)
"""

import os
import io
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import gradio as gr
from dino_loader import load_dinov2

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading CLIP ViT-B/16...")
clip_model, clip_preprocess = clip.load("ViT-B/16", device)
clip_model.eval()

print("Loading DINOv2-Large...")
dino_model, dino_processor = load_dinov2("dinov2-large")
dino_model = dino_model.to(device)
dino_model.eval()

CLIP_DIM = 512
DINO_DIM = dino_model.config.hidden_size

state = {"class_names": [], "clip_head": None, "dino_head": None, "trained": False, "alpha": 0.5}

class TeaNet(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Linear(in_f, in_f * 8), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(in_f * 8, in_f), nn.ReLU(), nn.Dropout(0.6))
        self.cl = nn.Linear(in_f, out_f)
    def forward(self, x):
        return self.cl(self.fe(x) + x)

@torch.no_grad()
def extract_clip_feat(img):
    t = clip_preprocess(img).unsqueeze(0).to(device)
    f = clip_model.encode_image(t).float()
    return f / f.norm(dim=-1, keepdim=True)

@torch.no_grad()
def extract_dino_feat(img):
    tf = transforms.Compose([transforms.Resize((224,224)),
         transforms.Lambda(lambda x: x.convert("RGB")), transforms.ToTensor()])
    t = tf(img).unsqueeze(0)
    pv = dino_processor(images=t, return_tensors="pt", do_rescale=False).pixel_values.to(device)
    return dino_model(pv).last_hidden_state[:, 0, :]

def _vit_gradcam(image, class_idx, head, backbone, preprocess_fn,
                 hook_module, grid_side):
    acts, grads = {}, {}
    def fh(m, i, o): acts["v"] = i[0] if isinstance(i, tuple) else i
    def bh(m, gi, go): grads["v"] = go[0] if isinstance(go, tuple) else go
    hf = hook_module.register_forward_hook(fh)
    hb = hook_module.register_full_backward_hook(bh)
    backbone.zero_grad(); head.zero_grad()
    with torch.enable_grad():
        _, feat = preprocess_fn(image)
        logits = head(feat)
        logits[0, class_idx].backward()
    hf.remove(); hb.remove()
    act = acts["v"].detach(); grad = grads["v"].detach()
    if act.dim() == 3 and act.shape[0] != 1:
        act = act.permute(1, 0, 2); grad = grad.permute(1, 0, 2)
    pa = act[0, 1:, :]; pg = grad[0, 1:, :]
    cam = F.relu((pa * pg.mean(dim=0)).sum(dim=-1)).cpu().numpy()
    n = grid_side
    cam = cam[:n*n].reshape(n, n) if len(cam) >= n*n else cam[:int(math.sqrt(len(cam)))**2].reshape(-1, int(math.sqrt(len(cam))))
    if cam.max() > 0: cam = (cam - cam.min()) / (cam.max() - cam.min())
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    return np.array(cam_img).astype(np.float32) / 255.0

def get_clip_gradcam(image, idx, head):
    blk = clip_model.visual.transformer.resblocks[-1]
    def pf(img):
        t = clip_preprocess(img).unsqueeze(0).to(device); t.requires_grad_(True)
        f = clip_model.encode_image(t).float(); f = f / f.norm(dim=-1, keepdim=True)
        return t, f
    return _vit_gradcam(image, idx, head, clip_model, pf, blk.ln_1, 14)

def get_dino_gradcam(image, idx, head):
    layer = dino_model.encoder_layers[-1]
    def pf(img):
        tf = transforms.Compose([transforms.Resize((224,224)),
             transforms.Lambda(lambda x: x.convert("RGB")), transforms.ToTensor()])
        t = tf(img).unsqueeze(0)
        pv = dino_processor(images=t, return_tensors="pt", do_rescale=False).pixel_values.to(device)
        pv.requires_grad_(True)
        f = dino_model(pv).last_hidden_state[:, 0, :]
        return pv, f
    return _vit_gradcam(image, idx, head, dino_model, pf, layer.norm1, 16)

def overlay_cam(image, cam_np):
    img = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    cm = plt.cm.jet(cam_np)[:, :, :3]
    return Image.fromarray((np.clip(0.5 * img + 0.5 * cm, 0, 1) * 255).astype(np.uint8))

def get_clip_text_gradcam(image, class_name):
    """
    CLIP 文本驱动 GradCAM: 用 "a photo of a {class_name}" 的文本编码
    与图像 patch token 的相似度做 GradCAM，展示文本语义关注的区域
    """
    blk = clip_model.visual.transformer.resblocks[-1]
    acts, grads = {}, {}
    def fh(m, i, o): acts["v"] = i[0] if isinstance(i, tuple) else i
    def bh(m, gi, go): grads["v"] = go[0] if isinstance(go, tuple) else go
    hf = blk.ln_1.register_forward_hook(fh)
    hb = blk.ln_1.register_full_backward_hook(bh)

    clip_model.zero_grad()
    with torch.enable_grad():
        img_t = clip_preprocess(image).unsqueeze(0).to(device)
        img_t.requires_grad_(True)
        image_features = clip_model.encode_image(img_t).float()
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        text_tokens = clip.tokenize([f"a photo of a {class_name}"]).to(device)
        text_features = clip_model.encode_text(text_tokens).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # 图文相似度作为目标
        similarity = (image_features * text_features).sum()
        similarity.backward()

    hf.remove(); hb.remove()

    act = acts["v"].detach(); grad = grads["v"].detach()
    if act.dim() == 3 and act.shape[0] != 1:
        act = act.permute(1, 0, 2); grad = grad.permute(1, 0, 2)
    pa = act[0, 1:, :]; pg = grad[0, 1:, :]
    cam = F.relu((pa * pg.mean(dim=0)).sum(dim=-1)).cpu().numpy()
    n = 14  # ViT-B/16: 224/16 = 14
    cam = cam[:n*n].reshape(n, n)
    if cam.max() > 0: cam = (cam - cam.min()) / (cam.max() - cam.min())
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    return np.array(cam_img).astype(np.float32) / 255.0

def plot_bar(clip_p, dino_p, comb_p, names, top_k=10):
    idx = np.argsort(comb_p)[::-1][:top_k]
    ns = [names[i] for i in idx]
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(ns)*0.55)))
    y = np.arange(len(ns)); h = 0.25
    ax.barh(y+h, [clip_p[i] for i in idx], h, label="CLIP", color="#4A90D9")
    ax.barh(y,   [dino_p[i] for i in idx], h, label="DINOv2", color="#50C878")
    ax.barh(y-h, [comb_p[i] for i in idx], h, label="Combined", color="#FF6B6B")
    ax.set_yticks(y); ax.set_yticklabels(ns, fontsize=11)
    ax.set_xlabel("Probability"); ax.set_title(f"Top-{min(top_k,len(names))} Predictions")
    ax.legend(loc="lower right"); ax.invert_yaxis(); plt.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig); buf.seek(0)
    return Image.open(buf)

def set_classes(text):
    names = [c.strip() for c in text.split(",") if c.strip()]
    if len(names) < 2:
        return "⚠ Please enter at least 2 class names, separated by commas.", ""
    state["class_names"] = names
    state["trained"] = False
    # 生成提示文本
    hint_lines = [f"  • {n}_01.jpg, {n}_02.jpg ..." for n in names]
    hint = "Name your files like:\n" + "\n".join(hint_lines)
    return f"✓ {len(names)} classes: {names}", hint

def train_model(file_list, epochs):
    if not state["class_names"]:
        return "⚠ Set class names first.", gr.update()
    if not file_list:
        return "⚠ Upload training images.", gr.update()

    class_names = state["class_names"]
    c2i = {n.lower(): i for i, n in enumerate(class_names)}
    nc = len(class_names); epochs = int(epochs)

    clip_fs, dino_fs, labs = [], [], []
    ok = skip = 0
    for f in file_list:
        fp = f.name if hasattr(f, 'name') else f
        fn = os.path.basename(fp).lower()
        li = None
        for cn, ci in c2i.items():
            if fn.startswith(cn): li = ci; break
        if li is None:
            par = os.path.basename(os.path.dirname(fp)).lower()
            if par in c2i: li = c2i[par]
        if li is None: skip += 1; continue
        try:
            img = Image.open(fp).convert("RGB")
            clip_fs.append(extract_clip_feat(img))
            dino_fs.append(extract_dino_feat(img))
            labs.append(li); ok += 1
        except: skip += 1

    if ok == 0:
        return f"⚠ No images matched. Classes: {class_names}", gr.update()

    cf = torch.cat(clip_fs); df = torch.cat(dino_fs)
    lt = torch.tensor(labs, dtype=torch.long, device=device)

    # 文本特征
    with torch.no_grad():
        tf = clip_model.encode_text(clip.tokenize(
            [f"a photo of a {n}" for n in class_names]).to(device)).float()
        tf = tf / tf.norm(dim=-1, keepdim=True)
    te = tf[lt]
    ac = torch.cat([cf, te]); al = torch.cat([lt, lt])

    # CLIP head
    ch = TeaNet(CLIP_DIM, nc).to(device)
    oc = optim.Adam(ch.parameters(), lr=1e-3); crit = nn.CrossEntropyLoss()
    ch.train()
    for _ in range(epochs):
        oc.zero_grad(); crit(ch(ac), al).backward(); oc.step()

    # DINO head
    dh = TeaNet(DINO_DIM, nc).to(device)
    od = optim.Adam(dh.parameters(), lr=1e-3)
    dh.train()
    for _ in range(epochs):
        od.zero_grad(); crit(dh(df), lt).backward(); od.step()

    state["clip_head"] = ch; state["dino_head"] = dh; state["trained"] = True

    # 计算训练集准确率
    ch.eval(); dh.eval()
    with torch.no_grad():
        cp = ch(cf).argmax(1); dp = dh(df).argmax(1)
        ca = (cp == lt).float().mean().item() * 100
        da = (dp == lt).float().mean().item() * 100

    summary = (f"✓ Done! {ok} images, {epochs} epochs\n"
               f"  CLIP train acc: {ca:.1f}%\n"
               f"  DINO train acc: {da:.1f}%")

    # 类别分布图
    counts = [0] * nc
    for l in labs: counts[l] += 1
    fig, ax = plt.subplots(figsize=(max(4, nc*0.6), 3))
    ax.bar(class_names, counts, color="#4A90D9")
    ax.set_ylabel("Count"); ax.set_title("Training Data Distribution")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig); buf.seek(0)
    dist_img = Image.open(buf)

    return summary, dist_img

def predict(image, alpha):
    if not state["trained"]:
        return None, None, None, None, None, "⚠ Train a model first on the Training tab."
    if image is None:
        return None, None, None, None, None, "⚠ Upload an image."

    cn = state["class_names"]
    ch = state["clip_head"]; dh = state["dino_head"]
    alpha = float(alpha)
    image = Image.fromarray(image) if isinstance(image, np.ndarray) else image

    cf = extract_clip_feat(image); df = extract_dino_feat(image)
    ch.eval(); dh.eval()
    with torch.no_grad():
        cl = ch(cf); dl = dh(df)
        cbl = alpha * cl + (1 - alpha) * dl

    cp = F.softmax(cl, 1).squeeze().cpu().numpy()
    dp = F.softmax(dl, 1).squeeze().cpu().numpy()
    cbp = F.softmax(cbl, 1).squeeze().cpu().numpy()
    pi = int(cbp.argmax()); pn = cn[pi]

    bar = plot_bar(cp, dp, cbp, cn)

    try: ccam_np = get_clip_gradcam(image, pi, ch)
    except Exception as e: ccam_np = None; print(f"CLIP CAM err: {e}")

    try: dcam_np = get_dino_gradcam(image, pi, dh)
    except Exception as e: dcam_np = None; print(f"DINO CAM err: {e}")

    ccam = overlay_cam(image, ccam_np) if ccam_np is not None else image
    dcam = overlay_cam(image, dcam_np) if dcam_np is not None else image

    # 加权融合注意力图
    if ccam_np is not None and dcam_np is not None:
        h, w = ccam_np.shape[:2]
        dcam_resized = np.array(Image.fromarray(
            (dcam_np * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255.0
        fused_np = alpha * ccam_np + (1 - alpha) * dcam_resized
        if fused_np.max() > 0:
            fused_np = (fused_np - fused_np.min()) / (fused_np.max() - fused_np.min())
        fused_cam = overlay_cam(image, fused_np)
    else:
        fused_cam = image

    # CLIP 文本驱动 GradCAM
    try:
        tcam_np = get_clip_text_gradcam(image, pn)
        text_cam = overlay_cam(image, tcam_np)
    except Exception as e:
        text_cam = image; print(f"Text CAM err: {e}")

    txt = (f"🏷 Prediction: {pn}  ({cbp[pi]*100:.1f}%)\n"
           f"   CLIP  → {cn[cp.argmax()]} ({cp.max()*100:.1f}%)\n"
           f"   DINO  → {cn[dp.argmax()]} ({dp.max()*100:.1f}%)\n"
           f"   α = {alpha:.2f}")

    return bar, ccam, dcam, fused_cam, text_cam, txt

CSS = """
.title { text-align:center; }
.hint-box { background:#f0f7ff; border:1px solid #c0d8f0; border-radius:8px; padding:12px; font-size:13px; }
"""

with gr.Blocks(css=CSS, title="AME Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 AME: Auxiliary Model Enhancement", elem_classes="title")

    with gr.Tabs():
        # ==================== 训练页面 ====================
        with gr.TabItem("🎯 Training"):
            with gr.Row(equal_height=True):
                # 左: 类别设置
                with gr.Column():
                    gr.Markdown("### 1. Define Classes")
                    class_input = gr.Textbox(
                        label="Class names (comma-separated)",
                        placeholder="cat, dog, bird", lines=2)
                    class_btn = gr.Button("Set Classes", variant="primary")
                    class_status = gr.Textbox(label="Status", interactive=False, lines=2)
                    file_hint = gr.Textbox(label="File naming guide", interactive=False,
                                           lines=4, elem_classes="hint-box")

                # 右: 上传 & 训练
                with gr.Column():
                    gr.Markdown("### 2. Upload & Train")
                    train_files = gr.File(label="Training images",
                                          file_count="multiple", file_types=["image"])
                    epochs_slider = gr.Slider(10, 500, value=100, step=10, label="Epochs")
                    train_btn = gr.Button("🚀 Train Model", variant="primary")
                    train_status = gr.Textbox(label="Result", interactive=False, lines=4)

            # 底部: 数据分布图
            dist_plot = gr.Image(label="Training Data Distribution", height=250)

            class_btn.click(set_classes, class_input, [class_status, file_hint])
            train_btn.click(train_model, [train_files, epochs_slider],
                            [train_status, dist_plot])

        # ==================== 推理页面 ====================
        with gr.TabItem("🔍 Inference"):
            with gr.Row(equal_height=True):
                # 左: 输入
                with gr.Column():
                    gr.Markdown("### Upload Image")
                    test_image = gr.Image(label="Test image", type="pil", height=300)
                    alpha_slider = gr.Slider(0, 1, value=0.5, step=0.1,
                                             label="α  (CLIP ← → DINO)")
                    predict_btn = gr.Button("🔍 Predict", variant="primary", size="lg")
                    result_text = gr.Textbox(label="Prediction", interactive=False, lines=5)

                # 右: 输出
                with gr.Column():
                    gr.Markdown("### Probability Distribution")
                    bar_output = gr.Image(label="Logits", height=300)
                    gr.Markdown("### CLIP Text-Driven GradCAM")
                    text_cam_out = gr.Image(label="Text → Image Attention", height=280)

            gr.Markdown("### GradCAM Attention Maps")
            with gr.Row(equal_height=True):
                clip_cam_out = gr.Image(label="CLIP ViT-B/16", height=280)
                fused_cam_out = gr.Image(label="Combined (α·CLIP + (1-α)·DINO)", height=280)
                dino_cam_out = gr.Image(label="DINOv2-Large", height=280)

            predict_btn.click(predict, [test_image, alpha_slider],
                              [bar_output, clip_cam_out, dino_cam_out, fused_cam_out,
                               text_cam_out, result_text])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
