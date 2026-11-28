"""Inférence PlanktonLab : dossier entier ou image unique (top-k + Grad-CAM).

À placer dans planktolab/inference.py.
"""
import base64
import csv
import os
import shutil
from enum import Enum

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from planktolab.data.dataset import ImageDataset, get_val_augment, images_from_folder
from planktolab.models.backbone import create_model


class InferenceOutputType(str, Enum):
    folder_simlink = "folder_simlink"
    folder_copy = "folder_copy"
    csv = "csv"


# --------------------------------------------------------------------------
# Chargement du modèle (mis en cache : on ne recharge pas à chaque clic)
# --------------------------------------------------------------------------
_MODEL_CACHE = {}


def load_trained_model(model_folder):
    """Retourne (model, classes, device) pour un dossier produit par run_train."""
    files = os.listdir(model_folder)
    weights = sorted(f for f in files if f.endswith("_model.pth"))
    if not weights:
        raise FileNotFoundError(
            f"Aucun fichier '<nom>_model.pth' dans {model_folder} "
            "(il faut le dossier de sortie d'un entraînement 'Train', pas d'un k-fold)."
        )
    if "classes.npy" not in files:
        raise FileNotFoundError(f"classes.npy introuvable dans {model_folder}")

    weights_path = os.path.join(model_folder, weights[0])
    key = (os.path.abspath(weights_path), os.path.getmtime(weights_path))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    classes = [str(c) for c in np.load(os.path.join(model_folder, "classes.npy"), allow_pickle=True)]
    model_name = weights[0][: -len("_model.pth")]

    model = create_model(model_name, num_classes=len(classes))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.planktolab_name = model_name  # sert à choisir la couche cible des CAM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    _MODEL_CACHE.clear()  # un seul modèle en mémoire à la fois
    _MODEL_CACHE[key] = (model, classes, device)
    return _MODEL_CACHE[key]


# --------------------------------------------------------------------------
# Inférence sur un dossier
# --------------------------------------------------------------------------
def run_inference(model_path, path, output_path, image_size=128, output_type="csv", batch_size=128):
    """Prédit toutes les images de `path` et sauvegarde le résultat dans `output_path`.

    Retourne (labels_prédits, classes).
    """
    output_type = InferenceOutputType(output_type)
    if not output_path:
        raise ValueError("output_path est obligatoire")
    os.makedirs(output_path, exist_ok=True)

    model, classes, device = load_trained_model(model_path)

    fnames = list(images_from_folder(path))
    if not fnames:
        raise ValueError(f"Aucune image trouvée dans {path}")

    transform = get_val_augment(colored=True, size=image_size)
    dataset = ImageDataset(fnames, labels=None, transform=transform, colored=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    preds, confs = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            probas = torch.softmax(model(x), dim=1)
            conf, label = probas.max(dim=1)
            preds.append(label.cpu().numpy())
            confs.append(conf.cpu().numpy())
    preds = np.concatenate(preds)
    confs = np.concatenate(confs)

    if output_type == InferenceOutputType.csv:
        with open(os.path.join(output_path, "inference_results.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "label", "confidence"])
            for fname, p, c in zip(fnames, preds, confs):
                writer.writerow([fname, classes[p], f"{c:.4f}"])
    else:
        for i, (fname, p) in enumerate(zip(fnames, preds)):
            class_folder = os.path.join(output_path, classes[p])
            os.makedirs(class_folder, exist_ok=True)
            src = os.path.abspath(os.path.join(path, fname))
            dst = os.path.join(class_folder, os.path.basename(fname))
            if os.path.exists(dst) or os.path.islink(dst):  # évite les collisions de noms
                dst = os.path.join(class_folder, f"{i}_{os.path.basename(fname)}")
            if output_type == InferenceOutputType.folder_simlink:
                os.symlink(src, dst)
            else:
                shutil.copy(src, dst)

    return preds, classes


# --------------------------------------------------------------------------
# Cartes d'attention (CAM)
# --------------------------------------------------------------------------
CAM_METHODS = ("gradcam", "gradcam++", "layercam", "scorecam")


def get_cam_layer(model, depth="last", name=None):
    """Couche cible adaptée à chaque backbone de backbone.py.

    depth="last"         : sortie du dernier stade (stride 32)
    depth="intermediate" : sortie du stade précédent (stride 16) -> carte plus fine
    """
    if name:
        modules = dict(model.named_modules())
        if name not in modules:
            raise ValueError(f"Couche '{name}' introuvable dans le modèle")
        return modules[name]

    last = depth == "last"
    model_name = getattr(model, "planktolab_name", None)
    if model_name == "resnet34":
        return model.layer4[-1] if last else model.layer3[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1] if last else model.features[5]
    if model_name == "mobilenet_v3":  # small
        return model.features[-1] if last else model.features[8]
    if model_name == "mobilenet_v3_large":
        return model.features[-1] if last else model.features[12]
    if model_name == "convnext_tiny":
        return model.features[-1] if last else model.features[5]

    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]  # repli générique
    if not convs:
        raise RuntimeError("Aucune Conv2d trouvée : donne le nom de la couche cible.")
    return convs[-1]


class CAMExtractor:
    """Grad-CAM, Grad-CAM++, LayerCAM (avec gradients) et Score-CAM (sans gradient)."""

    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self._capture = True
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self._capture:
            self.activations = output

    def remove(self):
        self._handle.remove()

    def __call__(self, x, method="gradcam++", class_idx=None):
        """x : (1, C, H, W). Retourne une carte (H, W) numpy >= 0, non normalisée."""
        if method not in CAM_METHODS:
            raise ValueError(f"Méthode inconnue : {method} (choix : {CAM_METHODS})")
        self._capture = True
        if method == "scorecam":
            cam = self._scorecam(x, class_idx)
        else:
            cam = self._gradient_cam(x, method, class_idx)
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cam[0, 0].detach().cpu().numpy()

    def _gradient_cam(self, x, method, class_idx):
        x = x.clone().requires_grad_(True)  # garantit un graphe même si les poids sont gelés
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            acts = self.activations
            grads = torch.autograd.grad(logits[0, class_idx], acts)[0]
        A, G = acts.detach()[0], grads.detach()[0]  # (K, h, w)

        if method == "gradcam":
            w = G.mean(dim=(1, 2))
            cam = (w[:, None, None] * A).sum(0)
        elif method == "gradcam++":
            g2, g3 = G ** 2, G ** 3
            denom = 2 * g2 + (A * g3).sum(dim=(1, 2), keepdim=True)
            denom = torch.where(denom != 0, denom, torch.ones_like(denom))
            alpha = g2 / denom
            w = (alpha * F.relu(G)).sum(dim=(1, 2))
            cam = (w[:, None, None] * A).sum(0)
        else:  # layercam : poids spatiaux (pixel par pixel) au lieu d'un poids par canal
            cam = (F.relu(G) * A).sum(0)
        return F.relu(cam)

    def _scorecam(self, x, class_idx, max_channels=128, chunk=32):
        with torch.no_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            A = self.activations.detach()[0]  # (K, h, w)
            self._capture = False  # les passes masquées ne doivent pas écraser les activations
            try:
                if A.shape[0] > max_channels:  # on garde les canaux les plus "vivants"
                    keep = A.flatten(1).var(dim=1).topk(max_channels).indices
                    A = A[keep]
                up = F.interpolate(A[None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
                mn = up.flatten(1).min(dim=1)[0][:, None, None]
                mx = up.flatten(1).max(dim=1)[0][:, None, None]
                masks = (up - mn) / (mx - mn + 1e-8)

                scores = []
                for i in range(0, len(masks), chunk):
                    out = self.model(x * masks[i:i + chunk, None])
                    scores.append(out[:, class_idx])
                weights = torch.softmax(torch.cat(scores), dim=0)
                cam = F.relu((weights[:, None, None] * A).sum(0))
            finally:
                self._capture = True
        return cam


def _unpadded_box(h, w, size):
    """Zone de l'image dans le carré size x size produit par LongestMaxSize + PadIfNeeded (centré)."""
    scale = size / max(h, w)
    new_h = max(1, min(size, int(round(h * scale))))
    new_w = max(1, min(size, int(round(w * scale))))
    return (size - new_h) // 2, (size - new_w) // 2, new_h, new_w


def _to_tensor(image_path, size, device):
    transform = get_val_augment(colored=True, size=size)
    item = ImageDataset([image_path], labels=None, transform=transform, colored=True)[0]
    x = item[0] if isinstance(item, (tuple, list)) else item
    return torch.as_tensor(x).unsqueeze(0).to(device)


def _to_data_uri(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# --------------------------------------------------------------------------
# Inférence sur une image unique
# --------------------------------------------------------------------------
def predict_single(model_folder, image_path, top_k=5, image_size=128, with_cam=True,
                   cam_method="gradcam++", cam_depth="last", cam_size=None,
                   target_layer=None, max_display=512):
    """Top-k des classes + image originale + superposition CAM (data URIs).

    Les probabilités sont calculées à `image_size` (comme à l'entraînement) ; la CAM peut être
    calculée à une résolution plus grande (`cam_size`) pour une carte plus fine.
    """
    model, classes, device = load_trained_model(model_folder)

    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]

    # --- probabilités ---
    x = _to_tensor(image_path, image_size, device)
    with torch.no_grad():
        probas = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    k = max(1, min(int(top_k), len(classes)))
    top_idx = np.argsort(probas)[::-1][:k]

    # --- image d'affichage ---
    scale = min(1.0, max_display / max(h0, w0))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]

    # --- CAM sur la classe prédite ---
    overlay_uri, cam_label = None, None
    if with_cam:
        size = int(cam_size or image_size)
        xc = x if size == image_size else _to_tensor(image_path, size, device)
        extractor = CAMExtractor(model, get_cam_layer(model, cam_depth, target_layer))
        try:
            cam_sq = extractor(xc, cam_method, class_idx=int(top_idx[0]))
        finally:
            extractor.remove()

        # on retire le padding AVANT de normaliser, puis on remet à l'échelle de l'image affichée
        top, left, nh, nw = _unpadded_box(h0, w0, size)
        cam = cam_sq[top:top + nh, left:left + nw]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = np.clip(cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)

        heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET),
                            cv2.COLOR_BGR2RGB)
        alpha = (0.7 * cam)[..., None]  # opacité proportionnelle à l'activation : le fond reste intact
        overlay = ((1 - alpha) * rgb + alpha * heat).astype(np.uint8)
        overlay_uri = _to_data_uri(overlay)
        cam_label = f"{cam_method}, {cam_depth}, {size}px"

    return {
        "classes": [classes[i] for i in top_idx],
        "probas": [float(probas[i]) for i in top_idx],
        "image_uri": _to_data_uri(rgb),
        "overlay_uri": overlay_uri,
        "cam_label": cam_label,
    }