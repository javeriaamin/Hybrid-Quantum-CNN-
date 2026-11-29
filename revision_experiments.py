#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Revision experiments for bioengineering-4628435
"A Hybrid Quantum-CNN Network with Replay and Knowledge Distillation for
Magnification-Incremental Breast Cancer Histopathology Classification"

One self-contained script. Every experiment requested by the reviewers is a
"group" of independent runs. Runs are resumable: a finished run is skipped,
an interrupted continual-learning run restarts from its last completed stage.

Subcommands
-----------
  prepare      index BreaKHis, parse patient IDs, MD5 de-duplication,
               patient-level 5-fold split (or load an existing split CSV),
               native-resolution image cache (memmap)
  run          run a whole experiment group on one or more GPUs (resumable)
  train        one per-image run (called by `run`)
  cl           one magnification-incremental run (called by `run`)
  noise        shot-noise / depolarising-noise / readout-error evaluation of
               trained quantum heads (R2-C2)
  bach         redesigned external validation on BACH (R2-C5)
  complexity   parameters, FLOPs, latency, memory (R4-C5)
  figures      example images and preprocessing figure (R4-C6, R4-C9)
  analyze      all tables (mean +/- SD, paired t-tests, Holm, cluster bootstrap)

Groups (python revision_experiments.py run --group <name>)
-----------------------------------------------------------
  components   component ablation incl. classical+KD and a 16-parameter
               control (Editor, R2-C1/C2, R3-C3/C4, R4-C1/C4)
  vqc          circuit ablation: qubits, depth, RY+RZ (complex), re-uploading
  backbones    competing architectures under the identical patient-level
               protocol (Editor, R4-C4)
  preproc      resizing strategy and stain processing (R4-C2, R4-C8, R4-C9)
  kd_sens      per-magnification KD: alpha in {0.3,0.5,0.7}, T in {2,4,8} (R3-C5)
  selection    first-round configuration (layer4 only) for the nested,
               per-fold validation-only selection analysis (R3-C6)
  cl_main      continual-learning baselines re-run, extended EWC grid (R2-C3)
  cl_sens      ER+KD sensitivity: memory size, T, lambda_R, lambda_KD (R2-C3, R3-C5)
  histopoc     HistoPoC dataset (R2-C4)
"""
import argparse, os, sys, json, time, math, hashlib, re, glob, copy, random, subprocess, itertools
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

SUBTYPES = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]
SUB2IDX = {s: i for i, s in enumerate(SUBTYPES)}
MAGS = [40, 100, 200, 400]
NATIVE_H, NATIVE_W = 460, 700
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Physical pixel size of BreaKHis (um/pixel). BreaKHis: Olympus BX-50, 3.3x relay lens,
# Samsung SCC-131AN camera (6.5 um pixels); objectives 4x/10x/20x/40x -> 40X/100X/200X/400X.
# um/px = 6.5 / (3.3 * objective).  VERIFY against Spanhol et al. (2016) before reporting.
BREAKHIS_UM_PER_PX = {40: 6.5 / (3.3 * 4), 100: 6.5 / (3.3 * 10), 200: 6.5 / (3.3 * 20), 400: 6.5 / (3.3 * 40)}
BACH_UM_PER_PX = 0.42


def log(msg, fh=None):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n"); fh.flush()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


# =============================================================================
# 1. DATA PREPARATION
# =============================================================================
FNAME_RE = re.compile(r"SOB_([BM])_([A-Z]+)-(\d+-[0-9A-Za-z]+)-(\d+)-(\d+)")


def cmd_prepare(a):
    from PIL import Image
    os.makedirs(a.work, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.breakhis_root, "**", "*.png"), recursive=True))
    if not files:
        sys.exit("No PNG files under " + a.breakhis_root)
    rows = []
    for p in files:
        m = FNAME_RE.search(os.path.basename(p))
        if not m:
            continue
        bm, sub, pid, mag, _ = m.groups()
        sub = {"A": "A", "F": "F", "PT": "PT", "TA": "TA", "DC": "DC", "LC": "LC", "MC": "MC", "PC": "PC"}[sub]
        fh_ = hashlib.md5(open(p, "rb").read()).hexdigest()
        px = np.asarray(Image.open(p).convert("RGB"))
        ph = hashlib.md5(px.tobytes() + str(px.shape).encode()).hexdigest()  # decoded-pixel hash
        rows.append(dict(path=p, fname=os.path.basename(p), patient=pid, subtype=sub, mag=int(mag),
                         binary=int(bm == "M"), file_md5=fh_, md5=ph))
    df = pd.DataFrame(rows)
    log(f"found {len(df)} BreaKHis images, {df.patient.nunique()} patient IDs")
    nb = df[df.duplicated("file_md5", keep=False)].file_md5.nunique()
    npx = df[df.duplicated("md5", keep=False)].md5.nunique()
    log(f"duplicate groups: byte-identical files (file MD5) = {nb}; pixel-identical images (decoded MD5) = {npx}")
    cross = df[df.duplicated("md5", keep=False)].groupby("md5").patient.nunique()
    log(f"pixel-identical groups spanning >1 patient ID: {(cross > 1).sum()}")
    # duplicates: keep one per md5
    n0 = len(df)
    dup_groups = df[df.duplicated("md5", keep=False)].groupby("md5")
    dup_rows = []
    for h, g in dup_groups:
        dup_rows.append(dict(pixel_md5=h, n=len(g), byte_identical=int(g.file_md5.nunique() == 1),
                             patients=";".join(sorted(g.patient.unique())), subtypes=";".join(sorted(g.subtype.unique())),
                             files=";".join(g.fname)))
    pd.DataFrame(dup_rows).to_csv(os.path.join(a.work, "duplicates_removed.csv"), index=False)
    # patient filed under two subtypes (14-13412: DC and LC)
    sub_per_pat = df.groupby("patient").subtype.nunique()
    ambiguous = set(sub_per_pat[sub_per_pat > 1].index)
    df = df.drop_duplicates("md5", keep="first").reset_index(drop=True)
    df["eight_ok"] = (~df.patient.isin(ambiguous)).astype(int)
    df["eight"] = df.subtype.map(SUB2IDX)
    log(f"removed {n0 - len(df)} duplicate files -> {len(df)} unique; ambiguous patients {sorted(ambiguous)}")

    # ---- split ----
    pats = df.groupby("patient").agg(subtype=("subtype", lambda s: s.value_counts().index[0])).reset_index()
    if a.split_csv:
        sp = pd.read_csv(a.split_csv)
        need = {"patient", "fold"}
        if not need.issubset(sp.columns):
            sys.exit("split CSV needs columns: patient, fold[, val_fold_<k> or role columns]")
        pats = pats.merge(sp, on="patient", how="left")
        if pats.fold.isna().any():
            sys.exit("patients missing in split CSV: " + str(pats[pats.fold.isna()].patient.tolist()))
        log("loaded existing patient split from " + a.split_csv)
    else:
        rng = np.random.RandomState(a.seed)
        pats["fold"] = -1; sizes = np.zeros(5, int)
        for sub in pats.subtype.value_counts().index:  # largest subtype first
            idx = pats.index[pats.subtype == sub].values.copy(); rng.shuffle(idx)
            order = np.lexsort((rng.rand(5), sizes))  # currently smallest folds first
            for i, j in enumerate(idx):
                pats.loc[j, "fold"] = int(order[i % 5]); sizes[order[i % 5]] += 1
    pats["fold"] = pats.fold.astype(int)
    # validation patients inside the training patients of every fold
    val_cols = {}
    for k in range(5):
        col = f"val_in_fold{k}"
        if col in pats.columns:
            continue
        rng = np.random.RandomState(a.seed + 100 + k)
        pats[col] = 0
        tr = pats[pats.fold != k]
        for sub, g in tr.groupby("subtype"):
            if len(g) <= 2:
                continue
            nv = max(1, int(round(0.15 * len(g))))
            pick = rng.choice(g.index.values, nv, replace=False)
            pats.loc[pick, col] = 1
    pats.to_csv(os.path.join(a.work, "patient_split.csv"), index=False)
    df = df.merge(pats[["patient", "fold"] + [f"val_in_fold{k}" for k in range(5)]], on="patient")

    # image-level (leaky) split kept for completeness
    rng = np.random.RandomState(a.seed)
    df["img_fold"] = -1
    for sub, g in df.groupby("subtype"):
        idx = g.index.values.copy(); rng.shuffle(idx)
        for i, j in enumerate(idx):
            df.loc[j, "img_fold"] = i % 5

    # ---- native cache ----
    N = len(df)
    cache = os.path.join(a.work, "breakhis_native_u8.npy")
    arr = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8, shape=(N, NATIVE_H, NATIVE_W, 3))
    for i, p in enumerate(df.path):
        im = Image.open(p).convert("RGB")
        if im.size != (NATIVE_W, NATIVE_H):
            im = im.resize((NATIVE_W, NATIVE_H), Image.BILINEAR)
        arr[i] = np.asarray(im)
        if i % 500 == 0:
            log(f"cached {i}/{N}")
    arr.flush()
    df["cache_idx"] = np.arange(N)
    df.to_csv(os.path.join(a.work, "breakhis_index.csv"), index=False)
    # sanity
    for k in range(5):
        te = set(df[df.fold == k].patient); tr = set(df[df.fold != k].patient)
        assert not (te & tr)
    log("fold sizes (patients): " + str(pats.fold.value_counts().sort_index().tolist()))
    log("done. index -> breakhis_index.csv, cache -> breakhis_native_u8.npy")


def cmd_prepare_folder(a):
    """Generic folder dataset (HistoPoC): root/<split>/<class>/*.png or root/<class>/*.png"""
    from PIL import Image
    os.makedirs(a.work, exist_ok=True)
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    files = [p for p in glob.glob(os.path.join(a.root, "**", "*"), recursive=True) if p.lower().endswith(exts)]
    rows = []
    for p in sorted(files):
        rel = os.path.relpath(p, a.root).split(os.sep)
        if len(rel) >= 3 and rel[0].lower() in ("train", "training", "test", "testing", "val", "valid", "validation"):
            split = "test" if rel[0].lower().startswith("test") else ("val" if rel[0].lower().startswith("val") else "train")
            cls = rel[-2]
        else:
            split = "all"; cls = rel[-2]
        grp = os.path.basename(p)
        if a.group_regex:
            m = re.search(a.group_regex, os.path.basename(p))
            grp = m.group(1) if m else grp
        rows.append(dict(path=p, cls_name=cls, split=split, group=grp,
                         md5=hashlib.md5(open(p, "rb").read()).hexdigest()))
    df = pd.DataFrame(rows)
    n0 = len(df)
    conf = df.groupby("md5").cls_name.nunique(); conf = set(conf[conf > 1].index)
    if conf:
        log(f"{len(conf)} duplicate groups carry conflicting class labels: all {int(df.md5.isin(conf).sum())} copies removed")
        df = df[~df.md5.isin(conf)]
    df = df.sort_values("split", key=lambda s: s.map({"test": 0, "val": 1, "train": 2, "all": 3}), kind="stable")
    df = df.drop_duplicates("md5").sort_values("path").reset_index(drop=True)  # one copy per image; the test copy is kept
    classes = sorted(df.cls_name.unique())
    df["label"] = df.cls_name.map({c: i for i, c in enumerate(classes)})
    log(f"{len(df)} images ({n0 - len(df)} duplicates removed), classes={classes}, splits={df.split.value_counts().to_dict()}")
    if (df.split == "all").all():
        log("no official split found: making a grouped 70/30 split by --group_regex groups")
        g = df.group.unique(); rng = np.random.RandomState(0); rng.shuffle(g)
        te = set(g[: int(0.3 * len(g))]); df["split"] = np.where(df.group.isin(te), "test", "train")
    S = a.size
    arr = np.lib.format.open_memmap(os.path.join(a.work, "native_u8.npy"), mode="w+", dtype=np.uint8, shape=(len(df), S, S, 3))
    for i, p in enumerate(df.path):
        arr[i] = np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.BILINEAR))
    arr.flush()
    df["cache_idx"] = np.arange(len(df))
    df.to_csv(os.path.join(a.work, "index.csv"), index=False)
    jdump(dict(classes=classes, size=S, has_groups=bool(a.group_regex)), os.path.join(a.work, "meta.json"))
    log("done")


# =============================================================================
# 2. STAIN PROCESSING (Macenko, Reinhard, HED augmentation)
# =============================================================================
RUIFROK = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=np.float64)
RUIFROK = RUIFROK / np.linalg.norm(RUIFROK, axis=1, keepdims=True)
RUIFROK_INV = np.linalg.inv(RUIFROK)


def hed_augment(img, rng, a_rng=(0.9, 1.1), b_rng=(-0.02, 0.02)):
    x = np.maximum(img.astype(np.float64), 1.0) / 255.0
    od = -np.log(x).reshape(-1, 3)
    conc = od @ RUIFROK_INV
    a = rng.uniform(*a_rng, size=3); b = rng.uniform(*b_rng, size=3)
    conc = conc * a + b
    od2 = conc @ RUIFROK
    out = np.exp(-od2).reshape(img.shape) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def macenko_stain(img, Io=240, alpha=1, beta=0.15):
    I = img.reshape(-1, 3).astype(np.float64)
    OD = -np.log((I + 1) / Io)
    ODhat = OD[~np.any(OD < beta, axis=1)]
    if len(ODhat) < 50:
        return None, None
    _, eig = np.linalg.eigh(np.cov(ODhat.T))
    That = ODhat @ eig[:, 1:3]
    phi = np.arctan2(That[:, 1], That[:, 0])
    mn, mx = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = eig[:, 1:3] @ np.array([np.cos(mn), np.sin(mn)])
    v2 = eig[:, 1:3] @ np.array([np.cos(mx), np.sin(mx)])
    HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    HE = HE * np.sign(HE.sum(0, keepdims=True) + 1e-12)
    C = np.linalg.lstsq(HE, OD.T, rcond=None)[0]
    maxC = np.array([np.percentile(C[0], 99), np.percentile(C[1], 99)])
    return HE, maxC


class Macenko:
    def __init__(self, target_imgs, Io=240):
        HEs, Cs = [], []
        for im in target_imgs:
            HE, mC = macenko_stain(im, Io)
            if HE is not None:
                HEs.append(HE); Cs.append(mC)
        self.HE = np.median(np.stack(HEs), 0); self.maxC = np.median(np.stack(Cs), 0); self.Io = Io

    def state(self):
        return dict(HE=self.HE.tolist(), maxC=self.maxC.tolist(), Io=self.Io)

    @staticmethod
    def from_state(s):
        m = Macenko.__new__(Macenko); m.HE = np.array(s["HE"]); m.maxC = np.array(s["maxC"]); m.Io = s["Io"]; return m

    def __call__(self, img):
        HE, mC = macenko_stain(img, self.Io)
        if HE is None:
            return img
        I = img.reshape(-1, 3).astype(np.float64)
        OD = -np.log((I + 1) / self.Io)
        C = np.linalg.lstsq(HE, OD.T, rcond=None)[0]
        C = C * (self.maxC / np.maximum(mC, 1e-6))[:, None]
        out = self.Io * np.exp(-(self.HE @ C))
        return np.clip(out.T.reshape(img.shape), 0, 255).astype(np.uint8)


class Reinhard:
    def __init__(self, target_imgs):
        from skimage.color import rgb2lab
        labs = [rgb2lab(im).reshape(-1, 3) for im in target_imgs]
        L = np.concatenate(labs); self.mu = L.mean(0); self.sd = L.std(0) + 1e-6

    def state(self):
        return dict(mu=self.mu.tolist(), sd=self.sd.tolist())

    @staticmethod
    def from_state(s):
        r = Reinhard.__new__(Reinhard); r.mu = np.array(s["mu"]); r.sd = np.array(s["sd"]); return r

    def __call__(self, img):
        from skimage.color import rgb2lab, lab2rgb
        lab = rgb2lab(img); mu = lab.reshape(-1, 3).mean(0); sd = lab.reshape(-1, 3).std(0) + 1e-6
        lab = (lab - mu) / sd * self.sd + self.mu
        return np.clip(lab2rgb(lab) * 255, 0, 255).astype(np.uint8)


def make_stain_normaliser(kind, imgs):
    if kind == "macenko":
        return Macenko(imgs)
    if kind == "reinhard":
        return Reinhard(imgs)
    return None


# =============================================================================
# 3. DATASET AND TRANSFORMS
# =============================================================================
def to_tensor_norm(img):
    x = img.astype(np.float32) / 255.0
    x = (x - IMNET_MEAN) / IMNET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def resize_np(img, h, w):
    t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()


def rrc_params(H, W, rng, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3)):
    area = H * W
    for _ in range(10):
        ta = area * rng.uniform(*scale)
        ar = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w = int(round(math.sqrt(ta * ar))); h = int(round(math.sqrt(ta / ar)))
        if 0 < w <= W and 0 < h <= H:
            return rng.randint(0, H - h + 1), rng.randint(0, W - w + 1), h, w
    s = min(H, W); return (H - s) // 2, (W - s) // 2, s, s


def color_jitter(img, rng, b=0.1, c=0.1, s=0.1):
    x = img.astype(np.float32)
    x = x * rng.uniform(1 - b, 1 + b)
    m = x.mean(); x = (x - m) * rng.uniform(1 - c, 1 + c) + m
    g = x.mean(2, keepdims=True); x = (x - g) * rng.uniform(1 - s, 1 + s) + g
    return np.clip(x, 0, 255).astype(np.uint8)


def geo_aug(img, rng):
    if rng.rand() < 0.5: img = img[:, ::-1]
    if rng.rand() < 0.5: img = img[::-1]
    k = rng.randint(4)
    if k: img = np.rot90(img, k)
    return np.ascontiguousarray(img)


def native_tiles(img, size=224):
    H, W = img.shape[:2]
    ys = np.linspace(0, H - size, max(1, math.ceil(H / size))).astype(int)
    xs = np.linspace(0, W - size, max(1, math.ceil(W / size))).astype(int)
    return [img[y:y + size, x:x + size] for y in ys for x in xs]


class ImgDS(torch.utils.data.Dataset):
    """Reads uint8 images from a memmap cache.

    preproc: 'squash'  - resize to 256x256 (aspect ratio changed), RRC 224 (train); 224x224 (eval)  [paper]
             'aspect'  - resize keeping aspect to short side 256 (256x390), RRC 224 (train);
                         eval: whole image at 224x341 (CNNs with global pooling accept it)
             'native'  - no resizing: random 224x224 crops at native resolution (train);
                         eval: average of the logits of a grid of 224x224 tiles covering the image
    stain:   'none' | 'macenko' (normalise all images to a target from training images) |
             'hedaug' (HED-space stain augmentation, training only)
    """

    def __init__(self, cache, idx, labels, groups, train, preproc="squash", stain="none", stain_state=None, seed=0):
        self.cache_path = cache; self.arr = None
        self.idx = np.asarray(idx); self.labels = np.asarray(labels); self.groups = np.asarray(groups)
        self.train = train; self.preproc = preproc; self.stain = stain; self.seed = seed; self.epoch = 0
        self.norm = Macenko.from_state(stain_state) if (stain == "macenko" and stain_state) else None

    def __len__(self):
        return len(self.idx)

    def _img(self, i):
        if self.arr is None:
            self.arr = np.load(self.cache_path, mmap_mode="r")
        return np.array(self.arr[self.idx[i]])

    def __getitem__(self, i):
        img = self._img(i)
        rng = np.random.RandomState((self.seed * 1000003 + self.epoch * 7919 + i) % (2 ** 31))
        if self.norm is not None:
            img = self.norm(img)
        if self.train:
            if self.stain == "hedaug":
                img = hed_augment(img, rng)
            if self.preproc == "squash":
                img = resize_np(img, 256, 256)
            elif self.preproc == "aspect":
                H, W = img.shape[:2]; img = resize_np(img, 256, int(round(W * 256 / H)))
            if self.preproc == "native":
                H, W = img.shape[:2]; y = rng.randint(0, H - 224 + 1); x = rng.randint(0, W - 224 + 1)
                img = img[y:y + 224, x:x + 224]
            else:
                y, x, h, w = rrc_params(img.shape[0], img.shape[1], rng)
                img = resize_np(np.ascontiguousarray(img[y:y + h, x:x + w]), 224, 224)
            img = geo_aug(img, rng); img = color_jitter(img, rng)
            return to_tensor_norm(img), int(self.labels[i]), i
        # evaluation
        if self.preproc == "squash":
            return to_tensor_norm(resize_np(img, 224, 224)), int(self.labels[i]), i
        if self.preproc == "aspect":
            H, W = img.shape[:2]; return to_tensor_norm(resize_np(img, 224, int(round(W * 224 / H)))), int(self.labels[i]), i
        tiles = [to_tensor_norm(t) for t in native_tiles(img)]
        return torch.stack(tiles), int(self.labels[i]), i


def make_loader(ds, bs, shuffle, workers, seed=0, drop_last=False):
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                                       drop_last=drop_last, generator=g, persistent_workers=False)


# =============================================================================
# 4. MODELS: backbones, heads, VQC simulator
# =============================================================================
class VQC(nn.Module):
    """Exact state-vector simulation of the dressed-circuit VQC.

    encoding : R_Y(theta_i) on qubit i (|0>^n start, no Hadamard)
    layer l  : CNOT chain (i,i+1), then trainable R_Y(phi_l,i) [and R_Z for rot='ryrz']
    reupload : re-apply the R_Y(theta) encoding before every variational layer
    output   : <Z_i>, i=0..n-1
    The same object also evaluates the circuit under finite shots, single-qubit
    depolarising noise after every gate layer, and symmetric readout error.
    """

    def __init__(self, n_qubits=8, n_layers=2, rot="ry", reupload=False):
        super().__init__()
        self.n, self.L, self.rot, self.reupload = n_qubits, n_layers, rot, reupload
        npar = 2 if rot == "ryrz" else 1
        self.phi = nn.Parameter(torch.rand(n_layers, n_qubits, npar) * 2 * math.pi)
        D = 2 ** n_qubits
        bits = ((torch.arange(D)[:, None] >> torch.arange(n_qubits - 1, -1, -1)[None]) & 1)  # qubit 0 = MSB
        self.register_buffer("zsign", (1 - 2 * bits).float())  # [D, n]
        f = torch.arange(D)
        x = f.clone()
        for i in range(n_qubits - 1):  # CNOT(i -> i+1), applied in order
            c = (x >> (n_qubits - 1 - i)) & 1
            x = x ^ (c << (n_qubits - 2 - i))
        self.register_buffer("cnot_src", torch.argsort(x))  # new[y] = old[src[y]]
        self.noise = None  # dict(p1=.., ro=.., shots=..) used only in evaluation

    def n_params(self):
        return self.phi.numel()

    # ---------- pure state ----------
    def _encode(self, theta):
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        q = torch.stack([c, s], -1)  # [B, n, 2]
        psi = q[:, 0]
        for i in range(1, self.n):
            psi = (psi[:, :, None] * q[:, i, None, :]).reshape(theta.shape[0], -1)
        return psi.to(torch.complex64)

    @staticmethod
    def _mat_ry(a):
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)

    @staticmethod
    def _mat_rz(a):
        e = torch.exp(-0.5j * a.to(torch.complex64)); z = torch.zeros_like(e)
        return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)

    def _apply1(self, psi, U, q):
        B = psi.shape[0]; a = 2 ** q; b = 2 ** (self.n - 1 - q)
        if U.dim() == 2:
            out = torch.einsum("ij,xajb->xaib", U, psi.view(B, a, 2, b))
        else:  # per-sample gate [B,2,2]
            out = torch.einsum("xij,xajb->xaib", U, psi.view(B, a, 2, b))
        return out.reshape(B, -1)

    def _gate_list(self, theta):
        """sequence of operations: ('U', q, mat) or ('CNOT',)"""
        ops = []
        for l in range(self.L):
            if l == 0 or self.reupload:
                if l > 0:
                    for q in range(self.n):
                        ops.append(("U", q, self._mat_ry(theta[:, q])))
            ops.append(("CNOT",))
            for q in range(self.n):
                U = self._mat_ry(self.phi[l, q, 0])
                if self.rot == "ryrz":
                    U = self._mat_rz(self.phi[l, q, 1]) @ U
                ops.append(("U", q, U))
        return ops

    def statevector(self, theta):
        psi = self._encode(theta)
        for op in self._gate_list(theta):
            psi = psi[:, self.cnot_src] if op[0] == "CNOT" else self._apply1(psi, op[2], op[1])
        return psi

    def forward(self, theta):
        theta = theta.float()
        if self.noise is not None and not self.training:
            return self.forward_noisy(theta, **self.noise)
        psi = self.statevector(theta)
        probs = psi.real ** 2 + psi.imag ** 2
        return probs @ self.zsign

    # ---------- noisy (density matrix) ----------
    def _rho_apply1(self, rho, U, q):
        B = rho.shape[0]; D = rho.shape[1]; a = 2 ** q; b = 2 ** (self.n - 1 - q)
        r = rho.view(B, a, 2, b, D)
        r = torch.einsum("ij,xajbd->xaibd", U, r) if U.dim() == 2 else torch.einsum("xij,xajbd->xaibd", U, r)
        r = r.reshape(B, D, a, 2, b)
        Uc = U.conj()
        r = torch.einsum("ij,xdajb->xdaib", Uc, r) if U.dim() == 2 else torch.einsum("xij,xdajb->xdaib", Uc, r)
        return r.reshape(B, D, D)

    def _rho_depol(self, rho, q, p):
        if p <= 0:
            return rho
        B, D = rho.shape[0], rho.shape[1]; a = 2 ** q; b = 2 ** (self.n - 1 - q)
        r = rho.view(B, a, 2, b, a, 2, b)
        tr = r[:, :, 0, :, :, 0, :] + r[:, :, 1, :, :, 1, :]
        eye = torch.eye(2, dtype=rho.dtype, device=rho.device) / 2
        mixed = torch.einsum("xabcd,ij->xaibcjd", tr, eye).reshape(B, D, D)
        lam = 4 * p / 3
        return (1 - lam) * rho + lam * mixed

    @torch.no_grad()
    def forward_noisy(self, theta, p1=0.0, p2=0.0, ro=0.0, shots=0):
        if p1 > 0 or p2 > 0:
            psi = self._encode(theta)
            rho = psi[:, :, None] * psi.conj()[:, None, :]
            for q in range(self.n):
                rho = self._rho_depol(rho, q, p1)
            for op in self._gate_list(theta):
                if op[0] == "CNOT":
                    rho = rho[:, self.cnot_src][:, :, self.cnot_src]
                    for q in range(self.n):  # CNOT-chain noise approximated as local depolarising (p2) on every qubit
                        rho = self._rho_depol(rho, q, p2)
                else:
                    rho = self._rho_apply1(rho, op[2], op[1]); rho = self._rho_depol(rho, op[1], p1)
            probs = torch.diagonal(rho, dim1=1, dim2=2).real.clamp_min(0)
        else:
            psi = self.statevector(theta); probs = psi.real ** 2 + psi.imag ** 2
        probs = probs / probs.sum(1, keepdim=True)
        if shots and shots > 0:
            idx = torch.multinomial(probs, shots, replacement=True)
            counts = torch.zeros_like(probs).scatter_add_(1, idx, torch.ones_like(idx, dtype=probs.dtype))
            probs = counts / shots
        z = probs @ self.zsign
        if ro > 0:
            z = z * (1 - 2 * ro)  # symmetric readout flip probability ro
        return z


class Bottleneck(nn.Module):
    """pre-net 512->256->k, theta=(pi/2)tanh(h), middle block, post-net k->128->C"""

    def __init__(self, d, C, k=8, mid="vqc", n_layers=2, rot="ry", reupload=False, p=0.2):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, k))
        self.mid_kind = mid
        if mid == "vqc":
            self.mid = VQC(k, n_layers, rot, reupload)
        elif mid == "classical":  # Linear k->k + tanh (72 parameters for k=8) - the paper's control
            self.mid = nn.Sequential(nn.Linear(k, k), nn.Tanh())
        elif mid == "pm16":  # exactly parameter-matched: z = tanh(a*theta+b), 2k = 16 parameters
            self.a = nn.Parameter(torch.ones(k)); self.b = nn.Parameter(torch.zeros(k)); self.mid = None
        elif mid == "identity":  # no middle block: z = theta/(pi/2) = tanh(h)
            self.mid = None
        self.post = nn.Sequential(nn.Linear(k, 128), nn.ReLU(), nn.Dropout(p), nn.Linear(128, C))

    def mid_params(self):
        if self.mid_kind == "pm16":
            return 2 * self.a.numel()
        return 0 if self.mid is None else sum(p.numel() for p in self.mid.parameters())

    def forward(self, f):
        h = self.pre(f.float())
        theta = (math.pi / 2) * torch.tanh(h)
        if self.mid_kind == "vqc":
            z = self.mid(theta)
        elif self.mid_kind == "classical":
            z = self.mid(theta)
        elif self.mid_kind == "pm16":
            z = torch.tanh(self.a * theta + self.b)
        else:
            z = torch.tanh(h)
        return self.post(z)


class MLPHead(nn.Module):
    """Same pre/post-net widths but without the 8-dimensional bottleneck."""

    def __init__(self, d, C, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(128, C))

    def forward(self, f):
        return self.net(f.float())


class LinearHead(nn.Module):
    def __init__(self, d, C):
        super().__init__(); self.fc = nn.Linear(d, C)

    def forward(self, f):
        return self.fc(f.float())


def build_backbone(name, ft="34", pretrained=True):
    import torchvision.models as tvm
    W = (lambda w: w) if pretrained else (lambda w: None)
    if name in ("resnet18", "resnet50"):
        m = getattr(tvm, name)(weights=W("IMAGENET1K_V1"))
        d = m.fc.in_features; m.fc = nn.Identity()
        train_names = {"34": ["layer3", "layer4"], "4": ["layer4"], "all": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]}[ft]
        for n_, mod in m.named_children():
            req = n_ in train_names
            for p in mod.parameters():
                p.requires_grad = req
        m.frozen_modules = [mod for n_, mod in m.named_children() if n_ not in train_names]
        return m, d
    if name == "densenet121":
        m = tvm.densenet121(weights=W("IMAGENET1K_V1")); d = m.classifier.in_features; m.classifier = nn.Identity()
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=W("IMAGENET1K_V1")); d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=W("IMAGENET1K_V1")); d = m.classifier[2].in_features; m.classifier[2] = nn.Identity()
    elif name == "vit_b_16":
        m = tvm.vit_b_16(weights=W("IMAGENET1K_V1")); d = m.heads.head.in_features; m.heads = nn.Identity()
    elif name == "swin_t":
        m = tvm.swin_t(weights=W("IMAGENET1K_V1")); d = m.head.in_features; m.head = nn.Identity()
    elif name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=W("IMAGENET1K_V1")); d = m.classifier[0].in_features; m.classifier = nn.Identity()
    else:
        raise ValueError(name)
    m.frozen_modules = []  # competitors: whole network fine-tuned
    return m, d


class Net(nn.Module):
    def __init__(self, spec, C, pretrained=True):
        super().__init__()
        self.backbone, d = build_backbone(spec["backbone"], spec.get("ft", "34"), pretrained)
        h = spec["head"]
        if h == "linear":
            self.head = LinearHead(d, C)
        elif h == "mlp":
            self.head = MLPHead(d, C)
        else:  # quantum | classical | pm16 | identity
            mid = {"quantum": "vqc"}.get(h, h)
            self.head = Bottleneck(d, C, k=spec.get("qubits", 8), mid=mid, n_layers=spec.get("layers", 2),
                                   rot=spec.get("rot", "ry"), reupload=spec.get("reupload", False))
        self.amp = True

    def train(self, mode=True):
        super().train(mode)
        for m in getattr(self.backbone, "frozen_modules", []):
            m.eval()  # frozen BN statistics
        return self

    def forward(self, x):
        dev = x.device.type
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(self.amp and dev == "cuda")):
            f = self.backbone(x)
        return self.head(f.float())  # head always in fp32

    def param_groups(self, lr_bb, lr_head, wd):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        return [dict(params=bb, lr=lr_bb, weight_decay=wd), dict(params=list(self.head.parameters()), lr=lr_head, weight_decay=wd)]


# =============================================================================
# 5. METRICS
# =============================================================================
def compute_metrics(y, prob, groups=None, C=None):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
                                 precision_recall_fscore_support, confusion_matrix)
    y = np.asarray(y); prob = np.asarray(prob); C = C or prob.shape[1]
    pred = prob.argmax(1)
    out = dict(acc=100 * accuracy_score(y, pred), bal_acc=100 * balanced_accuracy_score(y, pred),
               macro_f1=100 * f1_score(y, pred, average="macro", labels=list(range(C)), zero_division=0), n=len(y))
    try:
        if C == 2:
            out["auc"] = roc_auc_score(y, prob[:, 1]) if len(np.unique(y)) == 2 else float("nan")
            tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
            out["sens"] = 100 * tp / max(1, (y == 1).sum()); out["spec"] = 100 * tn / max(1, (y == 0).sum())
        else:
            present = [c for c in range(C) if (y == c).any() and (y != c).any()]
            out["auc"] = float(np.mean([roc_auc_score((y == c).astype(int), prob[:, c]) for c in present]))
    except Exception:
        out["auc"] = float("nan")
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(C)), zero_division=0)
    out["per_class"] = dict(precision=(100 * p).tolist(), recall=(100 * r).tolist(), f1=(100 * f).tolist(), support=s.tolist())
    out["confusion"] = confusion_matrix(y, pred, labels=list(range(C))).tolist()
    if groups is not None:
        g = pd.DataFrame(dict(g=groups, ok=(pred == y)))
        out["patient_rr"] = 100 * g.groupby("g").ok.mean().mean()
    return out


# =============================================================================
# 6. TRAINING ENGINE (per-image runs)
# =============================================================================
DEFAULTS = dict(lr_bb=1e-4, lr_head=1e-3, wd=1e-4, bs=32, max_epochs=40, min_epochs=10, patience=10,
                lr_patience=3, kd_alpha=0.5, kd_T=4.0, workers=8)


def class_weights(labels, C):
    cnt = np.bincount(labels, minlength=C).astype(np.float64)
    w = np.where(cnt > 0, len(labels) / (C * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); P, Y, I = [], [], []
    for x, y, i in loader:
        x = x.to(dev, non_blocking=True)
        if x.dim() == 5:  # tiles [B,T,3,h,w]
            B, T = x.shape[:2]
            lo = model(x.flatten(0, 1)).view(B, T, -1).float().mean(1)
        else:
            lo = model(x).float()
        P.append(lo.cpu()); Y.append(y); I.append(i)
    return torch.cat(P), torch.cat(Y), torch.cat(I)


def kd_kl(student_logits, teacher_logits, T):
    return F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1), reduction="batchmean") * T * T


def fit(model, train_ds, val_ds, C, cfg, dev, fh, extra_loss=None, teacher=None):
    """Generic loop: AdamW, ReduceLROnPlateau on val balanced accuracy, early stopping,
    checkpoint = best val balanced accuracy (ties -> lower weighted val loss).
    extra_loss(model, step) -> scalar added to the loss of every step (replay etc.)"""
    from sklearn.metrics import balanced_accuracy_score
    model.to(dev)
    w = class_weights(train_ds.labels, C).to(dev)
    opt = torch.optim.AdamW(model.param_groups(cfg["lr_bb"], cfg["lr_head"], cfg["wd"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=cfg["lr_patience"])
    tl = make_loader(train_ds, cfg["bs"], True, cfg["workers"], cfg["seed"], drop_last=len(train_ds) > cfg["bs"])
    vl = make_loader(val_ds, cfg["bs"] * 2, False, cfg["workers"]) if val_ds is not None and len(val_ds) else None
    best = (-1, float("inf")); best_state = None; best_ep = 0; bad = 0; t0 = time.time()
    if teacher is not None:
        teacher.to(dev).eval()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train(); train_ds.epoch = ep; tot = 0; nb = 0
        for step, (x, y, _) in enumerate(tl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            lo = model(x).float()
            ce = F.cross_entropy(lo, y, weight=w)
            if teacher is not None:
                with torch.no_grad():
                    tlo = teacher(x).float()
                loss = (1 - cfg["kd_alpha"]) * ce + cfg["kd_alpha"] * kd_kl(lo, tlo, cfg["kd_T"])
            else:
                loss = ce
            if extra_loss is not None:
                loss = loss + extra_loss(model, step)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if vl is not None:
            P, Y, _ = predict(model, vl, dev)
            vbal = 100 * balanced_accuracy_score(Y.numpy(), P.argmax(1).numpy())
            vloss = F.cross_entropy(P.to(dev), Y.to(dev), weight=w).item()
        else:
            vbal, vloss = 0.0, tot / max(1, nb)
        sched.step(vbal)
        improved = (vbal > best[0] + 1e-9) or (abs(vbal - best[0]) <= 1e-9 and vloss < best[1])
        if improved:
            best = (vbal, vloss); best_state = copy.deepcopy(model.state_dict()); best_ep = ep; bad = 0
        else:
            bad += 1
        log(f"  ep {ep:02d} train_loss {tot / max(1, nb):.4f} val_bal_acc {vbal:.2f} val_loss {vloss:.4f}"
            f" lr {opt.param_groups[1]['lr']:.1e}{' *' if improved else ''} ({time.time() - t0:.0f}s)", fh)
        if ep >= cfg["min_epochs"] and bad >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return dict(best_val_bal_acc=best[0], best_val_loss=best[1], best_epoch=best_ep, epochs=ep,
                train_time_s=time.time() - t0, sec_per_epoch=(time.time() - t0) / ep)


# ---------------------------------------------------------------------------
def load_breakhis(work):
    df = pd.read_csv(os.path.join(work, "breakhis_index.csv"))
    return df, os.path.join(work, "breakhis_native_u8.npy")


def breakhis_subsets(df, task, mag, fold, split="patient"):
    d = df if task == "binary" else df[df.eight_ok == 1]
    if mag != "all":
        d = d[d.mag == int(mag)]
    lab = "binary" if task == "binary" else "eight"
    if split == "patient":
        te = d[d.fold == fold]; rest = d[d.fold != fold]
        va = rest[rest[f"val_in_fold{fold}"] == 1]; tr = rest[rest[f"val_in_fold{fold}"] == 0]
    else:  # image-level leaky split
        te = d[d.img_fold == fold]; rest = d[d.img_fold != fold]
        va = rest.sample(frac=0.15, random_state=fold); tr = rest.drop(va.index)
    if split == "patient":
        assert not (set(tr.patient) & set(te.patient)) and not (set(va.patient) & set(te.patient))
        assert not (set(tr.md5) & set(te.md5))
    return tr, va, te, lab


def stain_state_for(kind, cache, tr_idx, seed=0, n=40):
    if kind != "macenko":
        return None
    arr = np.load(cache, mmap_mode="r"); rng = np.random.RandomState(seed)
    pick = rng.choice(tr_idx, min(n, len(tr_idx)), replace=False)
    return Macenko([np.array(arr[i]) for i in pick]).state()


def run_name(spec):
    s = spec
    if s["kind"] == "train":
        h = s["head"]
        if h == "quantum":
            h += f"{s.get('qubits', 8)}L{s.get('layers', 2)}{s.get('rot', 'ry')}{'RU' if s.get('reupload') else ''}"
        parts = [s.get("dataset", "breakhis"), s["task"], str(s.get("mag", "na")), f"f{s['fold']}",
                 f"{s['backbone']}-{h}", "kd" if s.get("kd") else "nokd", s.get("preproc", "squash"),
                 s.get("stain", "none"), "ft" + s.get("ft", "34"), s.get("split", "patient"), f"s{s['seed']}"]
        if "kd_alpha" in s or "kd_T" in s:
            parts.append(f"a{s.get('kd_alpha', 0.5)}T{s.get('kd_T', 4.0)}")
    else:
        parts = ["cl", s["task"], s["method"], s.get("order", "fwd"), f"f{s['fold']}", s.get("head", "quantum"),
                 f"m{s.get('mem', 200)}", f"T{s.get('T', 4.0)}", f"lr{s.get('lam_r', 1.0)}", f"lk{s.get('lam_kd', 1.0)}",
                 f"ewc{s.get('ewc', 10.0)}", f"der{s.get('der_a', 0.3)}-{s.get('der_b', 0.5)}", s.get("sampling", "random"), f"s{s['seed']}"]
    return "_".join(str(p) for p in parts)


def teacher_spec(spec):
    t = dict(spec); t.update(backbone="resnet50", head="linear", kd=False)
    for k in ("qubits", "layers", "rot", "reupload", "kd_alpha", "kd_T", "teacher_group"):
        t.pop(k, None)
    return t


def cmd_train(a):
    spec = json.loads(a.spec) if a.spec.strip().startswith("{") else json.load(open(a.spec))
    cfg = dict(DEFAULTS); cfg.update(spec.get("cfg", {})); cfg["seed"] = spec["seed"]
    for k in ("kd_alpha", "kd_T"):
        if k in spec:
            cfg[k] = spec[k]
    if a.workers is not None:
        cfg["workers"] = a.workers
    out = os.path.join(a.results, spec["group"], run_name(spec)); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.json")) and not a.force:
        print("already done:", out); return
    fh = open(os.path.join(out, "log.txt"), "a"); jdump(spec, os.path.join(out, "spec.json"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(spec["seed"])
    if spec.get("dataset", "breakhis") == "breakhis":
        df, cache = load_breakhis(a.work)
        tr, va, te, lab = breakhis_subsets(df, spec["task"], spec["mag"], spec["fold"], spec.get("split", "patient"))
        C = 2 if spec["task"] == "binary" else 8
        gcol = "patient"
    else:  # folder dataset (HistoPoC)
        meta = json.load(open(os.path.join(a.work_folder, "meta.json")))
        df = pd.read_csv(os.path.join(a.work_folder, "index.csv")); cache = os.path.join(a.work_folder, "native_u8.npy")
        C = len(meta["classes"]); lab = "label"; gcol = "group"
        te = df[df.split == "test"]; trall = df[df.split != "test"]
        if (trall.split == "val").any():
            va = trall[trall.split == "val"]; tr = trall[trall.split == "train"]
        else:  # validation carved from training, grouped if groups exist
            rng = np.random.RandomState(spec["seed"])
            if meta.get("has_groups"):
                g = trall.group.unique(); rng.shuffle(g); vg = set(g[: max(1, int(0.15 * len(g)))])
                va = trall[trall.group.isin(vg)]; tr = trall[~trall.group.isin(vg)]
            else:
                vidx = np.concatenate([g.sample(frac=0.15, random_state=spec["seed"]).index.values for _, g in trall.groupby("label")])
                va = trall.loc[vidx]; tr = trall.drop(vidx)
    st = stain_state_for(spec.get("stain", "none"), cache, tr.cache_idx.values, spec["seed"])
    pp = spec.get("preproc", "squash")
    mk = lambda d, train: ImgDS(cache, d.cache_idx.values, d[lab].values, d[gcol].values, train, pp, spec.get("stain", "none"), st, spec["seed"])
    tr_ds, va_ds, te_ds = mk(tr, True), mk(va, False), mk(te, False)
    log(f"RUN {run_name(spec)} | train {len(tr)} img/{tr[gcol].nunique()} grp, val {len(va)}/{va[gcol].nunique()}, test {len(te)}/{te[gcol].nunique()}", fh)
    model = Net(spec, C, pretrained=not a.no_pretrained)
    teacher = None
    if spec.get("kd"):
        tdir = os.path.join(a.results, spec.get("teacher_group", spec["group"]), run_name(teacher_spec(spec)))
        if not os.path.exists(os.path.join(tdir, "done.json")):
            sys.exit("teacher not trained yet: " + tdir)
        teacher = Net(teacher_spec(spec), C, pretrained=False)
        teacher.load_state_dict(torch.load(os.path.join(tdir, "best.pt"), map_location="cpu"))
    info = fit(model, tr_ds, va_ds, C, cfg, dev, fh, teacher=teacher)
    torch.save(model.state_dict(), os.path.join(out, "best.pt"))
    tl = make_loader(te_ds, cfg["bs"] * 2, False, cfg["workers"])
    t0 = time.time(); P, Y, I = predict(model, tl, dev); infer_ms = 1000 * (time.time() - t0) / len(te_ds)
    prob = F.softmax(P, 1).numpy(); I = I.numpy()
    pr = pd.DataFrame(prob, columns=[f"p{c}" for c in range(C)])
    pr.insert(0, "y", Y.numpy()); pr.insert(0, "group", te[gcol].values[I]); pr.insert(0, "cache_idx", te.cache_idx.values[I])
    pr.to_csv(os.path.join(out, "test_preds.csv"), index=False)
    m = compute_metrics(Y.numpy(), prob, te[gcol].values[I], C)
    vP, vY, vI = predict(model, make_loader(va_ds, cfg["bs"] * 2, False, cfg["workers"]), dev) if len(va_ds) else (None, None, None)
    vm = compute_metrics(vY.numpy(), F.softmax(vP, 1).numpy(), va[gcol].values[vI.numpy()], C) if vP is not None else {}
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res = dict(spec=spec, test=m, val=vm, train=info, infer_ms_per_img=infer_ms,
               params_total=sum(p.numel() for p in model.parameters()), params_trainable=n_tr,
               params_head=sum(p.numel() for p in model.head.parameters()))
    jdump(res, os.path.join(out, "metrics.json"))
    log(f"TEST acc {m['acc']:.2f} bal {m['bal_acc']:.2f} f1 {m['macro_f1']:.2f} auc {m['auc']:.3f} | val bal {vm.get('bal_acc', float('nan')):.2f}", fh)
    jdump(dict(t=time.time()), os.path.join(out, "done.json"))


# =============================================================================
# 7. MAGNIFICATION-INCREMENTAL LEARNING (resumable per stage)
# =============================================================================
def sample_memory(labels, idxs, m, C, rng, groups=None, mode="random"):
    """class-balanced sample of m items; mode 'psr' cycles over patients."""
    by_c = defaultdict(list)
    for j, l in zip(idxs, labels):
        by_c[int(l)].append(j)
    present = [c for c in range(C) if by_c[c]]
    quota = {c: m // len(present) for c in present}
    for c in present[: m - sum(quota.values())]:
        quota[c] += 1
    # redistribute if a class is too small
    short = sum(max(0, quota[c] - len(by_c[c])) for c in present)
    for c in present:
        quota[c] = min(quota[c], len(by_c[c]))
    while short > 0:
        room = [c for c in present if len(by_c[c]) > quota[c]]
        if not room: break
        quota[room[rng.randint(len(room))]] += 1; short -= 1
    out = []
    gmap = dict(zip(idxs, groups)) if groups is not None else {}
    for c in present:
        pool = np.array(by_c[c])
        if mode == "psr" and groups is not None:  # patient-stratified: one image per patient per cycle
            byp = defaultdict(list)
            for j in rng.permutation(pool):
                byp[gmap[j]].append(j)
            pts = list(byp); rng.shuffle(pts); sel = []
            while len(sel) < quota[c]:
                for p_ in pts:
                    if byp[p_] and len(sel) < quota[c]:
                        sel.append(byp[p_].pop())
            out += sel
        else:
            out += list(rng.choice(pool, quota[c], replace=False))
    return out


class InfinitePerm(torch.utils.data.Sampler):
    """endless stream of indices: permutation after permutation of range(n)"""

    def __init__(self, n, seed):
        self.n, self.seed = n, seed

    def __iter__(self):
        g = torch.Generator(); g.manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.n, generator=g).tolist()

    def __len__(self):
        return 2 ** 31


def cmd_cl(a):
    spec = json.loads(a.spec) if a.spec.strip().startswith("{") else json.load(open(a.spec))
    cfg = dict(DEFAULTS); cfg.update(spec.get("cfg", {})); cfg["seed"] = spec["seed"]
    if a.workers is not None:
        cfg["workers"] = a.workers
    out = os.path.join(a.results, spec["group"], run_name(spec)); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.json")) and not a.force:
        print("already done:", out); return
    fh = open(os.path.join(out, "log.txt"), "a"); jdump(spec, os.path.join(out, "spec.json"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, cache = load_breakhis(a.work)
    task, fold, method = spec["task"], spec["fold"], spec["method"]
    C = 2 if task == "binary" else 8
    order = MAGS if spec.get("order", "fwd") == "fwd" else MAGS[::-1]
    sets = {m: breakhis_subsets(df, task, m, fold) for m in MAGS}
    lab = sets[40][3]
    mk = lambda d, train: ImgDS(cache, d.cache_idx.values, d[lab].values, d.patient.values, train, "squash", "none", None, spec["seed"])
    T, lam_r, lam_kd = spec.get("T", 4.0), spec.get("lam_r", 1.0), spec.get("lam_kd", 1.0)
    mspec = dict(backbone="resnet18", head=spec.get("head", "quantum"), ft="34")
    set_seed(spec["seed"])
    model = Net(mspec, C, pretrained=not a.no_pretrained).to(dev)

    def evaluate_all(model):
        row_te, row_va = {}, {}
        for m in MAGS:
            tr, va, te, _ = sets[m]
            for d, row in ((te, row_te), (va, row_va)):
                if len(d) == 0:
                    row[m] = None; continue
                P, Y, I = predict(model, make_loader(mk(d, False), cfg["bs"] * 2, False, cfg["workers"]), dev)
                row[m] = compute_metrics(Y.numpy(), F.softmax(P, 1).numpy(), d.patient.values[I.numpy()], C)
        return row_te, row_va

    state_path = os.path.join(out, "state.pt")
    st = torch.load(state_path, map_location="cpu", weights_only=False) if os.path.exists(state_path) else None
    R_te, R_va, memory, mem_logits, fisher, star, done_stages, infos = [], [], [], [], None, None, 0, []
    if st is not None:
        model.load_state_dict(st["model"]); R_te, R_va = st["R_te"], st["R_va"]; memory = st["memory"]
        mem_logits = st["mem_logits"]; fisher, star = st["fisher"], st["star"]; done_stages = st["done"]; infos = st["infos"]
        log(f"RESUME from stage {done_stages}", fh)
    rng = np.random.RandomState(spec["seed"] + 999 + done_stages)

    if method == "joint":
        if done_stages == 0:
            tr = pd.concat([sets[m][0] for m in MAGS]); va = pd.concat([sets[m][1] for m in MAGS])
            infos.append(fit(model, mk(tr, True), mk(va, False), C, cfg, dev, fh))
            rt, rv = evaluate_all(model); R_te.append(rt); R_va.append(rv); done_stages = 1
    else:
        for t, mag in enumerate(order):
            if t < done_stages:
                continue
            tr, va, te, _ = sets[mag]
            log(f"== stage {t + 1}/4: {mag}x  method={method}  train {len(tr)} val {len(va)}", fh)
            prev = None
            if t > 0 and method in ("lwf", "erkd"):
                prev = copy.deepcopy(model).eval()
                for p in prev.parameters():
                    p.requires_grad = False
            mem_df = df.set_index("cache_idx").loc[memory] if memory else None
            mem_ds = mk(mem_df.reset_index(), True) if memory else None
            mem_eval_ds = mk(mem_df.reset_index(), False) if memory else None
            w_mem = class_weights(mk(tr, True).labels, C).to(dev)
            replay_iter = {"it": None}

            def next_replay(ds):
                # one loader for the whole stage; it draws successive random permutations of the memory
                # (same sampling as re-shuffling every pass, but the worker processes start only once)
                if replay_iter["it"] is None:
                    replay_iter["it"] = iter(torch.utils.data.DataLoader(
                        ds, batch_size=cfg["bs"], sampler=InfinitePerm(len(ds), int(rng.randint(1e9))),
                        num_workers=max(1, cfg["workers"] // 2), pin_memory=True))
                return next(replay_iter["it"])

            extra = None
            if t > 0 and method in ("er", "erkd", "derpp") and memory:
                def extra(model, step, method=method):
                    xr, yr, ir = next_replay(mem_ds)
                    xr, yr = xr.to(dev), yr.to(dev)
                    lo = model(xr).float()
                    if method == "er":
                        return lam_r * F.cross_entropy(lo, yr, weight=w_mem)
                    if method == "erkd":
                        with torch.no_grad():
                            plo = prev(xr).float()
                        return lam_r * F.cross_entropy(lo, yr, weight=w_mem) + lam_kd * kd_kl(lo, plo, T)
                    # DER++: alpha*MSE to stored logits + beta*CE on a second replay batch
                    stored = torch.stack([mem_logits[int(k)] for k in ir]).to(dev)  # mem_ds item k == memory[k]
                    loss = spec.get("der_a", 0.3) * F.mse_loss(lo, stored)
                    xr2, yr2, _ = next_replay(mem_ds)
                    return loss + spec.get("der_b", 0.5) * F.cross_entropy(model(xr2.to(dev)).float(), yr2.to(dev), weight=w_mem)
            if t > 0 and method == "lwf":
                # LwF: distillation on the NEW images (handled by wrapping the dataset batch)
                pass
            if t > 0 and method == "ewc" and fisher is not None:
                lam = spec.get("ewc", 10.0)
                names = [n for n, p in model.named_parameters() if p.requires_grad]

                def extra(model, step):
                    pen = 0.0
                    for n, p in model.named_parameters():
                        if n in fisher:
                            pen = pen + (fisher[n].to(dev) * (p - star[n].to(dev)) ** 2).sum()
                    return lam / 2 * pen
            if method == "lwf" and t > 0:
                info = fit_lwf(model, prev, mk(tr, True), mk(va, False), C, cfg, dev, fh, spec.get("lam_kd", 1.0), T)
            else:
                info = fit(model, mk(tr, True), mk(va, False), C, cfg, dev, fh, extra_loss=extra)
            infos.append(info)
            # memory update (after the stage)
            if method in ("er", "erkd", "derpp"):
                new = sample_memory(tr[lab].values, tr.cache_idx.values, spec.get("mem", 200), C, rng,
                                    tr.patient.values, spec.get("sampling", "random"))
                new = [int(x) for x in new]
                if method == "derpp":
                    sub = df.set_index("cache_idx").loc[new].reset_index()
                    P, _, I = predict(model, make_loader(mk(sub, False), cfg["bs"] * 2, False, cfg["workers"]), dev)
                    order_i = np.argsort(I.numpy()); mem_logits += [P[k] for k in order_i]
                memory += new
            if method == "ewc":
                f_new = empirical_fisher(model, mk(tr, False), C, dev, class_weights(tr[lab].values, C).to(dev))
                fisher = f_new if fisher is None else {k: fisher[k] + f_new[k] for k in fisher}
                star = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            rt, rv = evaluate_all(model); R_te.append(rt); R_va.append(rv)
            log("   test acc after stage: " + " ".join(f"{m}x {rt[m]['acc']:.1f}" for m in MAGS), fh)
            done_stages = t + 1
            torch.save(dict(model=model.state_dict(), R_te=R_te, R_va=R_va, memory=memory, mem_logits=mem_logits,
                            fisher=fisher, star=star, done=done_stages, infos=infos), state_path + ".tmp"); os.replace(state_path + ".tmp", state_path)

    res = summarise_cl(R_te, R_va, order, method)
    res.update(spec=spec, infos=infos)
    jdump(res, os.path.join(out, "metrics.json"))
    log(f"FINAL test ACC {res['test']['ACC']:.2f} BWT {res['test'].get('BWT', float('nan')):.2f} FGT {res['test'].get('FGT', float('nan')):.2f} LA {res['test'].get('LA', float('nan')):.2f} | val ACC {res['val']['ACC']:.2f}", fh)
    jdump(dict(t=time.time()), os.path.join(out, "done.json"))
    if os.path.exists(state_path) and not a.keep_state:
        os.remove(state_path)


def fit_lwf(model, prev, tr_ds, va_ds, C, cfg, dev, fh, lam, T):
    # LwF = fit with teacher=prev but loss = CE + lam*KD (not the convex combination)
    cfg2 = dict(cfg)
    holder = {}

    def extra(m, step):
        return holder.pop("kd", 0.0)
    # implement via a forward hook that stores the KD term on the new batch
    def hook(mod, inp, outp):
        if mod.training:
            with torch.no_grad():
                plo = prev(inp[0]).float()
            holder["kd"] = lam * kd_kl(outp.float(), plo, T)
    hnd = model.register_forward_hook(hook)
    try:
        info = fit(model, tr_ds, va_ds, C, cfg2, dev, fh, extra_loss=extra)
    finally:
        hnd.remove()
    return info


def empirical_fisher(model, ds, C, dev, w):
    model.eval()
    fis = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters() if p.requires_grad}
    loader = make_loader(ds, 1, False, 4)
    n = 0
    for x, y, _ in loader:
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x.to(dev)).float(), y.to(dev), weight=w)
        loss.backward()
        for nme, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fis[nme] += p.grad.detach().cpu() ** 2
        n += 1
    return {k: v / max(1, n) for k, v in fis.items()}


def summarise_cl(R_te, R_va, order, method):
    res = {}
    for name, R in (("test", R_te), ("val", R_va)):
        if method == "joint":
            fin = [R[-1][m]["acc"] for m in MAGS if R[-1][m] is not None]
            res[name] = dict(ACC=float(np.mean(fin)), final={m: R[-1][m] for m in MAGS})
            continue
        A = np.array([[R[t][m]["acc"] if R[t][m] is not None else np.nan for m in order] for t in range(len(order))])
        N = len(order)
        ACC = np.nanmean(A[N - 1])
        BWT = np.nanmean([A[N - 1, j] - A[j, j] for j in range(N - 1)])
        FGT = np.nanmean([np.nanmax(A[:N - 1, j][j:]) - A[N - 1, j] for j in range(N - 1)])
        LA = np.nanmean([A[j, j] for j in range(N)])  # learning accuracy (plasticity)
        bal = np.nanmean([R[N - 1][m]["bal_acc"] for m in order if R[N - 1][m] is not None])
        f1 = np.nanmean([R[N - 1][m]["macro_f1"] for m in order if R[N - 1][m] is not None])
        rr = np.nanmean([R[N - 1][m].get("patient_rr", np.nan) for m in order if R[N - 1][m] is not None])
        res[name] = dict(ACC=float(ACC), BWT=float(BWT), FGT=float(FGT), LA=float(LA), final_bal_acc=float(bal),
                         final_macro_f1=float(f1), final_patient_rr=float(rr), matrix=A.tolist(), order=order,
                         final={m: R[N - 1][m] for m in MAGS})
    return res


# =============================================================================
# 8. EXPERIMENT GROUPS + PARALLEL RESUMABLE LAUNCHER
# =============================================================================
def per_mag_jobs(group, models, tasks=("binary", "eight"), mags=MAGS, folds=range(5), extra=None, dataset="breakhis", seeds=None):
    jobs = []
    for task in tasks:
        for mag in mags:
            for f in folds:
                for s in (seeds or [42 + f]):
                    for m in models:
                        sp = dict(kind="train", group=group, dataset=dataset, task=task, mag=mag, fold=f, seed=s,
                                  preproc="squash", stain="none", ft="34", split="patient")
                        sp.update(m)
                        if extra:
                            sp.update(extra)
                        jobs.append(sp)
    return jobs


TEACHER = dict(backbone="resnet50", head="linear", kd=False)
STUDENTS = dict(
    r18_linear=dict(backbone="resnet18", head="linear", kd=False),
    r18_mlp=dict(backbone="resnet18", head="mlp", kd=False),
    r18_identity=dict(backbone="resnet18", head="identity", kd=False),
    r18_pm16=dict(backbone="resnet18", head="pm16", kd=False),
    r18_classical=dict(backbone="resnet18", head="classical", kd=False),
    r18_quantum=dict(backbone="resnet18", head="quantum", kd=False),
    r18_classical_kd=dict(backbone="resnet18", head="classical", kd=True),
    r18_quantum_kd=dict(backbone="resnet18", head="quantum", kd=True),
    r18_pm16_kd=dict(backbone="resnet18", head="pm16", kd=True),
)


def group_jobs(g):
    """returns list of phases; each phase is a list of job specs (phase k+1 waits for phase k)"""
    if g == "components":
        return [per_mag_jobs(g, [TEACHER]), per_mag_jobs(g, list(STUDENTS.values()))]
    if g == "vqc":
        V = [dict(qubits=4, layers=2), dict(qubits=8, layers=1), dict(qubits=8, layers=4), dict(qubits=8, layers=2, rot="ryrz"),
             dict(qubits=8, layers=2, reupload=True), dict(qubits=8, layers=4, rot="ryrz", reupload=True)]
        return [per_mag_jobs(g, [dict(backbone="resnet18", head="quantum", kd=False, **v) for v in V])]
    if g == "backbones":
        B = ["densenet121", "efficientnet_b0", "mobilenet_v3_large", "convnext_tiny", "swin_t", "vit_b_16"]
        return [per_mag_jobs(g, [dict(backbone=b, head="linear", kd=False, ft="all") for b in B]
                             + [dict(backbone="resnet50", head="linear", kd=False, ft="all"),
                                dict(backbone="resnet18", head="linear", kd=False, ft="all")])]
    if g == "preproc":
        V = [dict(preproc="aspect"), dict(preproc="native"), dict(stain="macenko"), dict(stain="hedaug"),
             dict(preproc="aspect", stain="macenko")]
        jobs = []
        for v in V:
            for h in ("quantum", "classical"):
                jobs += per_mag_jobs(g, [dict(backbone="resnet18", head=h, kd=False, **v)])
        return [jobs]
    if g == "kd_sens":  # per-magnification distillation weight and temperature (teachers from `components`)
        V = [dict(kd_alpha=0.3), dict(kd_alpha=0.7), dict(kd_T=2.0), dict(kd_T=8.0)]
        return [per_mag_jobs(g, [dict(STUDENTS["r18_quantum_kd"], teacher_group="components", **v) for v in V])]
    if g == "selection":  # first-round configuration (layer4 only) for teacher and student
        return [per_mag_jobs(g, [dict(TEACHER, ft="4")]), per_mag_jobs(g, [dict(STUDENTS["r18_quantum_kd"], ft="4"),
                                                                           dict(STUDENTS["r18_classical_kd"], ft="4")])]
    if g == "histopoc":
        M = [TEACHER]
        return [per_mag_jobs(g, M, tasks=("folder",), mags=["na"], folds=[0], seeds=[0, 1, 2], dataset="histopoc"),
                per_mag_jobs(g, [STUDENTS[k] for k in ("r18_linear", "r18_mlp", "r18_classical", "r18_quantum",
                                                       "r18_classical_kd", "r18_quantum_kd")],
                             tasks=("folder",), mags=["na"], folds=[0], seeds=[0, 1, 2], dataset="histopoc")
                + per_mag_jobs(g, [dict(backbone=b, head="linear", kd=False, ft="all") for b in ("densenet121", "efficientnet_b0", "mobilenet_v3_large", "swin_t")],
                               tasks=("folder",), mags=["na"], folds=[0], seeds=[0, 1, 2], dataset="histopoc")]
    if g in ("cl_main", "cl_sens"):
        jobs = []
        base = dict(kind="cl", group=g, order="fwd", head="quantum", mem=200, T=4.0, lam_r=1.0, lam_kd=1.0, ewc=10.0,
                    der_a=0.3, der_b=0.5, sampling="random")
        if g == "cl_main":
            V = [dict(method="joint"), dict(method="ft"), dict(method="lwf"), dict(method="er"),
                 dict(method="erkd"), dict(method="erkd", head="classical")]
            V += [dict(method="ewc", ewc=v) for v in (0.1, 1.0, 3.0, 10.0, 100.0, 1000.0)]
            V += [dict(method="derpp", der_a=x, der_b=y) for x, y in ((0.1, 0.5), (0.3, 0.5), (0.5, 1.0))]
        else:
            V = [dict(method="erkd", mem=m) for m in (50, 100, 400)]
            V += [dict(method="erkd", T=t) for t in (1.0, 2.0, 8.0)]
            V += [dict(method="erkd", lam_r=v) for v in (0.5, 2.0)]
            V += [dict(method="erkd", lam_kd=v) for v in (0.0, 0.5, 2.0)]
            V += [dict(method="er", mem=m) for m in (50, 100, 400)]
            V += [dict(method="derpp", mem=m) for m in (50, 100, 400)]
        for task in ("binary", "eight"):
            for f in range(5):
                for v in V:
                    sp = dict(base); sp.update(v); sp.update(task=task, fold=f, seed=42 + f); jobs.append(sp)
        return [jobs]
    raise ValueError(g)


def cmd_run(a):
    phases = group_jobs(a.group)
    if a.smoke:  # 1 epoch, first 2 runs of every phase, separate results folder
        a.cfg = a.cfg or '{"max_epochs":1,"min_epochs":1}'; a.limit = a.limit or 2
    if a.cfg:
        for ph in phases:
            for j in ph:
                j.setdefault("cfg", {}).update(json.loads(a.cfg))
    if a.only:
        for ph in phases:
            ph[:] = [j for j in ph if all(str(j.get(k)) == v for k, v in (kv.split("=") for kv in a.only.split(",")))]
    if a.limit:
        phases = [ph[: a.limit] for ph in phases]
    gpus = [g for g in a.gpus.split(",") if g != ""] or [""]
    slots = [g for g in gpus for _ in range(a.per_gpu)]
    me = os.path.abspath(__file__)
    total = sum(len(p) for p in phases)
    log(f"group {a.group}: {total} runs in {len(phases)} phase(s), {len(slots)} parallel slots on GPUs {gpus}")
    os.makedirs(os.path.join(a.results, a.group), exist_ok=True)
    for pi, jobs in enumerate(phases):
        todo = [j for j in jobs if not os.path.exists(os.path.join(a.results, j["group"], run_name(j), "done.json"))]
        log(f"phase {pi + 1}: {len(jobs) - len(todo)} already done, {len(todo)} to run")
        running = {}
        while todo or running:
            for s in range(len(slots)):
                if s not in running and todo:
                    j = todo.pop(0)
                    cmd = [sys.executable, me, j["kind"], "--spec", json.dumps(j), "--work", a.work, "--results", a.results]
                    if a.work_folder:
                        cmd += ["--work_folder", a.work_folder]
                    if a.no_pretrained:
                        cmd += ["--no_pretrained"]
                    if a.workers is not None:
                        cmd += ["--workers", str(a.workers)]
                    env = dict(os.environ)
                    if slots[s] != "":
                        env["CUDA_VISIBLE_DEVICES"] = slots[s]
                    od = os.path.join(a.results, j["group"], run_name(j)); os.makedirs(od, exist_ok=True)
                    running[s] = (subprocess.Popen(cmd, env=env, stdout=open(os.path.join(od, "stdout.txt"), "a"), stderr=subprocess.STDOUT), j, time.time())
            time.sleep(2)
            for s, (p, j, t0) in list(running.items()):
                if p.poll() is not None:
                    ok = os.path.exists(os.path.join(a.results, j["group"], run_name(j), "done.json"))
                    nd = sum(os.path.exists(os.path.join(a.results, x["group"], run_name(x), "done.json")) for x in jobs)
                    log(f"[{nd}/{len(jobs)}] {'OK  ' if ok else 'FAIL'} {run_name(j)} ({time.time() - t0:.0f}s)"
                        + ("" if ok else f"  -> see {os.path.join(a.results, j['group'], run_name(j), 'stdout.txt')}"))
                    del running[s]
    log("group finished. Re-run the same command to retry failed runs (finished runs are skipped).")


# =============================================================================
# 9. NOISE / SHOT ANALYSIS OF THE QUANTUM HEAD (R2-C2)
# =============================================================================
def cmd_noise(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, cache = load_breakhis(a.work)
    settings = [dict(name="exact")]
    settings += [dict(name=f"shots{s}", shots=s) for s in (64, 256, 1024, 4096)]
    settings += [dict(name=f"depol{p}", p1=p, p2=p * 10) for p in (1e-4, 1e-3, 5e-3)]
    settings += [dict(name=f"readout{r}", ro=r) for r in (0.01, 0.03)]
    settings += [dict(name="nisq_like", p1=1e-3, p2=1e-2, ro=0.02, shots=1024)]
    rows = []
    out_csv = os.path.join(a.results, "noise", "noise_results.csv"); os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    done = set()
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv); rows = old.to_dict("records"); done = set(zip(old.run, old.setting, old.rep))
    for task in ("binary", "eight"):
        for mag in MAGS:
            for f in range(5):
                sp = dict(kind="train", group=a.source_group, dataset="breakhis", task=task, mag=mag, fold=f, seed=42 + f,
                          preproc="squash", stain="none", ft="34", split="patient", **STUDENTS["r18_quantum_kd"])
                rd = os.path.join(a.results, a.source_group, run_name(sp))
                if not os.path.exists(os.path.join(rd, "done.json")):
                    print("missing", rd); continue
                C = 2 if task == "binary" else 8
                model = Net(sp, C, pretrained=False); model.load_state_dict(torch.load(os.path.join(rd, "best.pt"), map_location="cpu"))
                model.to(dev).eval()
                _, _, te, lab = breakhis_subsets(df, task, mag, f)
                ds = ImgDS(cache, te.cache_idx.values, te[lab].values, te.patient.values, False)
                # backbone features once
                feats, Y = [], []
                with torch.no_grad():
                    for x, y, _ in make_loader(ds, 64, False, a.workers or 8):
                        x = x.to(dev)
                        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            feats.append(model.backbone(x).float())
                        Y.append(y)
                feats = torch.cat(feats); Y = torch.cat(Y).numpy()
                for s in settings:
                    reps = 1 if s.get("shots", 0) == 0 else a.reps
                    for r in range(reps):
                        if (run_name(sp), s["name"], r) in done:
                            continue
                        torch.manual_seed(r)
                        vqc = model.head.mid
                        vqc.noise = None if s["name"] == "exact" else {k: v for k, v in s.items() if k != "name"}
                        with torch.no_grad():
                            P = torch.cat([model.head(feats[i:i + a.chunk]) for i in range(0, len(feats), a.chunk)])
                        vqc.noise = None
                        m = compute_metrics(Y, F.softmax(P, 1).cpu().numpy(), te.patient.values, C)
                        rows.append(dict(run=run_name(sp), task=task, mag=mag, fold=f, setting=s["name"], rep=r,
                                         acc=m["acc"], bal_acc=m["bal_acc"], macro_f1=m["macro_f1"], auc=m["auc"]))
                        pd.DataFrame(rows).to_csv(out_csv, index=False)
                log(f"noise done: {run_name(sp)}")
    d = pd.DataFrame(rows)
    summ = d.groupby(["task", "mag", "setting"])[["acc", "bal_acc", "macro_f1", "auc"]].mean().reset_index()
    summ.to_csv(os.path.join(a.results, "noise", "noise_summary.csv"), index=False)
    print(summ.to_string())


# =============================================================================
# 10. REDESIGNED BACH EXTERNAL VALIDATION (R2-C5)
# =============================================================================
BACH_CLASSES = {"Normal": 0, "Benign": 0, "InSitu": 1, "Invasive": 1}


def bach_boxes(H, W, mag, fov, cap=48):
    """tile boxes (y, x, h, w).
    fov='native'  : 700x460-pixel tiles at BACH resolution (= the original design in the paper)
    fov='matched' : tiles covering the same PHYSICAL field of view as one BreaKHis image at `mag`
                    (BreaKHis um/px / BACH 0.42 um/px), then resampled -> physical-scale matching
    fov='whole'   : the whole image"""
    if fov == "whole":
        return [(0, 0, H, W)]
    if fov == "native":
        th, tw = NATIVE_H, NATIVE_W
    else:
        s = BREAKHIS_UM_PER_PX[mag] / BACH_UM_PER_PX
        th, tw = max(16, int(round(NATIVE_H * s))), max(16, int(round(NATIVE_W * s)))
    ny, nx = max(1, H // th), max(1, W // tw)
    while ny * nx > cap:  # evenly spaced subset for very small tiles (400x)
        ny, nx = max(1, ny - 1), max(1, nx - 1)
    ys = np.linspace(0, H - th, ny).astype(int); xs = np.linspace(0, W - tw, nx).astype(int)
    return [(int(y), int(x), th, tw) for y in ys for x in xs]


def cmd_bach(a):
    from PIL import Image
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, cache = load_breakhis(a.work)
    files = []
    for cls in BACH_CLASSES:
        for p in sorted(glob.glob(os.path.join(a.bach_root, "**", cls, "*.tif"), recursive=True)):
            files.append((p, cls))
    if not files:
        sys.exit("BACH images not found (expected <root>/.../{Normal,Benign,InSitu,Invasive}/*.tif)")
    BH, BW = 1536, 2048
    log(f"BACH: {len(files)} images")
    # ---- stain-normalised copies of BACH, made once (target = BreaKHis colour statistics) ----
    arr = np.load(cache, mmap_mode="r"); rng = np.random.RandomState(0)
    tgt = [np.array(arr[i]) for i in rng.choice(len(arr), 100, replace=False)]
    norms = {"none": None, "macenko": Macenko(tgt), "reinhard": Reinhard(tgt)}
    bc = {}
    for sname, nrm in norms.items():
        p_ = os.path.join(a.work, f"bach_{sname}_u8.npy"); okf = p_ + ".ok"
        if not os.path.exists(okf):
            mm = np.lib.format.open_memmap(p_, mode="w+", dtype=np.uint8, shape=(len(files), BH, BW, 3))
            for i, (p, _) in enumerate(files):
                im = Image.open(p).convert("RGB")
                if im.size != (BW, BH):
                    im = im.resize((BW, BH), Image.BILINEAR)
                im = np.asarray(im)
                mm[i] = im if nrm is None else nrm(im)
                if i % 50 == 0: log(f"  BACH cache {sname}: {i}/{len(files)}")
            mm.flush(); open(okf, "w").write("ok")
        bc[sname] = np.load(p_, mmap_mode="r")
    out_dir = os.path.join(a.results, "bach"); os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "bach_image_probs.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["model"], int(r["mag"]), int(r["fold"]), r["fov"], r["stain"]) for r in rows}
    mean = torch.tensor(IMNET_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(IMNET_STD, device=dev).view(1, 3, 1, 1)
    for model_key in a.models.split(","):
        mspec = STUDENTS[model_key] if model_key in STUDENTS else TEACHER
        for mag in MAGS:
            for f in range(5):
                sp = dict(kind="train", group=a.source_group, dataset="breakhis", task="binary", mag=mag, fold=f, seed=42 + f,
                          preproc="squash", stain="none", ft="34", split="patient", **mspec)
                rd = os.path.join(a.results, a.source_group, run_name(sp))
                if not os.path.exists(os.path.join(rd, "done.json")):
                    print("missing", rd); continue
                model = Net(sp, 2, pretrained=False); model.load_state_dict(torch.load(os.path.join(rd, "best.pt"), map_location="cpu"))
                model.to(dev).eval()
                for fov in ("native", "matched", "whole"):
                    boxes = bach_boxes(BH, BW, mag, fov)
                    for sname in norms:
                        if (model_key, mag, f, fov, sname) in done:
                            continue
                        for i, (p, cls) in enumerate(files):
                            img = torch.from_numpy(np.array(bc[sname][i])).to(dev).permute(2, 0, 1).float().unsqueeze(0) / 255
                            crops = [F.interpolate(img[:, :, y:y + h, x:x + w], size=(224, 224), mode="bilinear",
                                                   align_corners=False, antialias=True) for (y, x, h, w) in boxes]
                            x_ = (torch.cat(crops) - mean) / std
                            with torch.no_grad():
                                pr = F.softmax(model(x_).float(), 1)[:, 1].mean().item()
                            rows.append(dict(model=model_key, mag=mag, fold=f, fov=fov, stain=sname, file=os.path.basename(p),
                                             bach_class=cls, y=BACH_CLASSES[cls], p_malignant=pr, n_tiles=len(boxes),
                                             tile_px=f"{boxes[0][2]}x{boxes[0][3]}"))
                        pd.DataFrame(rows).to_csv(out_csv, index=False)
                        log(f"BACH {model_key} {mag}x fold{f} fov={fov}({len(boxes)} tiles of {boxes[0][2]}x{boxes[0][3]}) stain={sname} done")
    bach_summary(pd.DataFrame(rows), out_dir)


def bach_summary(d, out_dir):
    from sklearn.metrics import roc_auc_score
    res = []
    subsets = {"all4 (normal+benign vs in situ+invasive)": ["Normal", "Benign", "InSitu", "Invasive"],
               "benign vs invasive (labels present in BreaKHis)": ["Benign", "Invasive"],
               "normal+benign vs invasive": ["Normal", "Benign", "Invasive"]}
    for (m, mag, f, fov, st), g in d.groupby(["model", "mag", "fold", "fov", "stain"]):
        for sname, cl in subsets.items():
            h = g[g.bach_class.isin(cl)]
            y = h.y.values; p = h.p_malignant.values; pred = (p >= 0.5).astype(int)
            sens = 100 * ((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum())
            spec = 100 * ((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum())
            res.append(dict(model=m, mag=mag, fold=f, fov=fov, stain=st, subset=sname, acc=100 * (pred == y).mean(),
                            bal_acc=(sens + spec) / 2, sens=sens, spec=spec, auc=roc_auc_score(y, p)))
        for cls in BACH_CLASSES:
            h = g[g.bach_class == cls]
            res.append(dict(model=m, mag=mag, fold=f, fov=fov, stain=st, subset=f"called malignant: {cls}",
                            acc=100 * (h.p_malignant >= 0.5).mean()))
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out_dir, "bach_per_fold.csv"), index=False)
    agg = r.groupby(["model", "subset", "fov", "stain", "mag"]).agg(["mean", "std"]).drop(columns=["fold"], level=0)
    agg.to_csv(os.path.join(out_dir, "bach_summary.csv"))
    print(agg.round(2).to_string())


# =============================================================================
# 11. COMPUTATIONAL COMPLEXITY (R4-C5)
# =============================================================================
def cmd_complexity(a):
    from torch.utils.flop_counter import FlopCounterMode
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = {"ResNet-18 + linear": dict(backbone="resnet18", head="linear"),
               "ResNet-18 + MLP (no bottleneck)": dict(backbone="resnet18", head="mlp"),
               "ResNet-18 + bottleneck, no middle block": dict(backbone="resnet18", head="identity"),
               "ResNet-18 + 16-param classical (pm16)": dict(backbone="resnet18", head="pm16"),
               "ResNet-18 + classical 8->8 tanh (72 p)": dict(backbone="resnet18", head="classical"),
               "ResNet-18 + VQC 4q L2": dict(backbone="resnet18", head="quantum", qubits=4),
               "ResNet-18 + VQC 8q L2 (proposed)": dict(backbone="resnet18", head="quantum"),
               "ResNet-18 + VQC 8q L4 RY+RZ re-upload": dict(backbone="resnet18", head="quantum", layers=4, rot="ryrz", reupload=True),
               "ResNet-50 teacher": dict(backbone="resnet50", head="linear"),
               "DenseNet-121": dict(backbone="densenet121", head="linear", ft="all"),
               "EfficientNet-B0": dict(backbone="efficientnet_b0", head="linear", ft="all"),
               "MobileNetV3-L": dict(backbone="mobilenet_v3_large", head="linear", ft="all"),
               "ConvNeXt-T": dict(backbone="convnext_tiny", head="linear", ft="all"),
               "Swin-T": dict(backbone="swin_t", head="linear", ft="all"),
               "ViT-B/16": dict(backbone="vit_b_16", head="linear", ft="all")}
    rows = []
    for name, sp in configs.items():
        for C in (2, 8):
            m = Net(sp, C, pretrained=False).to(dev).eval(); m.amp = False
            x1 = torch.randn(1, 3, 224, 224, device=dev)
            with FlopCounterMode(display=False) as fc:
                m(x1)
            flops = fc.get_total_flops()
            with torch.no_grad():
                fdim = m.backbone(x1).shape[1]
            with FlopCounterMode(display=False) as fch:
                m.head(torch.randn(1, fdim, device=dev))
            hflops = fch.get_total_flops()
            def bench(bs, reps):
                x = torch.randn(bs, 3, 224, 224, device=dev)
                with torch.no_grad():
                    for _ in range(3): m(x)
                    if dev.type == "cuda": torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(reps): m(x)
                    if dev.type == "cuda": torch.cuda.synchronize()
                return 1000 * (time.time() - t0) / reps / bs
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            lat1 = bench(1, a.reps); lat32 = bench(32, max(3, a.reps // 4))
            mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
            mid = m.head.mid_params() if isinstance(m.head, Bottleneck) else 0
            rows.append(dict(model=name, classes=C, params_total=sum(p.numel() for p in m.parameters()),
                             params_trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                             params_head=sum(p.numel() for p in m.head.parameters()), params_middle_block=mid,
                             GFLOPs=flops / 1e9, head_FLOPs=hflops, ms_per_img_bs1=lat1, ms_per_img_bs32=lat32, peak_mem_MB=mem))
            log(f"{name} C={C}: {rows[-1]['GFLOPs']:.2f} GFLOPs, {lat1:.2f} ms/img (bs1)")
    # analytic cost of exact simulation (multiply-adds per sample) for the VQC alone
    for n in (4, 8, 12, 16, 20):
        L = 2
        sv = (n * 2 ** n) * 4 * (L + 1) + 2 ** n * n  # 2x2 gate per qubit per layer + Z expectations
        rows.append(dict(model=f"analytic: exact state-vector VQC, n={n}, L={L}", classes=np.nan,
                         GFLOPs=2 * sv / 1e9, params_middle_block=n * L, head_FLOPs=2 * sv))
    out = os.path.join(a.results, "complexity"); os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "complexity.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string())


# =============================================================================
# 12. FIGURES (R4-C6 example images, R4-C9 preprocessing stages)
# =============================================================================
def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    df, cache = load_breakhis(a.work); arr = np.load(cache, mmap_mode="r")
    out = os.path.join(a.results, "figures"); os.makedirs(out, exist_ok=True)
    names = dict(A="Adenosis", F="Fibroadenoma", PT="Phyllodes tumor", TA="Tubular adenoma", DC="Ductal carcinoma",
                 LC="Lobular carcinoma", MC="Mucinous carcinoma", PC="Papillary carcinoma")
    # Fig A: one patient per subtype, all four magnifications
    fig, ax = plt.subplots(8, 4, figsize=(10, 17))
    rng = np.random.RandomState(0)
    for r, s in enumerate(SUBTYPES):
        d = df[(df.subtype == s) & (df.eight_ok == 1)]
        pat = d.groupby("patient").mag.nunique(); pat = pat[pat == 4].index
        pid = rng.choice(pat)
        for c, m in enumerate(MAGS):
            e = d[(d.patient == pid) & (d.mag == m)].iloc[0]
            ax[r, c].imshow(arr[e.cache_idx]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0: ax[r, c].set_title(f"{m}×", fontsize=12)
            if c == 0: ax[r, c].set_ylabel(f"{names[s]}\n({'benign' if r < 4 else 'malignant'})", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_examples_subtypes_mags.png"), dpi=300); plt.close()
    # Fig B: preprocessing stages
    e = df[(df.subtype == "DC") & (df.mag == 200)].iloc[0]; img = np.array(arr[e.cache_idx])
    tr = df[(df.fold != 0) & (df.mag == 200)]
    mac = Macenko([np.array(arr[i]) for i in rng.choice(tr.cache_idx.values, 40, replace=False)])
    r2 = np.random.RandomState(3)
    panels = [("(a) original 700×460", img), ("(b) resized 256×256 (paper)", resize_np(img, 256, 256)),
              ("(c) aspect kept 256×390", resize_np(img, 256, 390))]
    y, x, h, w = rrc_params(256, 256, r2)
    crop = resize_np(np.ascontiguousarray(resize_np(img, 256, 256)[y:y + h, x:x + w]), 224, 224)
    panels += [("(d) random resized crop 224", crop), ("(e) flip/rot90 + colour jitter", color_jitter(geo_aug(crop, r2), r2)),
               ("(f) HED stain augmentation", hed_augment(crop, r2)), ("(g) Macenko-normalised", mac(img)),
               ("(h) native 224 tile", native_tiles(img)[0])]
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.5))
    for k, (t, im) in enumerate(panels):
        A = ax.flat[k]; A.imshow(im); A.set_title(t, fontsize=10); A.set_xticks([]); A.set_yticks([])
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_preprocessing_stages.png"), dpi=300); plt.close()
    log("figures written to " + out)


# =============================================================================
# 13. ANALYSIS: all tables
# =============================================================================
def paired_t(a_, b_):
    from scipy import stats
    d = np.asarray(a_) - np.asarray(b_); n = len(d)
    if n < 2 or np.allclose(d, d[0]):
        return dict(diff=float(np.mean(d)), lo=float("nan"), hi=float("nan"), p=float("nan"), n=n)
    t = stats.ttest_rel(a_, b_); se = d.std(ddof=1) / math.sqrt(n); q = stats.t.ppf(0.975, n - 1)
    return dict(diff=float(d.mean()), lo=float(d.mean() - q * se), hi=float(d.mean() + q * se), p=float(t.pvalue), n=n)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


def cluster_bootstrap(preds_a, preds_b, metric="bal_acc", B=10000, seed=0):
    """paired patient-cluster bootstrap on pooled out-of-fold predictions"""
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    fn = balanced_accuracy_score if metric == "bal_acc" else accuracy_score
    m = preds_a.merge(preds_b, on=["cache_idx", "group", "y"], suffixes=("_a", "_b"))
    pa = m.filter(regex="^p\\d+_a$").values.argmax(1); pb = m.filter(regex="^p\\d+_b$").values.argmax(1); y = m.y.values
    groups = m.group.values; ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
    obs = 100 * (fn(y, pa) - fn(y, pb)); rng = np.random.RandomState(seed); bs = []
    for _ in range(B):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug), replace=True)])
        bs.append(100 * (fn(y[idx], pa[idx]) - fn(y[idx], pb[idx])))
    bs = np.array(bs)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=obs, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(min(1, p)))


def collect_train(results, group):
    rows = []
    for mf in glob.glob(os.path.join(results, group, "*", "metrics.json")):
        r = json.load(open(mf)); s = r["spec"]
        if s.get("kind") != "train":
            continue
        h = s["head"]
        if h == "quantum":
            h += f"-{s.get('qubits', 8)}q-L{s.get('layers', 2)}-{s.get('rot', 'ry')}{'-reupload' if s.get('reupload') else ''}"
        model = f"{s['backbone']}+{h}{'+KD' if s.get('kd') else ''}"
        if "kd_alpha" in s or "kd_T" in s:
            model += f"(alpha={s.get('kd_alpha', 0.5)},T={s.get('kd_T', 4.0)})"
        rows.append(dict(run=os.path.basename(os.path.dirname(mf)), group=group, model=model, task=s["task"], mag=s.get("mag"),
                         fold=s["fold"], seed=s["seed"], preproc=s.get("preproc"), stain=s.get("stain"), ft=s.get("ft"),
                         acc=r["test"]["acc"], bal_acc=r["test"]["bal_acc"], macro_f1=r["test"]["macro_f1"],
                         auc=r["test"]["auc"], patient_rr=r["test"].get("patient_rr"), sens=r["test"].get("sens"),
                         spec=r["test"].get("spec"), val_bal_acc=r["val"].get("bal_acc"), epochs=r["train"]["epochs"],
                         sec_per_epoch=r["train"]["sec_per_epoch"], infer_ms=r["infer_ms_per_img"],
                         params_trainable=r["params_trainable"], params_total=r["params_total"],
                         per_class_f1=r["test"]["per_class"]["f1"], per_class_rec=r["test"]["per_class"]["recall"],
                         per_class_prec=r["test"]["per_class"]["precision"]))
    return pd.DataFrame(rows)


def msd(x):
    return f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}" if len(x) > 1 else f"{np.mean(x):.1f}"


def table_per_mag(d, keys=("model", "preproc", "stain", "ft")):
    out = []
    for k, g in d.groupby(["task", "mag"] + list(keys)):
        row = dict(zip(["task", "mag"] + list(keys), k)); row["n_folds"] = len(g)
        for m in ("acc", "bal_acc", "macro_f1", "auc", "patient_rr"):
            if g[m].notna().any():
                row[m] = (f"{g[m].mean():.3f} ± {g[m].std(ddof=1):.3f}" if m == "auc" else msd(g[m]))
        out.append(row)
    return pd.DataFrame(out)


def compare_models(d, a_model, b_model, metric="bal_acc", by=("task", "mag"), extra_keys=("preproc", "stain", "ft")):
    rows = []
    for k, g in d.groupby(list(by)):
        A = g[g.model == a_model].set_index("fold")[metric]; Bm = g[g.model == b_model].set_index("fold")[metric]
        common = A.index.intersection(Bm.index)
        if len(common) < 2:
            continue
        r = paired_t(A.loc[common].values, Bm.loc[common].values); r.update(dict(zip(by, k)), A=a_model, B=b_model, metric=metric)
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t.p.fillna(1).values)
    return t


def cmd_analyze(a):
    R = a.results; T = os.path.join(R, "tables"); os.makedirs(T, exist_ok=True)
    def save(df_, name):
        df_.to_csv(os.path.join(T, name + ".csv"), index=False)
        with open(os.path.join(T, name + ".md"), "w") as fh:
            fh.write(df_.to_markdown(index=False) if len(df_) else "(no results yet)")
        print(f"\n### {name}\n" + (df_.to_string(index=False) if len(df_) else "(no results yet)"))

    # ---- components / vqc / backbones / preproc ----
    for g in ("components", "vqc", "backbones", "preproc", "selection", "kd_sens"):
        d = collect_train(R, g)
        if len(d):
            save(table_per_mag(d), f"{g}_per_mag")
            # magnification-averaged per fold, then mean ± SD
            avg = d.groupby(["task", "model", "preproc", "stain", "ft", "fold"])[["acc", "bal_acc", "macro_f1", "auc"]].mean().reset_index()
            t = avg.groupby(["task", "model", "preproc", "stain", "ft"]).agg(lambda x: msd(x) if x.name != "auc" else f"{x.mean():.3f}").reset_index().drop(columns="fold")
            save(t, f"{g}_mag_averaged")
    d = collect_train(R, "components")
    if len(d):
        base = pd.concat([d, collect_train(R, "vqc"), collect_train(R, "preproc")])  # backbones excluded: its resnet18+linear (ft=all) would duplicate the components model name
        base = base[(base.preproc == "squash") & (base.stain == "none")]
        comps = []
        Q = "resnet18+quantum-8q-L2-ry"
        for other in ["resnet18+classical", "resnet18+pm16", "resnet18+identity", "resnet18+mlp", "resnet18+linear"]:
            comps.append(compare_models(base, Q, other))
        comps.append(compare_models(base, Q + "+KD", "resnet18+classical+KD"))
        comps.append(compare_models(base, Q + "+KD", Q))
        comps.append(compare_models(base, "resnet18+classical+KD", "resnet18+classical"))
        save(pd.concat(comps), "components_paired_tests_fold_level")
        # patient-cluster bootstrap: quantum+KD vs classical+KD (pooled out-of-fold predictions)
        rows = []
        for task in ("binary", "eight"):
            for mag in MAGS:
                pa, pb = [], []
                for f in range(5):
                    for model, lst in ((STUDENTS["r18_quantum_kd"], pa), (STUDENTS["r18_classical_kd"], pb)):
                        sp = dict(kind="train", group="components", dataset="breakhis", task=task, mag=mag, fold=f, seed=42 + f,
                                  preproc="squash", stain="none", ft="34", split="patient", **model)
                        p = os.path.join(R, "components", run_name(sp), "test_preds.csv")
                        if os.path.exists(p): lst.append(pd.read_csv(p))
                if len(pa) == 5 and len(pb) == 5:
                    r = cluster_bootstrap(pd.concat(pa), pd.concat(pb), "bal_acc", a.boot)
                    r.update(task=task, mag=mag, A="quantum+KD", B="classical+KD", metric="bal_acc"); rows.append(r)
        if rows:
            t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values); save(t, "components_cluster_bootstrap_qkd_vs_ckd")

    # ---- nested validation-only selection (R3-C6) ----
    s = pd.concat([collect_train(R, "components"), collect_train(R, "selection")])
    if len(s) and (s.ft == "4").any():
        rows = []
        for model in ("resnet18+quantum-8q-L2-ry+KD", "resnet18+classical+KD"):
            for task in ("binary", "eight"):
                for mag in MAGS:
                    g = s[(s.model == model) & (s.task == task) & (s.mag == mag) & (s.preproc == "squash") & (s.stain == "none")]
                    for f in range(5):
                        h = g[g.fold == f]
                        if set(h.ft) >= {"4", "34"}:
                            pick = h.sort_values("val_bal_acc", ascending=False).iloc[0]
                            rows.append(dict(model=model, task=task, mag=mag, fold=f, selected_ft=pick.ft,
                                             test_bal_acc_selected=pick.bal_acc, test_acc_selected=pick.acc,
                                             test_bal_acc_ft34=h[h.ft == "34"].bal_acc.iloc[0], test_bal_acc_ft4=h[h.ft == "4"].bal_acc.iloc[0],
                                             test_acc_ft34=h[h.ft == "34"].acc.iloc[0], test_acc_ft4=h[h.ft == "4"].acc.iloc[0]))
        n = pd.DataFrame(rows)
        if len(n):
            save(n, "nested_selection_per_fold")
            summ = n.groupby(["model", "task"]).agg(
                acc_fixed_final=("test_acc_ft34", "mean"), acc_first_round=("test_acc_ft4", "mean"), acc_nested=("test_acc_selected", "mean"),
                bal_fixed_final=("test_bal_acc_ft34", "mean"), bal_first_round=("test_bal_acc_ft4", "mean"),
                bal_nested=("test_bal_acc_selected", "mean"), frac_ft34_selected=("selected_ft", lambda x: (x == "34").mean())).reset_index()
            save(summ.round(2), "nested_selection_summary")

    # ---- continual learning ----
    for g in ("cl_main", "cl_sens"):
        rows = []
        for mf in glob.glob(os.path.join(R, g, "*", "metrics.json")):
            r = json.load(open(mf)); sp = r["spec"]
            rows.append(dict(group=g, method=sp["method"], head=sp.get("head"), task=sp["task"], fold=sp["fold"], mem=sp.get("mem"),
                             T=sp.get("T"), lam_r=sp.get("lam_r"), lam_kd=sp.get("lam_kd"), ewc=sp.get("ewc"),
                             der=f"{sp.get('der_a')}/{sp.get('der_b')}", ACC=r["test"]["ACC"], BWT=r["test"].get("BWT"),
                             FGT=r["test"].get("FGT"), LA=r["test"].get("LA"), F1=r["test"].get("final_macro_f1"),
                             RR=r["test"].get("final_patient_rr"), val_ACC=r["val"]["ACC"]))
        d = pd.DataFrame(rows)
        if not len(d):
            continue
        d["config"] = d.apply(lambda x: f"{x.method}|{x['head']}|m{x.mem}|T{x['T']}|lr{x.lam_r}|lkd{x.lam_kd}" +
                              (f"|ewc{x.ewc}" if x.method == "ewc" else "") + (f"|der{x.der}" if x.method == "derpp" else ""), axis=1)
        d.to_csv(os.path.join(T, f"{g}_all_runs.csv"), index=False)
        t = d.groupby(["task", "config"]).agg(n=("fold", "size"), ACC=("ACC", msd), BWT=("BWT", msd), FGT=("FGT", msd),
                                              LA=("LA", msd), F1=("F1", msd), RR=("RR", msd), val_ACC=("val_ACC", "mean")).reset_index()
        save(t, f"{g}_summary")
    # validation-only selection for every method family (mean over both tasks and folds), then test
    d = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(T, "cl_*_all_runs.csv"))]) if glob.glob(os.path.join(T, "cl_*_all_runs.csv")) else pd.DataFrame()
    if len(d):
        d["family"] = d.method + "|" + d["head"].astype(str)
        sel = d.groupby(["family", "config"]).val_ACC.mean().reset_index().sort_values("val_ACC", ascending=False).groupby("family").head(1)
        save(sel, "cl_validation_selected_configs")
        chosen = d[d.config.isin(sel.config)]
        rows = []
        ref = chosen[chosen.family == "ft|quantum"]
        for (fam, task), g in chosen.groupby(["family", "task"]):
            row = dict(family=fam, config=g.config.iloc[0], task=task, ACC=msd(g.ACC), BWT=msd(g.BWT.dropna()) if g.BWT.notna().any() else "–",
                       FGT=msd(g.FGT.dropna()) if g.FGT.notna().any() else "–", LA=msd(g.LA.dropna()) if g.LA.notna().any() else "–")
            r_ = ref[ref.task == task].set_index("fold"); g_ = g.set_index("fold"); c = g_.index.intersection(r_.index)
            if fam != "ft|quantum" and len(c) > 1:
                pt = paired_t(g_.loc[c].ACC.values, r_.loc[c].ACC.values); row.update(dACC_vs_ft=round(pt["diff"], 2), p_vs_ft=round(pt["p"], 4))
            rows.append(row)
        save(pd.DataFrame(rows), "cl_tuned_methods_test")

    # ---- HistoPoC ----
    d = collect_train(R, "histopoc")
    if len(d):
        t = d.groupby("model").agg(n=("seed", "size"), acc=("acc", msd), bal_acc=("bal_acc", msd), macro_f1=("macro_f1", msd),
                                   auc=("auc", lambda x: f"{x.mean():.3f} ± {x.std(ddof=1):.3f}")).reset_index()
        save(t, "histopoc_summary")
        pc = []
        for m, g in d.groupby("model"):
            P = np.array(g.per_class_prec.tolist()); Rc = np.array(g.per_class_rec.tolist()); Fc = np.array(g.per_class_f1.tolist())
            for c in range(P.shape[1]):
                pc.append(dict(model=m, cls=c, precision=msd(P[:, c]), recall=msd(Rc[:, c]), f1=msd(Fc[:, c])))
        save(pd.DataFrame(pc), "histopoc_per_class")
    log("tables written to " + T)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--work", default="work"); p.add_argument("--results", default="results")
        p.add_argument("--work_folder", default=None); p.add_argument("--workers", type=int, default=None)
        p.add_argument("--no_pretrained", action="store_true", help="debug only")
    p = sub.add_parser("prepare"); common(p); p.add_argument("--breakhis_root", required=True)
    p.add_argument("--split_csv", default=None, help="existing patient split (columns: patient, fold[, val_in_fold0..4])")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("prepare_folder"); common(p); p.add_argument("--root", required=True)
    p.add_argument("--group_regex", default=None, help="regex with one group extracting the patient/case id from file names")
    p.add_argument("--size", type=int, default=224)
    p = sub.add_parser("run"); common(p); p.add_argument("--group", required=True)
    p.add_argument("--gpus", default="0"); p.add_argument("--per_gpu", type=int, default=2)
    p.add_argument("--cfg", default=None, help='override training settings, e.g. \'{"max_epochs":1,"min_epochs":1}\' for a smoke test')
    p.add_argument("--only", default=None, help="filter runs, e.g. task=eight,mag=40,fold=0")
    p.add_argument("--limit", type=int, default=0, help="run only the first N runs of every phase (smoke test)")
    p.add_argument("--smoke", action="store_true", help="quick installation check: 1 epoch, 2 runs per phase")
    for name in ("train", "cl"):
        p = sub.add_parser(name); common(p); p.add_argument("--spec", required=True); p.add_argument("--force", action="store_true")
        p.add_argument("--keep_state", action="store_true")
    p = sub.add_parser("noise"); common(p); p.add_argument("--source_group", default="components")
    p.add_argument("--reps", type=int, default=5); p.add_argument("--chunk", type=int, default=64)
    p = sub.add_parser("bach"); common(p); p.add_argument("--bach_root", required=True)
    p.add_argument("--source_group", default="components"); p.add_argument("--models", default="r18_quantum_kd,r18_classical_kd")
    p = sub.add_parser("complexity"); common(p); p.add_argument("--reps", type=int, default=50)
    p = sub.add_parser("figures"); common(p)
    p = sub.add_parser("analyze"); common(p); p.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "prepare_folder": cmd_prepare_folder, "run": cmd_run, "train": cmd_train, "cl": cmd_cl,
     "noise": cmd_noise, "bach": cmd_bach, "complexity": cmd_complexity, "figures": cmd_figures, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
