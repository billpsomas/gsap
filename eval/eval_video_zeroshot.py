#!/usr/bin/env python3
"""
Zero-shot video evaluation for CLIP-based models (frame-averaging).

Classification datasets:
  ucf101  — 101 classes, 1 673 val videos  (pre-extracted 16-frame WDS tars)
  k600    — 600 classes, ~29 739 val MP4s  (flat dir + CSV, single center frame)
  k400    — 400 classes, ~19 906 val MP4s  (flat dir + CSV, single center frame)
  k700    — 700 classes, ~33 966 val MP4s  (class-organized dirs, single center frame)
  hmdb51  —  51 classes,  ~6 766 val AVIs  (class-organized dirs, single center frame)

Video-text retrieval datasets:
  msrvtt      — 2 990 test MP4s, 20 captions/video  (AlexZigma/msr-vtt on HuggingFace)
  msvd        —   670 test AVIs, ~41 captions/video  (Blazewild/MSVD_yt_videos on HuggingFace)
  activitynet — ~4 917 YouTube MP4s, paragraph per video  (ActivityNet Captions val_1)

Output: JSON at --output_dir/<dataset>/<run_name>.json

Usage:
  python eval_video_zeroshot.py --run_name vitb32_sgap_seed1 \\
      --checkpoint /path/epoch_5.pt --dataset ucf101
  python eval_video_zeroshot.py --run_name vitb32_openai_pretrained \\
      --pretrained openai --dataset msrvtt
"""

import argparse
import concurrent.futures
import glob
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import open_clip

# ── dataset paths ──────────────────────────────────────────────────────────────
# Set VIDEO_ROOT to the folder that holds the datasets below (or override any single path with its own variable).
_ROOT = os.environ.get("VIDEO_ROOT", "datasets/video")
UCF101_WDS_DIR = os.environ.get("UCF101_WDS_DIR", f"{_ROOT}/ucf101_video_16frames_wds")   # pre-extracted 16-frame WDS tars
UCF101_VAL_DIR = os.environ.get("UCF101_VAL_DIR", f"{_ROOT}/ucf101/val")
K600_VAL_DIR = os.environ.get("K600_VAL_DIR", f"{_ROOT}/kinetics/k600/val")               # flat val dir + CSV
K600_CSV     = os.environ.get("K600_CSV", f"{_ROOT}/kinetics/k600/k600_val.csv")
K400_VAL_DIR = os.environ.get("K400_VAL_DIR", f"{_ROOT}/kinetics/k400/val")
K400_CSV     = os.environ.get("K400_CSV", f"{_ROOT}/kinetics/k400/k400_val.csv")
K700_VAL_DIR = os.environ.get("K700_VAL_DIR", f"{_ROOT}/kinetics/k700/val")
K700_CSV     = os.environ.get("K700_CSV", f"{_ROOT}/kinetics/k700/k700_val.csv")
HMDB51_DIR   = os.environ.get("HMDB51_DIR", f"{_ROOT}/hmdb51/HMDB51")                     # Kaggle easonlll/hmdb51: pre-extracted JPEGs

MSRVTT_DIR   = os.environ.get("MSRVTT_DIR", f"{_ROOT}/msrvtt")                            # AlexZigma/msr-vtt on Hugging Face
MSVD_DIR     = os.environ.get("MSVD_DIR", f"{_ROOT}/msvd")                                # Blazewild/MSVD_yt_videos on Hugging Face
ACTNET_DIR   = os.environ.get("ACTNET_DIR", f"{_ROOT}/activitynet")                       # ActivityNet Captions val_1

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")

# ── text templates (PE paper / CLIP protocol) ──────────────────────────────────
TEMPLATES_ACTION = [
    "a photo of a person {}.",
    "a video of a person {}.",
    "a photo of people {}.",
    "a video of {}.",
]


# ── helpers ────────────────────────────────────────────────────────────────────

def camel_to_words(name: str) -> str:
    """'ApplyEyeMakeup' → 'apply eye makeup'"""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()


def underscore_to_words(name: str) -> str:
    """'brush_hair' → 'brush hair'"""
    return name.replace("_", " ")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name",   required=True,
                   help="Short model identifier (used in output filename)")
    p.add_argument("--model_arch", default="ViT-B-32")
    p.add_argument("--pretrained", default="openai",
                   help="Hub pretrained name (used when --checkpoint is absent)")
    p.add_argument("--checkpoint", default="",
                   help="Path to fine-tuned .pt checkpoint")
    p.add_argument("--dataset",
                   choices=["ucf101", "k600", "k400", "k700", "hmdb51",
                             "msrvtt", "msvd", "activitynet"],
                   required=True)
    p.add_argument("--output_dir", default="results/video_zeroshot")
    p.add_argument("--workers",    type=int, default=16,
                   help="Parallel ffmpeg workers for frame extraction")
    p.add_argument("--batch",      type=int, default=64,
                   help="GPU inference batch size (frames)")
    return p.parse_args()


def load_model(args, device):
    pretrained = args.checkpoint if args.checkpoint else args.pretrained
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model_arch, pretrained=pretrained, device=device)
    tokenizer = open_clip.get_tokenizer(args.model_arch)
    model.eval()
    return model, preprocess, tokenizer


@torch.no_grad()
def build_text_features(model, tokenizer, class_names, device):
    """(C, D) L2-normalized feature matrix for all class names."""
    feats = []
    for name in class_names:
        txts   = [t.format(name) for t in TEMPLATES_ACTION]
        tokens = tokenizer(txts).to(device)
        f      = model.encode_text(tokens)            # (T, D)
        f      = F.normalize(f, dim=-1).mean(dim=0)  # (D,)
        feats.append(F.normalize(f, dim=-1))
    return torch.stack(feats)                        # (C, D)


# ── UCF-101 (WDS) ─────────────────────────────────────────────────────────────

def eval_ucf101(model, preprocess, tokenizer, device, out_path):
    class_names_raw = sorted(os.listdir(UCF101_VAL_DIR))
    label_texts     = [camel_to_words(c) for c in class_names_raw]
    n_classes       = len(label_texts)
    print(f"  UCF-101: {n_classes} classes — building text features …")
    text_feats = build_text_features(model, tokenizer, label_texts, device)

    tars     = sorted(glob.glob(os.path.join(UCF101_WDS_DIR, "ucf101-val-*.tar")))
    correct1 = correct5 = total = 0
    t0 = time.time()

    for tar_path in tars:
        with tarfile.open(tar_path) as tf:
            member_map = {m.name: m for m in tf.getmembers()}
            keys = sorted({
                m.name.rsplit(".", 1)[0]
                for m in tf.getmembers() if "." in m.name
            })
            for key in keys:
                cls_m = member_map.get(f"{key}.cls")
                seq_m = member_map.get(f"{key}.sequence.pth")
                if cls_m is None or seq_m is None:
                    continue
                label  = int(tf.extractfile(cls_m).read())
                buf    = tf.extractfile(seq_m).read()
                frames = torch.load(io.BytesIO(buf), weights_only=True)   # (16,3,H,W) uint8
                prepped = [
                    preprocess(Image.fromarray(f.permute(1, 2, 0).numpy()))
                    for f in frames
                ]
                frames_t = torch.stack(prepped).to(device)
                with torch.no_grad():
                    f = model.encode_image(frames_t)         # (16, D)
                    f = F.normalize(f, dim=-1).mean(dim=0)
                    f = F.normalize(f, dim=-1)
                logits = f @ text_feats.T
                top5   = logits.topk(5).indices
                correct1 += int(top5[0] == label)
                correct5 += int(label in top5)
                total   += 1

    elapsed = time.time() - t0
    result  = dict(dataset="ucf101", n_classes=n_classes, n_videos=total,
                   top1_acc=_pct(correct1, total), top5_acc=_pct(correct5, total),
                   elapsed_s=round(elapsed, 1))
    _print_result(result)
    return result


# ── ffmpeg frame extraction (shared by K400/K600/K700/HMDB51) ─────────────────

_FRAME_BYTES = 256 * 256 * 3   # RGB24 at 256×256


def _ffmpeg_center_frame(video_path: str, seek_sec: float = 3.0) -> bytes | None:
    """Extract one frame at seek_sec via fast ffmpeg seek."""
    cmd = [
        FFMPEG, "-loglevel", "error",
        "-ss", str(seek_sec),
        "-i", video_path,
        "-vframes", "1",
        "-s", "256x256",
        "-f", "image2pipe", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=20)
        return r.stdout if len(r.stdout) >= _FRAME_BYTES else None
    except Exception:
        return None


def _raw_to_pil(raw: bytes | None) -> Image.Image:
    if raw:
        arr = np.frombuffer(raw[:_FRAME_BYTES], dtype=np.uint8).reshape(256, 256, 3)
        return Image.fromarray(arr)
    return Image.new("RGB", (256, 256), 0)


def _run_ffmpeg_eval(model, preprocess, tokenizer, device,
                     records: list[tuple[str, int]],   # (video_path, label_int)
                     class_names: list[str],
                     dataset_name: str,
                     n_workers: int, batch_size: int) -> dict:
    """
    Shared evaluation loop for all ffmpeg-based datasets
    (K400, K600, K700, HMDB51).
    Uses a ThreadPoolExecutor for parallel frame extraction.
    """
    n_classes = len(class_names)
    print(f"  {dataset_name}: {n_classes} classes, {len(records)} videos, "
          f"{n_workers} workers")
    print(f"  Building text features …")
    text_feats = build_text_features(model, tokenizer, class_names, device)

    correct1 = correct5 = total = 0
    t0       = time.time()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    futures  = {
        executor.submit(_ffmpeg_center_frame, fp): lbl
        for fp, lbl in records
    }

    batch_frames: list[torch.Tensor] = []
    batch_labels: list[int]          = []

    def flush():
        nonlocal correct1, correct5, total
        if not batch_frames:
            return
        frames_t = torch.stack(batch_frames).to(device)      # (B, 3, 224, 224)
        with torch.no_grad():
            img_f  = F.normalize(model.encode_image(frames_t), dim=-1)  # (B, D)
            logits = img_f @ text_feats.T                                 # (B, C)
        labels_t = torch.tensor(batch_labels, device=device)
        top5     = logits.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == labels_t).sum().item()
        correct5 += (top5 == labels_t.unsqueeze(1)).any(dim=1).sum().item()
        total    += len(batch_labels)
        batch_frames.clear()
        batch_labels.clear()

    for fut in concurrent.futures.as_completed(futures):
        lbl = futures[fut]
        pil = _raw_to_pil(fut.result())
        batch_frames.append(preprocess(pil))
        batch_labels.append(lbl)
        if len(batch_labels) >= batch_size:
            flush()
        if total > 0 and total % 2000 == 0:
            elapsed = time.time() - t0
            eta     = (len(records) - total) / (total / elapsed)
            print(f"    [{total}/{len(records)}]  "
                  f"top1={_pct(correct1,total):.1f}%  ETA={eta/60:.1f}min")

    flush()
    executor.shutdown(wait=False)

    elapsed = time.time() - t0
    result  = dict(dataset=dataset_name, n_classes=n_classes, n_videos=total,
                   top1_acc=_pct(correct1, total), top5_acc=_pct(correct5, total),
                   elapsed_s=round(elapsed, 1))
    _print_result(result)
    return result


# ── K600 ──────────────────────────────────────────────────────────────────────

def eval_k600(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    import pandas as pd
    df = pd.read_csv(K600_CSV)
    # Class list in numeric label order
    class_names = (df[["action", "label"]].drop_duplicates()
                     .sort_values("label")["action"].tolist())
    records = []
    for _, row in df.iterrows():
        fname = os.path.basename(row["path"])
        fpath = os.path.join(K600_VAL_DIR, fname)
        if os.path.exists(fpath):
            records.append((fpath, int(row["label"])))
    return _run_ffmpeg_eval(model, preprocess, tokenizer, device,
                            records, class_names, "k600", n_workers, batch_size)


# ── K400 ──────────────────────────────────────────────────────────────────────

def eval_k400(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    import pandas as pd
    df = pd.read_csv(K400_CSV)  # label,youtube_id,time_start,time_end,split,is_cc
    class_names = sorted(df["label"].unique())
    cls_to_idx  = {c: i for i, c in enumerate(class_names)}
    records     = []
    for _, row in df.iterrows():
        fname = f"{row['youtube_id']}_{int(row['time_start']):06d}_{int(row['time_end']):06d}.mp4"
        fpath = os.path.join(K400_VAL_DIR, fname)
        if os.path.exists(fpath):
            records.append((fpath, cls_to_idx[row["label"]]))
    return _run_ffmpeg_eval(model, preprocess, tokenizer, device,
                            records, class_names, "k400", n_workers, batch_size)


# ── K700 ──────────────────────────────────────────────────────────────────────

def eval_k700(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    # K700 val is class-organized: {val_dir}/{class_name}/*.mp4
    class_dirs  = sorted(
        d for d in os.listdir(K700_VAL_DIR)
        if os.path.isdir(os.path.join(K700_VAL_DIR, d))
    )
    cls_to_idx  = {c: i for i, c in enumerate(class_dirs)}
    records     = []
    for cls in class_dirs:
        cls_path = os.path.join(K700_VAL_DIR, cls)
        for fn in os.listdir(cls_path):
            if fn.endswith(".mp4"):
                records.append((os.path.join(cls_path, fn), cls_to_idx[cls]))
    return _run_ffmpeg_eval(model, preprocess, tokenizer, device,
                            records, class_dirs, "k700", n_workers, batch_size)


# ── HMDB51 ────────────────────────────────────────────────────────────────────
# Kaggle easonlll/hmdb51: pre-extracted JPEGs, no ffmpeg needed.
# Structure: {HMDB51_DIR}/{class_name}/{video_name}/{frame_idx}.jpg

def _load_center_jpeg(vid_dir: str) -> Image.Image | None:
    """Load the middle JPEG frame from a pre-extracted frame directory."""
    try:
        jpegs = sorted(f for f in os.listdir(vid_dir) if f.lower().endswith(".jpg"))
        if not jpegs:
            return None
        return Image.open(os.path.join(vid_dir, jpegs[len(jpegs) // 2])).convert("RGB")
    except Exception:
        return None


def eval_hmdb51(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    class_dirs  = sorted(
        d for d in os.listdir(HMDB51_DIR)
        if os.path.isdir(os.path.join(HMDB51_DIR, d))
    )
    class_names = [underscore_to_words(c) for c in class_dirs]
    cls_to_idx  = {c: i for i, c in enumerate(class_dirs)}

    # Each video is a subdirectory containing numbered JPEG frames
    vid_records: list[tuple[str, int]] = []
    for cls in class_dirs:
        cls_path = os.path.join(HMDB51_DIR, cls)
        for vid_name in sorted(os.listdir(cls_path)):
            vid_path = os.path.join(cls_path, vid_name)
            if os.path.isdir(vid_path):
                vid_records.append((vid_path, cls_to_idx[cls]))

    n_classes = len(class_names)
    print(f"  HMDB51: {n_classes} classes, {len(vid_records)} clips, {n_workers} workers")
    print(f"  Building text features …")
    text_feats = build_text_features(model, tokenizer, class_names, device)

    correct1 = correct5 = total = 0
    t0       = time.time()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    futures  = {
        executor.submit(_load_center_jpeg, vd): lbl
        for vd, lbl in vid_records
    }

    batch_frames: list[torch.Tensor] = []
    batch_labels: list[int]          = []

    def flush():
        nonlocal correct1, correct5, total
        if not batch_frames:
            return
        frames_t = torch.stack(batch_frames).to(device)
        with torch.no_grad():
            img_f  = F.normalize(model.encode_image(frames_t), dim=-1)
            logits = img_f @ text_feats.T
        labels_t = torch.tensor(batch_labels, device=device)
        top5     = logits.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == labels_t).sum().item()
        correct5 += (top5 == labels_t.unsqueeze(1)).any(dim=1).sum().item()
        total    += len(batch_labels)
        batch_frames.clear()
        batch_labels.clear()

    for fut in concurrent.futures.as_completed(futures):
        lbl = futures[fut]
        pil = fut.result() or Image.new("RGB", (256, 256), 0)
        batch_frames.append(preprocess(pil))
        batch_labels.append(lbl)
        if len(batch_labels) >= batch_size:
            flush()

    flush()
    executor.shutdown(wait=False)

    elapsed = time.time() - t0
    result  = dict(dataset="hmdb51", n_classes=n_classes, n_videos=total,
                   top1_acc=_pct(correct1, total), top5_acc=_pct(correct5, total),
                   elapsed_s=round(elapsed, 1))
    _print_result(result)
    return result


# ── video-text retrieval (MSR-VTT, MSVD) ─────────────────────────────────────

@torch.no_grad()
def _extract_video_feats_parallel(model, preprocess, device,
                                  video_paths: list[str],
                                  n_workers: int, batch_size: int) -> torch.Tensor:
    """
    Extract one frame per video via ffmpeg (parallel), encode with CLIP.
    Returns (N, D) L2-normalized feature tensor.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    futures  = [executor.submit(_ffmpeg_center_frame, p) for p in video_paths]

    feats_list: list[torch.Tensor] = []
    buf_frames: list[torch.Tensor] = []
    buf_idx:    list[int]          = []

    def flush_buf():
        if not buf_frames:
            return
        frames_t = torch.stack(buf_frames).to(device)
        f = F.normalize(model.encode_image(frames_t), dim=-1)
        feats_list.extend(f.cpu().unbind(0))
        buf_frames.clear()
        buf_idx.clear()

    for i, fut in enumerate(futures):
        raw = fut.result()
        pil = _raw_to_pil(raw)
        buf_frames.append(preprocess(pil))
        buf_idx.append(i)
        if len(buf_frames) >= batch_size:
            flush_buf()

    flush_buf()
    executor.shutdown(wait=False)

    # feats_list may be out of order if futures completed out of order
    # (as_completed not used here, so they ARE in submission order)
    return torch.stack(feats_list)   # (N, D)


@torch.no_grad()
def _extract_text_feats(model, tokenizer, device,
                        texts: list[str], batch_size: int = 256) -> torch.Tensor:
    """
    Encode raw caption texts (no templates — retrieval uses captions as-is).
    Returns (N, D) L2-normalized feature tensor.
    """
    feats = []
    for i in range(0, len(texts), batch_size):
        batch  = texts[i : i + batch_size]
        tokens = tokenizer(batch).to(device)
        f      = model.encode_text(tokens)
        feats.append(F.normalize(f, dim=-1).cpu())
    return torch.cat(feats, dim=0)   # (N, D)


def _retrieval_metrics(sim: torch.Tensor,
                       v2c: list[list[int]],
                       c2v: list[int]) -> dict:
    """
    Compute video-text retrieval metrics from similarity matrix.

    sim  : (N_V, N_C) — video-to-caption similarities
    v2c  : v2c[i] = list of correct caption indices for video i
    c2v  : c2v[j] = correct video index for caption j

    Returns dict with 't2v' and 'v2t' sub-dicts (R@1, R@5, R@10, MedR).
    """
    N_V, N_C = sim.shape

    # ── Text → Video ──────────────────────────────────────────────────────────
    # For each caption j, rank all N_V videos; find rank of correct video.
    sim_t2v  = sim.T   # (N_C, N_V)
    order_t2v = sim_t2v.argsort(dim=1, descending=True)   # (N_C, N_V)
    ranks_t2v = []
    for j in range(N_C):
        rank = (order_t2v[j] == c2v[j]).nonzero(as_tuple=True)[0][0].item() + 1
        ranks_t2v.append(rank)

    # ── Video → Text ──────────────────────────────────────────────────────────
    # For each video i, rank all N_C captions; find min rank of any correct caption.
    order_v2t = sim.argsort(dim=1, descending=True)        # (N_V, N_C)
    ranks_v2t = []
    for i in range(N_V):
        correct = set(v2c[i])
        # rank = 1-indexed position of the first correct caption in the ranking
        rank = next(
            pos + 1
            for pos, cap_idx in enumerate(order_v2t[i].tolist())
            if cap_idx in correct
        )
        ranks_v2t.append(rank)

    def _stats(ranks: list[int]) -> dict:
        n = len(ranks)
        return {
            "R@1":  round(sum(r <= 1  for r in ranks) / n * 100, 2),
            "R@5":  round(sum(r <= 5  for r in ranks) / n * 100, 2),
            "R@10": round(sum(r <= 10 for r in ranks) / n * 100, 2),
            "MedR": float(sorted(ranks)[n // 2]),
        }

    out = {"t2v": _stats(ranks_t2v), "v2t": _stats(ranks_v2t)}

    # ── mAP per direction ─────────────────────────────────────────────────────
    # t2v: exactly one positive per caption -> AP = 1/rank
    out["t2v"]["mAP"] = round(sum(1.0 / r for r in ranks_t2v) / N_C * 100, 2)
    # v2t: several positive captions per video -> standard per-query AP
    ap_v2t = []
    for i in range(N_V):
        correct = set(v2c[i])
        if not correct:
            continue
        hits, ap = 0, 0.0
        for pos, cap_idx in enumerate(order_v2t[i].tolist(), start=1):
            if cap_idx in correct:
                hits += 1
                ap += hits / pos
                if hits == len(correct):
                    break
        ap_v2t.append(ap / len(correct))
    out["v2t"]["mAP"] = round(sum(ap_v2t) / len(ap_v2t) * 100, 2)

    # ── gAP: global (micro) AP over ALL caption-video pairs ───────────────────
    # Same definition as clip_benchmark.metrics.zeroshot_retrieval.global_average_precision:
    # flatten the (N_C, N_V) score matrix, rank every pair jointly, AP over positives.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = sim_t2v.to(dev, torch.float32).reshape(-1)
    y = torch.zeros(N_C, N_V, dtype=torch.bool, device=dev)
    y[torch.arange(N_C, device=dev), torch.as_tensor(c2v, device=dev)] = True
    y = y.reshape(-1)
    num_pos = int(y.sum().item())
    order = torch.argsort(s, descending=True)
    y_sorted = y[order].to(torch.float32)
    tp = torch.cumsum(y_sorted, dim=0)
    rank = torch.arange(1, y_sorted.numel() + 1, device=dev, dtype=torch.float32)
    gap = float(((tp / rank) * y_sorted).sum().item() / num_pos)
    out["gAP"] = round(gap * 100, 2)
    del s, y, order, y_sorted, tp, rank
    if dev == "cuda":
        torch.cuda.empty_cache()

    return out


def _print_retrieval_result(ds_name: str, result: dict):
    for direction in ("t2v", "v2t"):
        m = result.get(direction, {})
        label = "Text→Video" if direction == "t2v" else "Video→Text"
        print(f"  {ds_name.upper()} {label}: "
              f"R@1={m.get('R@1','?')}  R@5={m.get('R@5','?')}  "
              f"R@10={m.get('R@10','?')}  MedR={m.get('MedR','?')}  mAP={m.get('mAP','?')}")
    print(f"  {ds_name} gAP={result.get('gAP','?')}")


# ── MSR-VTT retrieval ─────────────────────────────────────────────────────────

def eval_msrvtt(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    import json as _json

    ann_path = os.path.join(MSRVTT_DIR, "test_videodatainfo.json")
    vid_dir  = os.path.join(MSRVTT_DIR, "test_videos")
    with open(ann_path) as f:
        ann = _json.load(f)

    # Build video list and caption list (test split only)
    vid_id_to_path: dict[str, str] = {}
    for v in ann["videos"]:
        vid_id = v["video_id"]
        fpath  = os.path.join(vid_dir, f"{vid_id}.mp4")
        if os.path.exists(fpath):
            vid_id_to_path[vid_id] = fpath

    # Sort to have consistent ordering
    vid_ids    = sorted(vid_id_to_path.keys())
    vid_paths  = [vid_id_to_path[vid_id] for vid_id in vid_ids]
    vid_to_idx = {vid_id: i for i, vid_id in enumerate(vid_ids)}

    # Build caption list; v2c[i] = indices of captions belonging to video i
    captions:    list[str] = []
    cap_vid_idx: list[int] = []   # c2v
    v2c: list[list[int]] = [[] for _ in vid_ids]

    for sent in ann["sentences"]:
        vid_id = sent["video_id"]
        if vid_id not in vid_to_idx:
            continue
        cap_idx = len(captions)
        captions.append(sent["caption"])
        v_idx = vid_to_idx[vid_id]
        cap_vid_idx.append(v_idx)
        v2c[v_idx].append(cap_idx)

    n_vids = len(vid_ids)
    n_caps = len(captions)
    print(f"  MSR-VTT: {n_vids} test videos, {n_caps} captions "
          f"(avg {n_caps/n_vids:.1f}/video)")
    print(f"  Extracting video features ({n_workers} ffmpeg workers) …")
    t0 = time.time()

    vid_feats = _extract_video_feats_parallel(
        model, preprocess, device, vid_paths, n_workers, batch_size)  # (N_V, D)
    print(f"  Text features ({n_caps} captions) …")
    cap_feats = _extract_text_feats(model, tokenizer, device, captions)   # (N_C, D)

    print(f"  Computing similarity & retrieval metrics …")
    sim = (vid_feats.to(device) @ cap_feats.to(device).T).cpu()   # (N_V, N_C)

    metrics = _retrieval_metrics(sim, v2c, cap_vid_idx)
    elapsed = time.time() - t0

    result = dict(dataset="msrvtt", n_videos=n_vids, n_captions=n_caps,
                  elapsed_s=round(elapsed, 1), **metrics)
    _print_retrieval_result("msrvtt", result)
    return result


# ── MSVD retrieval ────────────────────────────────────────────────────────────

def eval_msvd(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    import json as _json

    ann_path = os.path.join(MSVD_DIR, "MSVD_caption.json")
    vid_dir  = os.path.join(MSVD_DIR, "videos")
    with open(ann_path) as f:
        ann = _json.load(f)

    test_ids  = set(ann["test"])
    all_meta  = ann["metadata"]   # list of {video_id, sentence}

    # Collect test (video_id, caption) pairs; find video files
    from collections import defaultdict
    test_caps: dict[str, list[str]] = defaultdict(list)
    for item in all_meta:
        vid_id = item["video_id"]
        if vid_id in test_ids:
            test_caps[vid_id].append(item["sentence"])

    # Clips may be .avi (original HuggingFace) or .mp4 (yt-dlp downloads)
    def _find_clip(vid_id: str) -> str | None:
        for ext in (".avi", ".mp4"):
            p = os.path.join(vid_dir, f"{vid_id}{ext}")
            if os.path.exists(p):
                return p
        return None

    vid_ids_with_file = sorted(
        vid_id for vid_id in test_caps if _find_clip(vid_id) is not None
    )
    vid_paths  = [_find_clip(vid_id) for vid_id in vid_ids_with_file]
    vid_to_idx = {vid_id: i for i, vid_id in enumerate(vid_ids_with_file)}

    captions:    list[str] = []
    cap_vid_idx: list[int] = []
    v2c: list[list[int]] = [[] for _ in vid_ids_with_file]

    for vid_id in vid_ids_with_file:
        for sent in test_caps[vid_id]:
            cap_idx = len(captions)
            captions.append(sent)
            cap_vid_idx.append(vid_to_idx[vid_id])
            v2c[vid_to_idx[vid_id]].append(cap_idx)

    n_vids = len(vid_ids_with_file)
    n_caps = len(captions)
    print(f"  MSVD: {n_vids} test videos, {n_caps} captions "
          f"(avg {n_caps/n_vids:.1f}/video)")
    print(f"  Extracting video features …")
    t0 = time.time()

    vid_feats = _extract_video_feats_parallel(
        model, preprocess, device, vid_paths, n_workers, batch_size)
    print(f"  Text features ({n_caps} captions) …")
    cap_feats = _extract_text_feats(model, tokenizer, device, captions)

    print(f"  Computing similarity & retrieval metrics …")
    sim = (vid_feats.to(device) @ cap_feats.to(device).T).cpu()

    metrics = _retrieval_metrics(sim, v2c, cap_vid_idx)
    elapsed = time.time() - t0

    result = dict(dataset="msvd", n_videos=n_vids, n_captions=n_caps,
                  elapsed_s=round(elapsed, 1), **metrics)
    _print_retrieval_result("msvd", result)
    return result


# ── ActivityNet Captions retrieval ───────────────────────────────────────────

def eval_activitynet(model, preprocess, tokenizer, device, out_path, n_workers, batch_size):
    import json as _json

    ann_path = os.path.join(ACTNET_DIR, "annotations", "val_1.json")
    vid_dir  = os.path.join(ACTNET_DIR, "videos")

    with open(ann_path) as f:
        ann = _json.load(f)

    # Build (video_path, seek_sec, paragraph) triples — one per video.
    # Paragraph = all sentences for the video concatenated with a space.
    vid_paths:  list[str]   = []
    seek_secs:  list[float] = []
    paragraphs: list[str]   = []

    for vid_key, meta in ann.items():
        yt_id    = vid_key[2:] if vid_key.startswith("v_") else vid_key
        vid_path = os.path.join(vid_dir, f"{yt_id}.mp4")
        if not os.path.exists(vid_path):
            continue
        duration   = float(meta.get("duration", 60.0))
        seek_sec   = max(1.0, duration / 2.0)
        paragraph  = " ".join(meta["sentences"])
        vid_paths.append(vid_path)
        seek_secs.append(seek_sec)
        paragraphs.append(paragraph)

    n_vids = len(vid_paths)
    print(f"  ActivityNet: {n_vids} videos found (of {len(ann)} in val_1.json)")
    print(f"  Extracting video features ({n_workers} ffmpeg workers) …")
    t0 = time.time()

    # Parallel ffmpeg extraction with per-video seek times
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    futures  = [
        executor.submit(_ffmpeg_center_frame, vp, st)
        for vp, st in zip(vid_paths, seek_secs)
    ]

    vid_feat_list: list[torch.Tensor] = []
    buf_frames:    list[torch.Tensor] = []

    @torch.no_grad()
    def flush_buf():
        if not buf_frames:
            return
        frames_t = torch.stack(buf_frames).to(device)
        f = F.normalize(model.encode_image(frames_t), dim=-1)
        vid_feat_list.extend(f.cpu().unbind(0))
        buf_frames.clear()

    for fut in futures:
        pil = _raw_to_pil(fut.result())
        buf_frames.append(preprocess(pil))
        if len(buf_frames) >= batch_size:
            flush_buf()
    flush_buf()
    executor.shutdown(wait=False)

    vid_feats = torch.stack(vid_feat_list)   # (N_V, D)

    print(f"  Text features ({n_vids} paragraphs) …")
    cap_feats = _extract_text_feats(model, tokenizer, device, paragraphs, batch_size)  # (N_V, D)

    print(f"  Computing similarity & retrieval metrics …")
    sim = (vid_feats.to(device) @ cap_feats.to(device).T).cpu()   # (N_V, N_V)

    # 1:1 mapping: paragraph i describes video i
    v2c = [[i] for i in range(n_vids)]
    c2v = list(range(n_vids))

    metrics = _retrieval_metrics(sim, v2c, c2v)
    elapsed = time.time() - t0

    result = dict(dataset="activitynet", n_videos=n_vids, n_captions=n_vids,
                  elapsed_s=round(elapsed, 1), **metrics)
    _print_retrieval_result("activitynet", result)
    return result


# ── utilities ─────────────────────────────────────────────────────────────────

def _pct(num: int, denom: int) -> float:
    return round(num / denom * 100, 2) if denom > 0 else 0.0


def _print_result(r: dict):
    print(f"  {r['dataset'].upper()} done: "
          f"top1={r['top1_acc']}%  top5={r['top5_acc']}%  "
          f"({r['n_videos']} videos, {r['elapsed_s']:.0f}s)")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Zero-shot video eval: {args.run_name}  dataset={args.dataset}")
    print(f"  arch={args.model_arch}  "
          f"ckpt={args.checkpoint or args.pretrained}")
    print(f"  device={device}")
    print(f"{'='*60}")

    out_dir  = Path(args.output_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.run_name}.json"

    if out_path.exists():
        print(f"  [SKIP] {out_path} already exists.")
        with open(out_path) as f:
            res = json.load(f)
        print(f"  Cached: top1={res.get('top1_acc')}%  top5={res.get('top5_acc')}%")
        return

    model, preprocess, tokenizer = load_model(args, device)

    dispatch = {
        "ucf101": lambda: eval_ucf101(model, preprocess, tokenizer, device, out_path),
        "k600":   lambda: eval_k600(  model, preprocess, tokenizer, device, out_path,
                                      args.workers, args.batch),
        "k400":   lambda: eval_k400(  model, preprocess, tokenizer, device, out_path,
                                      args.workers, args.batch),
        "k700":   lambda: eval_k700(  model, preprocess, tokenizer, device, out_path,
                                      args.workers, args.batch),
        "hmdb51": lambda: eval_hmdb51(model, preprocess, tokenizer, device, out_path,
                                      args.workers, args.batch),
        "msrvtt":      lambda: eval_msrvtt(model, preprocess, tokenizer, device, out_path,
                                           args.workers, args.batch),
        "msvd":        lambda: eval_msvd(  model, preprocess, tokenizer, device, out_path,
                                           args.workers, args.batch),
        "activitynet": lambda: eval_activitynet(model, preprocess, tokenizer, device, out_path,
                                                args.workers, args.batch),
    }

    result               = dispatch[args.dataset]()
    result["run_name"]   = args.run_name
    result["model_arch"] = args.model_arch
    result["checkpoint"] = args.checkpoint or args.pretrained

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {out_path}")


if __name__ == "__main__":
    main()
