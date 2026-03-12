#!/usr/bin/env python3
"""
tile_filter_dedup_with_manifests.py

在 /data/raw 下扫描 JPG, 切 tile(1024x1024, overlap 15%), 过滤 (blur/nonblack/green),
去重 (pHash + Hamming), 保存为 JPG，并生成：
 - train_images.csv (包含完整 metadata)
 - val_images.csv   (每类最多 100 张, label/source/crop_type 相同, val 与 train 不重叠)

默认路径/参数都可通过命令行覆盖。
"""

import os
import argparse
from PIL import Image, ExifTags
import numpy as np
import cv2
import imagehash
from tqdm import tqdm
import pandas as pd
import random

# --------------------------
# Helpers
# --------------------------
def find_jpgs(input_dir):
    exts = ('.jpg', '.jpeg', '.JPG', '.JPEG')
    paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.endswith(exts):
                paths.append(os.path.join(root, f))
    return sorted(paths)

def safe_mkdir(path):
    if path == '':
        return
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def get_exif_datetime(pil_img):
    try:
        info = pil_img._getexif()
        if not info:
            return ''
        for k, v in ExifTags.TAGS.items():
            if v == 'DateTimeOriginal':
                return info.get(k, '') or ''
    except Exception:
        return ''
    return ''

def pil_to_cv2(img_pil):
    arr = np.array(img_pil)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def compute_laplacian_var(cv2_img_gray):
    return cv2.Laplacian(cv2_img_gray, cv2.CV_64F).var()

def percent_nonblack(cv2_img_gray, thresh=10):
    total = cv2_img_gray.size
    nonblack = (cv2_img_gray > thresh).sum()
    return float(nonblack) / float(total)

def green_ratio(cv2_img_bgr):
    b,g,r = cv2.split(cv2_img_bgr.astype('float32'))
    denom = (r + g + b)
    denom[denom == 0] = 1.0
    gr = g / denom
    return float(np.mean(gr))

def hamming(x, y):
    # x,y are ints representing hash bits
    return bin(int(x) ^ int(y)).count('1')

# --------------------------
# Core processing
# --------------------------
def process_image(path, args, global_state):
    entries = []
    try:
        pil = Image.open(path).convert('RGB')
    except Exception as e:
        print(f"WARNING: failed to open {path}: {e}")
        return entries

    orig_w, orig_h = pil.size
    basename = os.path.splitext(os.path.basename(path))[0]

    # determine 'source' = first level folder under input_dir
    input_dir_abs = os.path.abspath(args.input_dir)
    path_abs = os.path.abspath(path)
    source = "unknown"
    if path_abs.startswith(input_dir_abs):
        rel = os.path.relpath(path_abs, input_dir_abs)
        parts = rel.split(os.sep)
        if len(parts) >= 2:
            source = parts[0]

    tile = args.tile_size
    step = int(tile * (1.0 - args.overlap))
    if step < 1:
        step = tile

    xs = list(range(0, max(1, orig_w - tile + 1), step))
    ys = list(range(0, max(1, orig_h - tile + 1), step))
    if len(xs) == 0:
        xs = [0]
    if len(ys) == 0:
        ys = [0]
    if xs[-1] != max(0, orig_w - tile):
        xs.append(max(0, orig_w - tile))
    if ys[-1] != max(0, orig_h - tile):
        ys.append(max(0, orig_h - tile))

    for y in ys:
        for x in xs:
            box = (x, y, x + tile, y + tile)
            tile_img = pil.crop(box)
            tw, th = tile_img.size

            # discard small tiles (no padding)
            if tw < tile or th < tile:
                continue

            cv2_img = pil_to_cv2(tile_img)
            gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)

            # Filtering
            lap_var = compute_laplacian_var(gray)
            if lap_var < args.blur_thresh:
                continue

            nonblack = percent_nonblack(gray, thresh=args.black_thresh)
            if nonblack < args.nonblack_thresh:
                continue

            gr = green_ratio(cv2_img)
            if args.filter_nonvegetation and gr < args.green_thresh:
                continue

            # compute pHash
            try:
                ph = imagehash.phash(tile_img)
                ph_int = int(str(ph), 16)
            except Exception:
                # fallback skip if pHash failed
                continue

            # dedup check
            is_dup = False
            for ex_hash, ex_path in global_state["hashes"]:
                if hamming(ph_int, ex_hash) <= args.dedup_hamming:
                    is_dup = True
                    break
            if is_dup:
                continue

            # Save tile
            out_subdir = os.path.join(args.output_dir, source)
            safe_mkdir(out_subdir)

            out_name = f"{source}_{basename}_x{x}_y{y}_{tile}.jpg"
            out_path = os.path.join(out_subdir, out_name)

            # avoid overwrite
            if os.path.exists(out_path):
                # treat as duplicate
                continue

            try:
                tile_img.save(out_path, format='JPEG', quality=args.jpeg_quality)
            except Exception as e:
                print(f"WARNING: failed to save tile {out_path}: {e}")
                continue

            # record hash and create entry
            global_state["hashes"].append((ph_int, out_path))

            dt = get_exif_datetime(pil) or ""
            # set crop_type same as source (as requested)
            crop_type = source

            entry = {
                "img_id": global_state["next_img_id"],
                "filepath": os.path.abspath(out_path),
                "source": source,
                "original_image": os.path.abspath(path),
                "x": x,
                "y": y,
                "tile_size": tile,
                "orig_w": orig_w,
                "orig_h": orig_h,
                "lap_var": float(lap_var),
                "nonblack_ratio": float(nonblack),
                "green_ratio": float(gr),
                "exif_datetime": dt,
                "crop_type": crop_type
            }
            global_state["next_img_id"] += 1
            entries.append(entry)

    return entries

def make_val_and_train(all_entries, args):
    """
    all_entries: list of dicts (as produced by process_image)
    Produce two DataFrames: train_df (full metadata) and val_df (img_id, filepath, label, source, crop_type)
    val: sample up to val_per_class per crop_type; ensure no overlap with train
    """
    df = pd.DataFrame(all_entries)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # ensure crop_type column exists
    if 'crop_type' not in df.columns:
        df['crop_type'] = df['source']

    # group by crop_type
    groups = df.groupby('crop_type').indices  # dict: crop_type -> list of indices
    random.seed(args.seed)
    val_rows = []
    val_img_id = args.val_imgid_start
    selected_indices = set()

    for crop, idxs in groups.items():
        idx_list = list(idxs)
        n = min(len(idx_list), args.val_per_class)
        if n == 0:
            continue
        chosen = random.sample(idx_list, n)
        for i in chosen:
            row = df.loc[i]
            val_rows.append({
                'img_id': val_img_id,
                'filepath': os.path.abspath(row['filepath']),
                'label': crop,
                'source': row.get('source', crop),
                'crop_type': crop
            })
            val_img_id += 1
            selected_indices.add(i)

    # build val_df and train_df (pruned)
    val_df = pd.DataFrame(val_rows)
    train_df = df.drop(index=list(selected_indices)).reset_index(drop=True)

    # reassign train img_id starting from 1 sequentially to match requested format
    train_df = train_df.reset_index(drop=True)
    train_df['img_id'] = train_df.index + 1

    # ensure columns order for train CSV matches required example
    train_cols = ['img_id','filepath','source','original_image','x','y','tile_size','orig_w','orig_h',
                  'lap_var','nonblack_ratio','green_ratio','exif_datetime','crop_type']
    # if any column missing, create with empty values
    for c in train_cols:
        if c not in train_df.columns:
            train_df[c] = ''

    train_df = train_df[train_cols]

    # val columns as requested
    val_cols = ['img_id','filepath','label','source','crop_type']
    if not val_df.empty:
        for c in val_cols:
            if c not in val_df.columns:
                val_df[c] = ''
        val_df = val_df[val_cols]

    return train_df, val_df

def main():
    parser = argparse.ArgumentParser(description="Tile + Filter + Dedup + Make Manifests")
    parser.add_argument('--input_dir', type=str, default='./data/raw', help='input root directory with JPG images')
    parser.add_argument('--output_dir', type=str, default='./data/tiles', help='output root directory for tiles')
    parser.add_argument('--train_manifest', type=str, default='./data/manifests/train_images.csv', help='output train CSV')
    parser.add_argument('--val_manifest', type=str, default='./data/manifests/val_images.csv', help='output val CSV')
    parser.add_argument('--tile_size', type=int, default=1024)
    parser.add_argument('--overlap', type=float, default=0.15, help='overlap fraction (0-1)')
    parser.add_argument('--blur_thresh', type=float, default=50.0, help='Laplacian variance threshold; lower -> allow blur')
    parser.add_argument('--nonblack_thresh', type=float, default=0.05, help='min fraction of non-black pixels')
    parser.add_argument('--black_thresh', type=int, default=10, help='pixel value threshold for black test')
    parser.add_argument('--green_thresh', type=float, default=0.25, help='mean green ratio threshold (0-1); lower -> allow less vegetation')
    parser.add_argument('--filter_nonvegetation', action='store_true', help='if set, will filter tiles with low green_ratio')
    parser.add_argument('--dedup_hamming', type=int, default=6, help='max hamming distance for pHash to consider duplicate')
    parser.add_argument('--jpeg_quality', type=int, default=95)
    parser.add_argument('--max_images', type=int, default=None, help='optionally process only first N source images (for debug)')
    parser.add_argument('--val_per_class', type=int, default=100, help='number of val images per crop_type')
    parser.add_argument('--seed', type=int, default=42, help='random seed for val sampling')
    parser.add_argument('--val_imgid_start', type=int, default=1001, help='starting img_id for val manifest')
    args = parser.parse_args()

    args.input_dir = os.path.abspath(args.input_dir)
    args.output_dir = os.path.abspath(args.output_dir)
    args.train_manifest = os.path.abspath(args.train_manifest)
    args.val_manifest = os.path.abspath(args.val_manifest)

    safe_mkdir(os.path.dirname(args.train_manifest))
    safe_mkdir(os.path.dirname(args.val_manifest))
    safe_mkdir(args.output_dir)

    print("Scanning for JPG images under:", args.input_dir)
    img_paths = find_jpgs(args.input_dir)
    if args.max_images:
        img_paths = img_paths[:args.max_images]
    print(f"Found {len(img_paths)} images.")

    global_state = {"next_img_id": 1, "hashes": []}
    all_entries = []

    for p in tqdm(img_paths, desc='Images'):
        try:
            entries = process_image(p, args, global_state)
            if entries:
                all_entries.extend(entries)
        except Exception as e:
            print(f"ERROR processing {p}: {e}")

    # Build train and val manifests
    train_df, val_df = make_val_and_train(all_entries, args)

    if train_df.empty and val_df.empty:
        print("No tiles produced. Exiting.")
        return

    # Save train and val CSVs
    train_dir = os.path.dirname(args.train_manifest)
    val_dir = os.path.dirname(args.val_manifest)
    safe_mkdir(train_dir)
    safe_mkdir(val_dir)

    if not train_df.empty:
        train_df.to_csv(args.train_manifest, index=False)
        print(f"Wrote train manifest: {args.train_manifest}  ({len(train_df)} rows)")
    else:
        print("Train manifest is empty.")

    if not val_df.empty:
        val_df.to_csv(args.val_manifest, index=False)
        print(f"Wrote val manifest: {args.val_manifest}  ({len(val_df)} rows)")
    else:
        print("Val manifest is empty (no val samples selected).")

if __name__ == "__main__":
    main()
