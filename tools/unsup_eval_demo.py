#!/usr/bin/env python3
"""
unsup_eval_demo.py

python unsup_eval_demo.py \
  --features_dir ./features \
  --train_root /data/images_single/train \
  --val_root /data/images_single/val \
  --out_dir ./features/unsup_eval \
  --n_clusters 12 \
  --topk 5 \
  --n_queries 10

"""
import os
import argparse
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import random
from PIL import Image, ImageOps
import math
import matplotlib.pyplot as plt

# try to import umap, else fallback to TSNE
try:
    import umap
    _UMAP_AVAILABLE = True
except Exception:
    from sklearn.manifold import TSNE
    _UMAP_AVAILABLE = False

from torchvision import datasets

def load_npz(features_dir, name="train"):
    p = os.path.join(features_dir, f"{name}.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    d = np.load(p)
    return d["features"], d["labels"]

def build_image_list(root):
    ds = datasets.ImageFolder(root)
    # ds.samples: list of (path, class_index) in the same order used by ImageFolder
    paths = [s[0] for s in ds.samples]
    labels = [s[1] for s in ds.samples]
    return paths, np.array(labels)

def make_thumbnail(path, size=(128,128)):
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail(size, Image.LANCZOS)
        # pad to exact size
        bg = Image.new("RGB", size, (255,255,255))
        x = (size[0] - im.size[0]) // 2
        y = (size[1] - im.size[1]) // 2
        bg.paste(im, (x,y))
        return bg
    except Exception as e:
        # return blank image on error
        print("WARN: open failed", path, e)
        return Image.new("RGB", size, (230,230,230))

def save_montage(paths, outpath, thumb_size=(128,128), cols=8):
    if len(paths) == 0:
        return
    thumbs = [make_thumbnail(p, size=thumb_size) for p in paths]
    rows = math.ceil(len(thumbs)/cols)
    w = cols * thumb_size[0]
    h = rows * thumb_size[1]
    canvas = Image.new("RGB", (w,h), (255,255,255))
    for idx,thumb in enumerate(thumbs):
        r = idx // cols
        c = idx % cols
        canvas.paste(thumb, (c*thumb_size[0], r*thumb_size[1]))
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    canvas.save(outpath)

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", default="./features", help="dir with train.npz and val.npz")
    parser.add_argument("--train_root", default="/data/images_single/train", help="train images root used by ImageFolder")
    parser.add_argument("--val_root", default="/data/images_single/val", help="val images root")
    parser.add_argument("--out_dir", default="./features/unsup_eval", help="output dir")
    parser.add_argument("--n_clusters", type=int, default=12)
    parser.add_argument("--thumb_size", type=int, default=128)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--n_queries", type=int, default=12)
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    ensure_dir(args.out_dir)
    print("Loading features...")
    X_train, y_train = load_npz(args.features_dir, "train")
    X_val,   y_val   = load_npz(args.features_dir, "val")
    print("train features:", X_train.shape, "val features:", X_val.shape)

    # Build file lists using ImageFolder order (must be the same order as used to produce features)
    train_paths, train_labels_fromfolder = build_image_list(args.train_root)
    val_paths, val_labels_fromfolder = build_image_list(args.val_root)
    print("train paths:", len(train_paths), "val paths:", len(val_paths))
    if len(train_paths) != X_train.shape[0] or len(val_paths) != X_val.shape[0]:
        print("WARNING: number of image files (ImageFolder) doesn't match feature counts.")
        print("train_paths", len(train_paths), "X_train", X_train.shape[0])
        print("Make sure you used the same roots when extracting features.")
    # Standardize features before k-means / similarity
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xval = scaler.transform(X_val)

    # ------------------ k-means ------------------
    print("Running k-means with k =", args.n_clusters)
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.random_seed, n_init=20)
    kmeans.fit(Xtr)
    labels_tr_k = kmeans.labels_
    # predict clusters for val by nearest centroid
    centroids = kmeans.cluster_centers_
    sims = cosine_similarity(Xval, centroids)
    labels_val_k = np.argmax(sims, axis=1)

    # save cluster montage images
    cluster_dir = os.path.join(args.out_dir, "clusters")
    ensure_dir(cluster_dir)
    for c in range(args.n_clusters):
        idxs = np.where(labels_tr_k == c)[0]
        if len(idxs) == 0:
            continue
        # sample up to 64 examples
        sample_idxs = idxs if len(idxs) <= 64 else np.random.choice(idxs, 64, replace=False)
        sample_paths = [train_paths[i] for i in sample_idxs]
        outp = os.path.join(cluster_dir, f"cluster_{c:02d}.jpg")
        save_montage(sample_paths, outp, thumb_size=(args.thumb_size,args.thumb_size), cols=8)
    print("Saved cluster montages to", cluster_dir)

    # ------------------ UMAP/TSNE viz ------------------
    viz_dir = os.path.join(args.out_dir, "viz")
    ensure_dir(viz_dir)
    try:
        if _UMAP_AVAILABLE:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=args.random_seed)
            print("Using UMAP for visualization.")
            emb_tr = reducer.fit_transform(Xtr)
            emb_val = reducer.transform(Xval)
        else:
            print("UMAP not available, using TSNE (may be slow).")
            tsne = TSNE(n_components=2, init="pca", random_state=args.random_seed)
            emb = tsne.fit_transform(np.vstack([Xtr, Xval]))
            emb_tr = emb[:Xtr.shape[0]]
            emb_val = emb[Xtr.shape[0]:]
    except Exception as e:
        print("Dim reduction failed:", e)
        emb_tr = Xtr[:, :2]
        emb_val = Xval[:, :2]

    # scatter plot train by cluster label
    plt.figure(figsize=(8,6))
    cs = plt.cm.get_cmap("tab20", args.n_clusters)
    for c in range(args.n_clusters):
        idxs = np.where(labels_tr_k == c)[0]
        if len(idxs) == 0: continue
        plt.scatter(emb_tr[idxs,0], emb_tr[idxs,1], s=8, color=cs(c), label=str(c))
    plt.title("Train features UMAP (colored by kmeans cluster)")
    plt.legend(loc="best", fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, "train_umap_clusters.png"), dpi=200)
    plt.close()

    # show val points (colored by their assigned cluster)
    plt.figure(figsize=(8,6))
    for c in range(args.n_clusters):
        idxs = np.where(labels_val_k == c)[0]
        if len(idxs) == 0: continue
        plt.scatter(emb_val[idxs,0], emb_val[idxs,1], s=8, color=cs(c))
    plt.title("Val features UMAP (cluster assigned by train centroids)")
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, "val_umap_clusters.png"), dpi=200)
    plt.close()
    print("Saved UMAP/TSNE plots to", viz_dir)

    # ------------------ retrieval demo ------------------
    ret_dir = os.path.join(args.out_dir, "retrieval")
    ensure_dir(ret_dir)
    n_queries = min(args.n_queries, Xval.shape[0])
    q_idxs = np.random.choice(np.arange(Xval.shape[0]), n_queries, replace=False)
    train_sim = cosine_similarity(Xval[q_idxs], Xtr)  # shape (n_queries, n_train)
    retrieval_report = []
    for qi, qidx in enumerate(q_idxs):
        sims_row = train_sim[qi]
        topk_idx = np.argsort(-sims_row)[:args.topk]
        topk_paths = [train_paths[i] for i in topk_idx]
        query_path = val_paths[qidx]
        outp = os.path.join(ret_dir, f"query_{qi:02d}.jpg")
        # create montage: left-most is query, then neighbors
        all_paths = [query_path] + topk_paths
        save_montage(all_paths, outp, thumb_size=(args.thumb_size,args.thumb_size), cols=args.topk+1)
        # compute precision@k if labels exist and are meaningful
        prec_at_k = None
        if len(np.unique(train_labels_fromfolder)) > 1 and len(np.unique(val_labels_fromfolder)) > 1:
            # if folder labels exist, compare folder indices
            qlabel = val_labels_fromfolder[qidx]
            neighbor_labels = train_labels_fromfolder[topk_idx]
            prec_at_k = (neighbor_labels == qlabel).sum() / float(len(neighbor_labels))
        retrieval_report.append((query_path, outp, prec_at_k))
    print("Saved retrieval montages to", ret_dir)

    # ------------------ report ------------------
    report_lines = []
    report_lines.append(f"features_dir: {args.features_dir}")
    report_lines.append(f"train features: {X_train.shape}, val features: {X_val.shape}")
    report_lines.append(f"kmeans k: {args.n_clusters}")
    report_lines.append("Cluster sizes:")
    for c in range(args.n_clusters):
        report_lines.append(f"  cluster {c}: {(labels_tr_k==c).sum()}")
    report_lines.append("")
    report_lines.append("Retrieval examples (saved):")
    for qp, outp, prec in retrieval_report:
        report_lines.append(f"  query: {qp} -> {outp}  precision@{args.topk}: {prec}")
    report_txt = os.path.join(args.out_dir, "report.txt")
    with open(report_txt, "w") as f:
        f.write("\n".join(map(str, report_lines)))
    print("Saved report to", report_txt)
    print("Done. Check the output folder for cluster montages, UMAP plots and retrieval images.")

if __name__ == "__main__":
    main()
