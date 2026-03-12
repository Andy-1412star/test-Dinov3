# eval_from_features.py
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--features_dir", default="./features", help="dir with train.npz and val.npz")
parser.add_argument("--k", type=int, default=5, help="k for k-NN")
parser.add_argument("--do_knn", action="store_true", default=True)
parser.add_argument("--do_linear", action="store_true", default=True)
parser.add_argument("--do_cluster", action="store_true", default=True)
parser.add_argument("--report", default="features/eval_report.txt")
args = parser.parse_args()

train_path = os.path.join(args.features_dir, "train.npz")
val_path   = os.path.join(args.features_dir, "val.npz")

assert os.path.exists(train_path), f"{train_path} not found"
assert os.path.exists(val_path), f"{val_path} not found"

train = np.load(train_path)
val = np.load(val_path)
X_train, y_train = train["features"], train["labels"]
X_val,   y_val   = val["features"], val["labels"]

print("Loaded features:")
print("  train:", X_train.shape, "labels:", np.unique(y_train, return_counts=True))
print("  val:  ", X_val.shape, "labels:", np.unique(y_val, return_counts=True))

n_classes = len(np.unique(y_train))
single_class = (n_classes <= 1)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s   = scaler.transform(X_val)

report_lines = []
report_lines.append(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")
report_lines.append(f"Unique train labels: {np.unique(y_train, return_counts=True)}")
report_lines.append("")

# 1) k-NN
if args.do_knn:
    if single_class:
        print("k-NN: only one class present -> meaningless accuracy (skipping).")
        report_lines.append("k-NN: skipped (single class dataset).")
    else:
        knn = KNeighborsClassifier(n_neighbors=args.k, n_jobs=-1)
        knn.fit(X_train_s, y_train)
        y_pred_knn = knn.predict(X_val_s)
        acc_knn = accuracy_score(y_val, y_pred_knn)
        print(f"k-NN (k={args.k}) accuracy: {acc_knn:.4f}")
        report_lines.append(f"k-NN (k={args.k}) accuracy: {acc_knn:.4f}")

# 2) Linear probe (LogisticRegression)
if args.do_linear:
    if single_class:
        print("Linear probe: only one class present -> meaningless accuracy (skipping).")
        report_lines.append("Linear probe: skipped (single class dataset).")
    else:
        clf = LogisticRegression(max_iter=2000, multi_class="multinomial", solver="saga")
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_val_s)
        acc = accuracy_score(y_val, y_pred)
        print(f"Linear probe accuracy: {acc:.4f}")
        print("Classification report:")
        print(classification_report(y_val, y_pred))
        report_lines.append(f"Linear probe accuracy: {acc:.4f}")
        report_lines.append("Classification report:")
        report_lines += classification_report(y_val, y_pred, output_dict=False).splitlines()

# 3) Clustering metrics (k-means -> NMI/ARI)
if args.do_cluster:
    if single_class:
        print("Clustering: only one class present -> skipped.")
        report_lines.append("Clustering: skipped (single class dataset).")
    else:
        k = n_classes
        km = KMeans(n_clusters=k, random_state=0).fit(X_train_s)
        # predict clusters for val by fitting on train then predicting val via nearest center
        val_labels_km = km.predict(X_val_s)
        nmi = normalized_mutual_info_score(y_val, val_labels_km)
        ari = adjusted_rand_score(y_val, val_labels_km)
        print(f"k-means NMI: {nmi:.4f}, ARI: {ari:.4f}")
        report_lines.append(f"k-means NMI: {nmi:.4f}, ARI: {ari:.4f}")

# Save report
os.makedirs(os.path.dirname(args.report), exist_ok=True)
with open(args.report, "w") as f:
    f.write("\n".join(report_lines))
print("Saved evaluation report to", args.report)
