# csv_to_images_txt.py
import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--train_csv', type=str, default='./data/manifests/train_images.csv')
parser.add_argument('--out_txt', type=str, default='./data/manifests/train_images.txt')
args = parser.parse_args()

df = pd.read_csv(args.train_csv)
paths = df['filepath'].astype(str).tolist()
with open(args.out_txt, 'w') as f:
    for p in paths:
        f.write(p + '\n')
print(f"Wrote {len(paths)} image paths to {args.out_txt}")
