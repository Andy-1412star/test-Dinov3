# tools/finetune_yolo_from_distilled.py
"""
Merge distilled backbone -> YOLO and run detection fine-tuning (ultralytics.YOLO).

Usage examples:
    # basic
    python tools/finetune_yolo_from_distilled.py \
      --distilled ./yolo_backbone_distilled.pth \
      --yolo_pretrained yolo11s.pt \
      --data data.yaml \
      --out merged_finetuned.pt \
      --epochs 50 \
      --freeze-first-n 10 --freeze-epochs 5 \
      --patience 7

Notes:
- Early stopping (patience) watches for updates to runs/<project>/<run_name>/weights/best.pt.
- Set --patience 0 to disable early stopping.
- Use --project and --run-name to control where ultralytics writes run outputs.
"""
import argparse
import torch
import os
from ultralytics import YOLO
from pathlib import Path
import time
import shutil

def load_state_dict_from_file(p):
    ck = torch.load(p, map_location='cpu')
    if isinstance(ck, dict) and 'model' in ck and isinstance(ck['model'], dict):
        return ck['model']
    elif isinstance(ck, dict):
        # If this dict is actually a state_dict (tensors), return it
        if all(isinstance(v, torch.Tensor) for v in ck.values()):
            return ck
        raise RuntimeError(f"Unrecognized checkpoint format for {p}; expected a state_dict or dict with 'model'.")
    else:
        raise RuntimeError(f"Unrecognized checkpoint object type: {type(ck)}")

def merge_state_dicts_into_model(model, distilled_sd):
    model_sd = model.state_dict()
    matched = 0
    total = len(distilled_sd)
    unmatched = []
    for k, v in distilled_sd.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            model_sd[k].copy_(v)
            matched += 1
        else:
            unmatched.append(k)
    model.load_state_dict(model_sd, strict=False)
    return matched, total, unmatched

def freeze_first_n_modules_seq(model, n):
    frozen = 0
    if hasattr(model, "model"):
        seq = model.model
        children = list(seq.children())
        n = min(n, len(children))
        for i in range(n):
            m = children[i]
            for p in m.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += 1
    else:
        children = list(model.children())
        n = min(n, len(children))
        for i in range(n):
            m = children[i]
            for p in m.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += 1
    return frozen

def unfreeze_all(model):
    cnt = 0
    for p in model.parameters():
        if not p.requires_grad:
            p.requires_grad = True
            cnt += 1
    return cnt

def find_best_pt_in_runs(project_root, run_name):
    """
    Preferred path: project_root/run_name/weights/best.pt (if we set project/name)
    Otherwise look for newest best.pt under project_root/*/weights/best.pt and return newest (path, mtime)
    Returns (Path or None, mtime float or 0)
    """
    proj = Path(project_root)
    if run_name:
        candidate = proj / run_name / "weights" / "best.pt"
        if candidate.exists():
            return candidate, candidate.stat().st_mtime
    # fallback: find latest under project_root/*
    pattern = proj.glob("*")
    best_path = None
    best_mtime = 0.0
    if proj.exists():
        for sub in proj.iterdir():
            w = sub / "weights" / "best.pt"
            if w.exists():
                m = w.stat().st_mtime
                if m > best_mtime:
                    best_mtime = m
                    best_path = w
    return best_path, best_mtime

def ultralytics_train_with_patience(yolo_wrapper, args, epochs, patience, project, run_name):
    """
    Train epoch-by-epoch (epochs times), after each epoch check runs/<project>/<run_name>/weights/best.pt mtime.
    If best.pt mtime is updated => reset patience counter.
    If not updated for 'patience' consecutive epochs, stop early.
    If patience==0: no early stopping.
    """
    print(f"[ultralytics] start training for up to {epochs} epochs with patience={patience}, project={project}, run_name={run_name}")
    # initial best
    best_path, best_mtime = find_best_pt_in_runs(project, run_name)
    if best_path:
        print("[ultralytics] initial best.pt:", best_path, "mtime=", best_mtime)
    else:
        print("[ultralytics] no initial best.pt found under project runs.")

    no_improve = 0
    epochs_run = 0
    for e in range(int(epochs)):
        # train one epoch (exist_ok True to reuse same run folder)
        train_kwargs = {
            "data": args.data,
            "epochs": 1,
            "batch": args.batch_size,
            "imgsz": args.imgsz,
            "project": project,
            "name": run_name,
            "exist_ok": True
        }
        if args.lr0 is not None:
            train_kwargs["lr0"] = args.lr0
        print(f"[ultralytics] training epoch {e+1}/{epochs} (this call runs 1 epoch) ...")
        yolo_wrapper.train(**train_kwargs)
        epochs_run += 1

        # check best.pt
        new_best_path, new_mtime = find_best_pt_in_runs(project, run_name)
        improved = False
        # if prior had none and now exists => improvement
        if new_best_path and best_path is None:
            improved = True
        elif new_best_path and best_path and new_best_path.exists() and new_mtime > best_mtime:
            improved = True

        if improved:
            print(f"[ultralytics] improvement detected: {new_best_path} updated (mtime {new_mtime}).")
            best_path = new_best_path
            best_mtime = new_mtime
            no_improve = 0
        else:
            no_improve += 1
            print(f"[ultralytics] no improvement this epoch. no_improve={no_improve}/{patience}")
        # check patience
        if (patience > 0) and (no_improve >= patience):
            print("[ultralytics] Early stopping triggered (no improvement for patience epochs).")
            break

    return epochs_run, best_path

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 1) Load base YOLO model
    print("Loading base YOLO model:", args.yolo_pretrained)
    y = YOLO(args.yolo_pretrained)
    model = y.model  # internal nn.Module
    model.to(device)
    model.train()

    # 2) Load distilled state dict
    print("Loading distilled checkpoint:", args.distilled)
    distilled_sd = load_state_dict_from_file(args.distilled)

    # 3) Merge where possible
    print("Merging distilled weights into YOLO model (matching keys and shapes)...")
    matched, total, unmatched = merge_state_dicts_into_model(model, distilled_sd)
    print(f"Matched {matched}/{total} keys from distilled checkpoint into YOLO model.")
    if matched == 0:
        print("Warning: no matching keys were found. Check that the distilled checkpoint corresponds to this YOLO architecture.")
    if len(unmatched) > 0:
        print("Sample unmatched distilled keys (first 20):")
        for k in unmatched[:20]:
            print(" ", k)

    # 4) Save merged intermediate model
    merged_path = args.out_merged if args.out_merged else str(Path(args.distilled).with_suffix(".merged.pt"))
    print("Saving merged checkpoint to:", merged_path)
    torch.save({"model": model.state_dict()}, merged_path)

    # 5) Training phases with optional freezing and patience-aware ultralytics training
    total_epochs = args.epochs
    freeze_first_n = args.freeze_first_n
    freeze_epochs = args.freeze_epochs if args.freeze_epochs is not None else 0
    remaining_epochs = total_epochs

    # Use project/run_name to keep runs in same folder
    project = args.project if args.project is not None else "runs/train"
    run_name = args.run_name if args.run_name is not None else "finetune_from_distilled"

    # Phase 1: freeze and train freeze_epochs (if requested)
    if freeze_first_n > 0 and freeze_epochs > 0:
        print(f"Freezing first {freeze_first_n} modules of model.model and training for {freeze_epochs} epochs (with patience={args.patience})...")
        n_frozen = freeze_first_n_modules_seq(model, freeze_first_n)
        print(f"Froze {n_frozen} parameter tensors (note: parameter tensors count, not scalar count).")
        frozen_ckpt = str(Path(merged_path).with_name(Path(merged_path).stem + ".frozen_start.pt"))
        torch.save({"model": model.state_dict()}, frozen_ckpt)
        print("Saved frozen-start checkpoint to:", frozen_ckpt)

        # call ultralytics training for freeze_epochs with patience
        epochs_done, best = ultralytics_train_with_patience(y, args, freeze_epochs, args.patience, project, run_name)
        remaining_epochs -= epochs_done

        # unfreeze all
        cnt_unfrozen = unfreeze_all(model)
        print(f"Unfroze parameters (count ~): {cnt_unfrozen}")

        unfrozen_ckpt = str(Path(merged_path).with_name(Path(merged_path).stem + ".after_unfreeze.pt"))
        torch.save({"model": model.state_dict()}, unfrozen_ckpt)
        print("Saved after-unfreeze checkpoint to:", unfrozen_ckpt)

    # Phase 2: train remaining epochs (if >0)
    if remaining_epochs > 0:
        print(f"Training remaining {remaining_epochs} epochs (with patience={args.patience})...")
        epochs_done2, best2 = ultralytics_train_with_patience(y, args, remaining_epochs, args.patience, project, run_name)
        # remaining_epochs -= epochs_done2  # not needed after function returns

    # After ultralytics finishes, try to save final model weights (best or last)
    final_out = args.out if args.out else str(Path(merged_path).with_name(Path(merged_path).stem + ".finetuned.pt"))
    possible_paths = [
        Path(project) / run_name / "weights" / "best.pt",
        Path(project) / run_name / "weights" / "last.pt",
        Path("runs/train/exp/weights/best.pt"),
        Path("runs/train/exp/weights/last.pt"),
    ]
    found = None
    for p in possible_paths:
        if p.exists():
            found = p
            break
    if found is not None:
        print("Found ultralytics output weights at:", found, " -> copying to final out:", final_out)
        ck = torch.load(found, map_location='cpu')
        torch.save(ck, final_out)
    else:
        print("No ultralytics runs output found in default locations. Saving current model.state_dict() to", final_out)
        torch.save({"model": model.state_dict()}, final_out)

    print("Finished. Final weights at:", final_out)
    print("If you want to continue training or evaluate, load with ultralytics.YOLO(final_out) or via model.load_state_dict(...).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distilled", type=str, required=True, help="path to distilled student .pth (saved {'model': state_dict})")
    parser.add_argument("--proj", type=str, default=None, help="optional proj .pth (not auto-inserted)")
    parser.add_argument("--yolo_pretrained", type=str, default="yolo11s.pt", help="base ultralytics yolo checkpoint")
    parser.add_argument("--data", type=str, required=True, help="ultralytics data.yaml for detection training")
    parser.add_argument("--out", type=str, default="yolo_finetuned_from_distilled.pt", help="final output path")
    parser.add_argument("--out_merged", type=str, default=None, help="merged (pre-train) checkpoint path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=None, help="initial LR for ultralytics training (optional)")
    parser.add_argument("--freeze-first-n", dest="freeze_first_n", type=int, default=0,
                        help="if >0, freeze first N modules of model.model for first stage")
    parser.add_argument("--freeze-epochs", type=int, default=0,
                        help="number of epochs to train with frozen first-N modules (then unfreeze and continue)")
    parser.add_argument("--patience", type=int, default=0,
                        help="early stopping patience in epochs (0 disables). Counts consecutive epochs without best.pt update")
    parser.add_argument("--project", type=str, default="runs/train", help="ultralytics project dir (default runs/train)")
    parser.add_argument("--run-name", type=str, default="finetune_from_distilled", help="ultralytics run name")
    args = parser.parse_args()
    main(args)
