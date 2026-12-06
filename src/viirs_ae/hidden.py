#!/usr/bin/env python3
"""THESIS_DD2 V4-A1: VIIRS temporal denoising autoencoder.

Run from project root:
python -m viirs_ae.hidden

V3 is imported only to reuse its verified data/window/model utilities.
The V3 source file and all V3 outputs remain unchanged.
"""
from __future__ import annotations
import argparse, json, random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
from . import observed as v3

OUT_ROOT = ROOT / "03_Results/38_VIIRS_AE_V4_A1_Denoising_Corrected"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def fixed_corruption(Xflat, Y, M, rate, seed, window_length):
    """Corrupt only originally observed input cells; preserve Y and target M."""
    rng = np.random.default_rng(seed)
    x = Xflat.reshape(len(Y), window_length, 3).copy()
    hidden = np.zeros_like(M, dtype=np.float32)
    for i in range(len(Y)):
        valid = np.flatnonzero(M[i] > .5)
        if len(valid):
            n = min(len(valid), max(1, int(np.ceil(len(valid) * rate))))
            hidden[i, rng.choice(valid, size=n, replace=False)] = 1.
    x[:, :, 0][hidden > .5] = 0.
    x[:, :, 1][hidden > .5] = 0.
    return x.reshape(len(Y), -1).astype(np.float32), hidden

def stochastic_corruption(xb, mb, rate, window_length):
    """Fresh train corruption on each batch; original target mask is unchanged."""
    x = xb.view(len(xb), window_length, 3).clone()
    observed = mb > .5
    hidden = (torch.rand_like(mb) < rate) & observed
    for i in range(len(x)):
        valid = torch.nonzero(observed[i], as_tuple=False).flatten()
        if valid.numel() and not hidden[i].any():
            j = torch.randint(valid.numel(), (1,), device=valid.device)
            hidden[i, valid[j]] = True
    x[:, :, 0][hidden] = 0.
    x[:, :, 1][hidden] = 0.
    return x.reshape(len(x), -1), hidden.float()

def metrics(model, loader, device, hidden_mask=None):
    model.eval()
    sums = {"all_sq": 0., "all_abs": 0., "all_n": 0.,
            "hidden_sq": 0., "hidden_abs": 0., "hidden_n": 0.}
    latents, offset = [], 0
    with torch.no_grad():
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            pred, z = model(xb)
            sums["all_sq"] += (((pred-yb)**2)*mb).sum().item()
            sums["all_abs"] += (torch.abs(pred-yb)*mb).sum().item()
            sums["all_n"] += mb.sum().item()
            if hidden_mask is not None:
                hm = torch.as_tensor(hidden_mask[offset:offset+len(yb)], device=device)
                sums["hidden_sq"] += (((pred-yb)**2)*hm).sum().item()
                sums["hidden_abs"] += (torch.abs(pred-yb)*hm).sum().item()
                sums["hidden_n"] += hm.sum().item()
            latents.append(z.cpu().numpy()); offset += len(yb)
    n = sums["all_n"]
    mse = sums["all_sq"]/n
    out = {"all_observed_mse": mse, "all_observed_rmse": float(np.sqrt(mse)),
           "all_observed_mae": sums["all_abs"]/n,
           "all_observed_cells": int(n)}
    if hidden_mask is not None:
        hn = sums["hidden_n"]
        if hn <= 0: raise RuntimeError("No artificially hidden validation/test cells.")
        hmse = sums["hidden_sq"]/hn
        out.update({"artificially_hidden_mse": hmse,
                    "artificially_hidden_rmse": float(np.sqrt(hmse)),
                    "artificially_hidden_mae": sums["hidden_abs"]/hn,
                    "artificially_hidden_cells": int(hn)})
    return out, np.concatenate(latents)

def save_latents(z, meta, prefix, out):
    cols = [f"latent_{i+1}" for i in range(z.shape[1])]
    df = meta.copy()
    for i, c in enumerate(cols): df[c] = z[:, i]
    df.to_csv(out/f"{prefix}_window_latent.csv", index=False)
    g = df.groupby("pixel_id", sort=False)[cols]
    agg = pd.concat([g.mean().add_suffix("_mean"),
                     g.std(ddof=0).fillna(0).add_suffix("_std"),
                     g.size().rename("n_windows")], axis=1).reset_index()
    agg.to_csv(out/f"{prefix}_pixel_latent_aggregated.csv", index=False)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=v3.SEED)
    p.add_argument("--mask-rate", type=float, default=.15)
    p.add_argument("--epochs", type=int, default=v3.MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=v3.PATIENCE)
    args = p.parse_args()
    if not 0 < args.mask_rate < 1: raise ValueError("--mask-rate must be between 0 and 1.")
    seed_all(args.seed)
    device = v3.choose_device()

    out = OUT_ROOT/f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)

    tr_ids, tr_dates, Xtr0, Mtr0 = v3.load_pair(v3.REQUIRED_FILES["train_x"], v3.REQUIRED_FILES["train_m"], "train")
    va_ids, va_dates, Xva0, Mva0 = v3.load_pair(v3.REQUIRED_FILES["val_x"], v3.REQUIRED_FILES["val_m"], "validation")
    te_ids, te_dates, Xte0, Mte0 = v3.load_pair(v3.REQUIRED_FILES["test_x"], v3.REQUIRED_FILES["test_m"], "test")
    if not (np.array_equal(tr_ids, va_ids) and np.array_equal(tr_ids, te_ids)):
        raise ValueError("Pixel IDs/order differ across temporal splits.")
    if not (tr_dates.max() < va_dates.min() and va_dates.max() < te_dates.min()):
        raise ValueError("Temporal splits overlap or are not chronological.")

    keep = Mtr0.sum(axis=1) > 0
    excluded = tr_ids[~keep].tolist()
    ids = tr_ids[keep]
    Xtr0, Mtr0 = Xtr0[keep], Mtr0[keep]
    Xva0, Mva0 = Xva0[keep], Mva0[keep]
    Xte0, Mte0 = Xte0[keep], Mte0[keep]

    tr = v3.build_windows(Xtr0, Mtr0, tr_dates, ids, v3.WINDOW_LENGTH, v3.WINDOW_STRIDE)
    va = v3.build_windows(Xva0, Mva0, va_dates, ids, v3.WINDOW_LENGTH, v3.WINDOW_STRIDE)
    te = v3.build_windows(Xte0, Mte0, te_dates, ids, v3.WINDOW_LENGTH, v3.WINDOW_STRIDE)
    Xtr,Ytr,Mtr,metatr,ntr = tr
    Xva,Yva,Mva,metava,nva = va
    Xte,Yte,Mte,metate,nte = te

    Xva_c, Hva = fixed_corruption(Xva,Yva,Mva,args.mask_rate,args.seed+1,v3.WINDOW_LENGTH)
    Xte_c, Hte = fixed_corruption(Xte,Yte,Mte,args.mask_rate,args.seed+2,v3.WINDOW_LENGTH)

    train_loader = v3.make_loader(Xtr,Ytr,Mtr,v3.BATCH_SIZE,True)
    val_loader = v3.make_loader(Xva_c,Yva,Mva,v3.BATCH_SIZE,False)
    test_loader = v3.make_loader(Xte_c,Yte,Mte,v3.BATCH_SIZE,False)
    model = v3.WindowAutoencoder(v3.WINDOW_LENGTH*3,v3.HIDDEN_DIM,v3.LATENT_DIM,v3.WINDOW_LENGTH).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=v3.LEARNING_RATE,weight_decay=v3.WEIGHT_DECAY)

    best, best_epoch, wait = float("inf"), 0, 0
    history=[]
    ckpt=out/"best_v4_a1_denoising_autoencoder.pt"
    print("Device:",device,"| retained pixels:",len(ids))
    print("Window samples train/validation/test:",len(Xtr),len(Xva),len(Xte))
    print("Artificial mask rate:",args.mask_rate)

    for epoch in range(1,args.epochs+1):
        model.train(); train_sq=train_n=0.
        for xb,yb,mb in train_loader:
            xb,yb,mb=xb.to(device),yb.to(device),mb.to(device)
            xbc, hidden_batch = stochastic_corruption(
                xb, mb, args.mask_rate, v3.WINDOW_LENGTH
            )
            optimizer.zero_grad()
            pred,_=model(xbc)
            # Optimize reconstruction only at deliberately hidden valid cells.
            sq=(((pred-yb)**2)*hidden_batch).sum()
            count=hidden_batch.sum()
            loss=sq/count.clamp_min(1.)
            loss.backward(); optimizer.step()
            train_sq+=sq.item(); train_n+=count.item()
        train_mse=train_sq/max(train_n,1.)
        vm,_=metrics(model,val_loader,device,Hva)
        score=vm["artificially_hidden_mse"]
        history.append({"epoch":epoch,"train_all_observed_mse":train_mse,**{f"validation_{k}":v for k,v in vm.items()}})
        if score < best:
            best,best_epoch,wait=score,epoch,0
            torch.save({"model_state_dict":model.state_dict(),"seed":args.seed,
                        "mask_rate":args.mask_rate,"window_length":v3.WINDOW_LENGTH,
                        "stride":v3.WINDOW_STRIDE,"latent_dim":v3.LATENT_DIM,
                        "hidden_dim":v3.HIDDEN_DIM,"batch_size":v3.BATCH_SIZE,
                        "learning_rate":v3.LEARNING_RATE,"weight_decay":v3.WEIGHT_DECAY,
                        "checkpoint_selection_metric":"validation_artificially_hidden_mse",
                        "best_epoch":best_epoch,"best_validation_hidden_mse":best},ckpt)
        else: wait+=1
        if epoch==1 or epoch%10==0:
            print(f"Epoch {epoch:03d} | train MSE={train_mse:.6f} | val hidden MSE={score:.6f}")
        if wait>=args.patience:
            print("Early stopping at epoch",epoch); break

    saved=torch.load(ckpt,map_location=device,weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    vm,zva=metrics(model,val_loader,device,Hva)
    tm,zte=metrics(model,test_loader,device,Hte)
    # Primary latent comparison uses clean inputs for all three splits.
    # Additional validation/test embeddings from corrupted inputs quantify
    # representation sensitivity to the denoising perturbation.
    clean_train_loader=v3.make_loader(Xtr,Ytr,Mtr,v3.BATCH_SIZE,False)
    clean_val_loader=v3.make_loader(Xva,Yva,Mva,v3.BATCH_SIZE,False)
    clean_test_loader=v3.make_loader(Xte,Yte,Mte,v3.BATCH_SIZE,False)
    _,ztr_clean=metrics(model,clean_train_loader,device)
    _,zva_clean=metrics(model,clean_val_loader,device)
    _,zte_clean=metrics(model,clean_test_loader,device)
    save_latents(ztr_clean,metatr,"train_clean_input",out)
    save_latents(zva_clean,metava,"validation_clean_input",out)
    save_latents(zte_clean,metate,"test_clean_input",out)
    save_latents(zva,metava,"validation_corrupted_input",out)
    save_latents(zte,metate,"test_corrupted_input",out)
    pd.DataFrame(history).to_csv(out/"training_history.csv",index=False)
    pd.read_csv(v3.REQUIRED_FILES["split"]).to_csv(out/"input_temporal_split_manifest_copy.csv",index=False)

    report={
      "experiment":"THESIS_DD2 VIIRS Temporal Denoising Autoencoder V4-A1 Corrected",
      "experiment_type":"denoising representation learning; not forecasting",
      "created_utc":datetime.now(timezone.utc).isoformat(),"seed":args.seed,
      "device":str(device),"mask_rate":args.mask_rate,
      "window_length":v3.WINDOW_LENGTH,"stride":v3.WINDOW_STRIDE,
      "latent_dim":v3.LATENT_DIM,"hidden_dim":v3.HIDDEN_DIM,
      "optimizer":"Adam","learning_rate":v3.LEARNING_RATE,"weight_decay":v3.WEIGHT_DECAY,
      "loss":"MSE only over artificially hidden originally-observed target cells",
      "checkpoint_selection_metric":"validation artificially hidden-cell MSE",
      "best_epoch":best_epoch,"best_validation_hidden_mse":best,
      "validation_metrics":vm,"test_metrics":tm,
      "pixel_count_retained":len(ids),"excluded_pixels_no_train_observations":excluded,
      "window_samples":{"train":len(Xtr),"validation":len(Xva),"test":len(Xte)},
      "window_count_per_pixel_before_empty_filter":{"train":ntr,"validation":nva,"test":nte},
      "artificially_hidden_cells":{"validation":int(Hva.sum()),"test":int(Hte.sum())},
      "leakage_controls":[
        "Train/validation/test windows are built separately from their own temporal split.",
        "Artificial masking is restricted to originally observed input cells.",
        "Original targets and original target masks are preserved.",
        "Validation corruption is fixed and seeded for checkpoint selection.",
        "Test corruption is fixed and test is evaluated only after checkpoint selection.",
        "Temporal chronology is explicitly checked, including validation end before test start."
      ],
      "interpretation_limits":[
        "Artificial masking simulates withheld observations, not actual sensor missingness.",
        "This model does not forecast future radiance.",
        "This is VIIRS-only and does not implement multi-source fusion.",
        "Primary latent outputs use clean inputs across all splits; additional validation/test outputs from corrupted inputs are saved separately for robustness analysis.",
        "Lower reconstruction error alone does not prove better urban representation."
      ]
    }
    (out/"experiment_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\\nV4-A1 complete.")
    print("Best epoch:",best_epoch,"| validation hidden MSE:",best)
    print("Validation:",vm)
    print("Test:",tm)
    print("Output directory:",out)

if __name__=="__main__":
    main()
