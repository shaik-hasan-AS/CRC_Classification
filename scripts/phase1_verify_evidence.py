import ast
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, os.getcwd())
from scripts.train_grouped_transfer import build_splits_from_config


def _hash_image(task):
    ds_name, cls_name, path = task
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        # Exact pixel sha1 at native resolution
        raw_sha1 = hashlib.sha1(rgb.tobytes()).hexdigest()
        # 16x16 grayscale quantized perceptual signature (robust to format/resize 150<->224<->256)
        small = np.asarray(rgb.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
        diff = (small[:, 1:] > small[:, :-1]).tobytes()
        dhash_hex = hashlib.sha1(diff).hexdigest()[:16]
        # 8x8 RGB mean thumbnail fingerprint
        thumb = np.asarray(rgb.resize((8, 8), Image.BILINEAR), dtype=np.uint8) // 16
        rgb8_hex = hashlib.sha1(thumb.tobytes()).hexdigest()[:16]
    return ds_name, cls_name, path, raw_sha1, dhash_hex, rgb8_hex


def collect_images(root, ds_name):
    tasks = []
    root_p = Path(root)
    for cls_dir in sorted(root_p.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                tasks.append((ds_name, cls_dir.name, str(p)))
    return tasks


def check_item1_frozen_scripts():
    print("\n" + "=" * 70)
    print("ITEM 1: AUDIT OF FROZEN EVALUATION SCRIPTS")
    print("=" * 70)
    for sp in [
        "scripts/eval_frozen_external.py",
        "scripts/audit_crc5000_diag.py",
    ]:
        src = Path(sp).read_text()
        has_backward = "backward(" in src
        has_optim = "optim." in src or "Optimizer" in src
        has_train_call = ".train(" in src
        has_no_grad = "@torch.no_grad()" in src
        has_eval_call = ".eval()" in src
        print(
            f"  {Path(sp).name}: no_grad={has_no_grad}, model.eval()={has_eval_call}, "
            f"backward={has_backward}, optim={has_optim}, model.train()={has_train_call}"
        )


def check_item2_overlap():
    print("\n" + "=" * 70)
    print("ITEM 2: PROVENANCE & IMAGE OVERLAP AUDIT (PIXEL SHA1 + DHASH)")
    print("=" * 70)
    cohorts = [
        ("NCT100K", "data/NCT-CRC-HE-100K"),
        ("VAL7K", "data/CRC-VAL-HE-7K"),
        ("CRC5000", "data/CRC-5000_mapped"),
        ("STARC_TCGA20K", "data/STARC-9-Unpacked/val_cohorts/curated_tcga_20k"),
        ("STARC_STANL54K", "data/STARC-9-Unpacked/val_cohorts/stanford_large_54k"),
        ("STARC_STANS18K", "data/STARC-9-Unpacked/val_cohorts/stanford_small_18k"),
    ]
    tasks = []
    counts = {}
    for name, path in cohorts:
        t = collect_images(path, name)
        counts[name] = len(t)
        tasks.extend(t)
    print(f"  Image counts: {counts} (Total hashed: {len(tasks)})")

    by_ds_sha = defaultdict(set)
    by_ds_dhash = defaultdict(set)
    by_ds_rgb8 = defaultdict(set)
    dup_within = defaultdict(int)
    starc9_by_sha = defaultdict(list)
    starc9_by_dhash = defaultdict(list)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for ds, cls_n, path, sha1, dh, r8 in ex.map(_hash_image, tasks, chunksize=512):
            if sha1 in by_ds_sha[ds]:
                dup_within[ds] += 1
            by_ds_sha[ds].add(sha1)
            by_ds_dhash[ds].add(dh)
            by_ds_rgb8[ds].add(r8)
            if ds.startswith("STARC_"):
                starc9_by_sha[sha1].append((ds, path, sha1, dh))
                starc9_by_dhash[dh].append((ds, path, sha1, dh))

    # Export exact STARC-9 duplicate pairs (both SHA-1 and 16x16 dHash matches)
    pair_map = {}
    for match_kind, bucket in [("sha1", starc9_by_sha), ("dhash", starc9_by_dhash)]:
        for key, occs in bucket.items():
            if len(occs) < 2:
                continue
            occs_s = sorted(occs, key=lambda x: (x[0], x[1]))
            for i in range(len(occs_s)):
                for j in range(i + 1, len(occs_s)):
                    ds_a, p_a, s_a, d_a = occs_s[i]
                    ds_b, p_b, s_b, d_b = occs_s[j]
                    pair_key = (p_a, p_b)
                    pair_map[pair_key] = {
                        "cohort_a": ds_a,
                        "path_a": p_a,
                        "cohort_b": ds_b,
                        "path_b": p_b,
                        "sha1_match": (s_a == s_b),
                        "dhash_match": (d_a == d_b),
                        "scope": "within_cohort" if ds_a == ds_b else "cross_cohort",
                        "sha1_a": s_a,
                        "sha1_b": s_b,
                        "dhash_a": d_a,
                        "dhash_b": d_b,
                    }

    os.makedirs("results", exist_ok=True)
    dup_csv = Path("results/starc9_duplicate_pairs.csv")
    fieldnames = [
        "scope", "cohort_a", "path_a", "cohort_b", "path_b",
        "sha1_match", "dhash_match", "sha1_a", "sha1_b", "dhash_a", "dhash_b",
    ]
    rows_sorted = sorted(
        pair_map.values(),
        key=lambda r: (r["scope"], r["cohort_a"], r["cohort_b"], r["path_a"], r["path_b"]),
    )
    with open(dup_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_sorted)
    print(f"  Saved {len(rows_sorted)} STARC-9 duplicate pairs to {dup_csv}")

    print(f"  Within-cohort exact-pixel duplicates: {dict(dup_within)}")
    names = [c[0] for c in cohorts]
    print("  Pairwise overlaps (exact_pixel_sha1 / 16x16_dhash / 8x8_quantized_rgb):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            s_ov = len(by_ds_sha[a] & by_ds_sha[b])
            d_ov = len(by_ds_dhash[a] & by_ds_dhash[b])
            r_ov = len(by_ds_rgb8[a] & by_ds_rgb8[b])
            both = len(
                set() if s_ov == 0 and d_ov == 0 else (by_ds_sha[a] & by_ds_sha[b])
            )
            if s_ov or d_ov or r_ov:
                print(f"    {a:15s} <-> {b:15s}: sha1={s_ov:5d}, dhash={d_ov:5d}, rgb8={r_ov:5d}")
            else:
                print(f"    {a:15s} <-> {b:15s}: 0 / 0 / 0")


def check_item3_grouped_splits():
    print("\n" + "=" * 70)
    print("ITEM 3: GROUPED SPLIT LEAKAGE AUDIT")
    print("=" * 70)
    pairs = [
        ("CRC-5000", "configs/grouped_crc5000.yaml"),
        ("EBHI-SEG", "configs/grouped_ebhi.yaml"),
        ("CRC-HGD-v1", "configs/grouped_hgd.yaml"),
    ]
    for name, cfg_path in pairs:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        c1, sp1, gr1 = build_splits_from_config(cfg)
        ov_tv = gr1["train"] & gr1["val"]
        ov_tt = gr1["train"] & gr1["test"]
        ov_vt = gr1["val"] & gr1["test"]
        # Verify item-level paths disjoint too
        p_tr = {x[0] for x in sp1["train"]}
        p_va = {x[0] for x in sp1["val"]}
        p_te = {x[0] for x in sp1["test"]}
        print(
            f"  [{name}] build_splits_from_config | "
            f"n=({len(p_tr)}, {len(p_va)}, {len(p_te)}) | "
            f"groups=({len(gr1['train'])}, {len(gr1['val'])}, {len(gr1['test'])}) | "
            f"group_overlap=({len(ov_tv)}, {len(ov_tt)}, {len(ov_vt)}) | "
            f"path_overlap=({len(p_tr&p_va)}, {len(p_tr&p_te)}, {len(p_va&p_te)})"
        )
        # Inspect group structure details & potential hidden multi-class / same-prefix leakage
        grp_to_classes = defaultdict(set)
        grp_to_splits = defaultdict(set)
        for sname in ["train", "val", "test"]:
            for p, ci, g in sp1[sname]:
                grp_to_classes[g].add(c1[ci])
                grp_to_splits[g].add(sname)
        multi_cls_groups = {g: sorted(cs) for g, cs in grp_to_classes.items() if len(cs) > 1}
        print(f"    Groups spanning >1 class count: {len(multi_cls_groups)}")
        if name == "EBHI-SEG":
            prefixes = sorted(set(g for s in gr1.values() for g in s))
            print(f"    Sample EBHI-SEG group IDs (first 15 / {len(prefixes)}): {prefixes[:15]}")
            # Check if any case has lowercase vs uppercase collision or missing hyphen
            raw_files = [Path(x[0]).name for s in sp1.values() for x in s]
            no_hyphen = [fn for fn in raw_files if "-" not in fn]
            print(f"    EBHI-SEG filenames without '-': {len(no_hyphen)} -> {no_hyphen[:5]}")
        elif name == "CRC-HGD-v1":
            all_g = sorted(g for s in gr1.values() for g in s)
            norm_g = [g for g in all_g if g.startswith("NORM_")]
            mix_g = [g for g in all_g if g.startswith("MIXED_")]
            case_g = [g for g in all_g if g.startswith("CASE_")]
            print(f"    CRC-HGD-v1 groups: CASE={len(case_g)}, NORM={norm_g}, MIXED={mix_g}")
            # Check filenames in Mixed & Normal
            for cname in ["Mixed_Normal_Tumoral_Colon", "Normal_Colon"]:
                fns = [Path(x[0]).name for s in sp1.values() for x in s if c1[x[1]] == cname]
                print(f"      {cname} ({len(fns)}): {sorted(fns)[:10]}")
        elif name == "CRC-5000":
            # Check exact slide variants e.g. 01 vs 01b, 10 vs 10c
            raw_slides = Counter()
            for s in sp1.values():
                for p, _, _ in s:
                    m = re.search(r"(CRC-Prim-HE-[^_]+)", Path(p).name)
                    if m:
                        raw_slides[m.group(1)] += 1
            print(f"    CRC-5000 raw slide tags: {dict(sorted(raw_slides.items()))}")


def check_item4_three_seeds():
    print("\n" + "=" * 70)
    print("ITEM 4: THREE-SEED RUN CONFIGS & W&B VERIFICATION")
    print("=" * 70)
    # 1. Baseline+KD configs
    for s in [42, 43, 44]:
        cfg = yaml.safe_load(open(f"configs/kd_baseline_seed{s}.yaml"))
        print(
            f"  [Baseline+KD seed={s}] project.seed={cfg['project']['seed']}, epochs={cfg['training']['epochs']}, "
            f"opt={cfg['training']['optimizer']}, lr={cfg['training']['lr']}, warmup={cfg['training']['warmup_epochs']}, "
            f"patience={cfg['training']['early_stopping_patience']}, sn={cfg['model']['use_stain_norm']}, "
            f"ms={cfg['model']['use_multiscale']}, se={cfg['model']['use_se_block']}, mask={cfg['data']['augmentation']['use_foreground_masking']}"
        )
    # 2. Scan all wandb runs for 3-seed MedLite KD and ablations
    print("\n  Relevant W&B runs for MedLite-CRC KD & Ablations:")
    for cfg_p in sorted(Path("wandb").glob("run-*/files/config.yaml")):
        raw = yaml.safe_load(open(cfg_p))
        proj = raw.get("project", {}).get("value", {})
        if not isinstance(proj, dict):
            continue
        pname = proj.get("name", "")
        if any(k in pname for k in ["KD-MobileNet", "Ablation", "Experiment", "Seed", "BaselineCNN"]):
            tr = raw.get("training", {}).get("value", {})
            md = raw.get("model", {}).get("value", {})
            da = raw.get("data", {}).get("value", {})
            out_log = cfg_p.parent / "output.log"
            best_line = ""
            if out_log.exists():
                for line in out_log.read_text(errors="ignore").splitlines():
                    if "Best checkpoint:" in line or "Best val accuracy:" in line or "Early stopping" in line:
                        best_line += line.strip() + " | "
            print(
                f"    {cfg_p.parent.parent.name}: name={pname}, seed={proj.get('seed')}, "
                f"ep={tr.get('epochs')}, opt={tr.get('optimizer')}, lr={tr.get('lr')}, "
                f"wu={tr.get('warmup_epochs')}, pat={tr.get('early_stopping_patience')}, "
                f"kd={tr.get('use_kd')}, mask={da.get('augmentation', {}).get('use_foreground_masking')}, "
                f"sn={md.get('use_stain_norm')}, ms={md.get('use_multiscale')}, se={md.get('use_se_block')} || {best_line[:120]}"
            )


def check_item5_patient_ids():
    print("\n" + "=" * 70)
    print("ITEM 5: CRC-VAL-HE-7K PATIENT IDENTIFIER AUDIT")
    print("=" * 70)
    csv_path = Path("outputs/predictions_crc_val_7k/all_models_crc_val_7k.csv")
    rows = list(csv.DictReader(open(csv_path)))
    tokens = []
    tcga_barcodes = 0
    bad_pat = []
    for r in rows:
        fn = Path(r["filename"]).name
        m = re.match(r"^[A-Z]+-TCGA-([A-Z0-9]+)\.tif$", fn)
        if m:
            tokens.append(m.group(1))
        else:
            bad_pat.append(fn)
        if re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", fn):
            tcga_barcodes += 1
    disk_files = [p.name for p in Path("data/CRC-VAL-HE-7K").rglob("*.tif")]
    print(f"  all_models_crc_val_7k.csv rows: {len(rows)} | disk .tif files: {len(disk_files)}")
    print(f"  Regex match CLS-TCGA-<TOKEN>.tif: {len(tokens)}/{len(rows)}, non-matching: {bad_pat}")
    print(f"  Unique <TOKEN> count: {len(set(tokens))}/{len(tokens)} (token lengths: {Counter(len(t) for t in tokens)})")
    print(f"  Standard TCGA patient barcodes (TCGA-XX-XXXX) found: {tcga_barcodes}")
    print(f"  Sample filenames: {[r['filename'] for r in rows[:5]]}")


if __name__ == "__main__":
    check_item1_frozen_scripts()
    check_item2_overlap()
    check_item3_grouped_splits()
    check_item4_three_seeds()
    check_item5_patient_ids()
