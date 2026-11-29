import os
import shutil
import zipfile
from pathlib import Path
from PIL import Image

CLASS_MAPPING = {
    "FCT": "STR",
    "NCS": "DEB",
    "NOR": "NORM",
    "BLD": "BACK",
}
VALID_CLASSES = {"ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

COHORTS = [
    ("curated_tcga_20k", Path("data/STARC-9/Validation_data/CURATED-TCGA-CRC-HE-VAL-20K-NORMALIZED.zip")),
    ("stanford_large_54k", Path("data/STARC-9/Validation_data/STANFORD-CRC-HE-VAL-LARGE-NORMALIZED.zip")),
    ("stanford_small_18k", Path("data/STARC-9/Validation_data/STANFORD-CRC-HE-VAL-SMALL-NORMALIZED.zip")),
]

OUT_COHORTS = Path("data/STARC-9-Unpacked/val_cohorts")
OUT_VAL = Path("data/STARC-9-Unpacked/val")


def main():
    if OUT_VAL.exists():
        shutil.rmtree(OUT_VAL)
    if OUT_COHORTS.exists():
        shutil.rmtree(OUT_COHORTS)
    OUT_VAL.mkdir(parents=True, exist_ok=True)
    for c in VALID_CLASSES:
        (OUT_VAL / c).mkdir(parents=True, exist_ok=True)

    grand_total = 0
    for cohort_name, zip_path in COHORTS:
        assert zip_path.exists(), f"Missing {zip_path}"
        c_dir = OUT_COHORTS / cohort_name
        for c in VALID_CLASSES:
            (c_dir / c).mkdir(parents=True, exist_ok=True)

        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                p = Path(info.filename)
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                raw_cls = p.parent.name
                mapped_cls = CLASS_MAPPING.get(raw_cls, raw_cls)
                assert mapped_cls in VALID_CLASSES, f"Unexpected class {raw_cls} in {info.filename}"

                dst_cohort = c_dir / mapped_cls / p.name
                with zf.open(info, "r") as src, open(dst_cohort, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                dst_combined = OUT_VAL / mapped_cls / f"{cohort_name}__{p.name}"
                os.link(dst_cohort, dst_combined)
                extracted += 1

        # Verify sample images per class
        per_cls = {}
        for c in sorted(VALID_CLASSES):
            imgs = sorted((c_dir / c).iterdir())
            per_cls[c] = len(imgs)
            # Check first and last image open cleanly
            if imgs:
                for check_p in (imgs[0], imgs[-1]):
                    with Image.open(check_p) as im:
                        im.verify()
        grand_total += extracted
        print(f"[{cohort_name}] Extracted & verified {extracted} images: {per_cls}")

    # Verify data/STARC-9-10percent/val symlink
    val_link = Path("data/STARC-9-10percent/val")
    print(f"\nval symlink: {val_link} -> {os.readlink(val_link)} | exists={val_link.exists()}")
    total_via_link = sum(len(list((val_link / c).iterdir())) for c in VALID_CLASSES)
    print(f"Combined val total ({grand_total} extracted, {total_via_link} via symlink):")
    for c in sorted(VALID_CLASSES):
        print(f"  {c:4s}: {len(list((val_link / c).iterdir()))}")


if __name__ == "__main__":
    main()
