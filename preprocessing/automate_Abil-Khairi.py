import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RESAMPLE = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(raw_dir: Path) -> pd.DataFrame:
    """Scan raw_dir for image files grouped by top-level class folders."""
    rows = []
    raw_dir = Path(raw_dir)
    for cls_dir in raw_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        for path in cls_dir.rglob("*"):
            if path.suffix.lower() in EXTS:
                rows.append(
                    {
                        "abs_path": path.resolve(),
                        "rel_path": path.relative_to(raw_dir),
                        "label": cls_dir.name,
                    }
                )
    if not rows:
        raise FileNotFoundError(f"Tidak menemukan berkas citra di {raw_dir.resolve()}")
    return pd.DataFrame(rows)


def preprocess_one(src: Path, dst: Path, size: int) -> None:
    """Resize + center-crop image to square JPEG."""
    with Image.open(src) as im:
        im = im.convert("RGB")
        im = ImageOps.fit(im, (size, size), method=RESAMPLE)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=95)


def main(raw_dir: str, out_dir: str, img_size: int, val_ratio: float, seed: int) -> None:
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = list_images(raw_path)
    labels = sorted(df["label"].unique())
    label2id = {label: idx for idx, label in enumerate(labels)}
    df["y"] = df["label"].map(label2id)

    train_df, valid_df = train_test_split(
        df, test_size=val_ratio, random_state=seed, stratify=df["y"]
    )

    for split, sdf in [("train", train_df), ("valid", valid_df)]:
        for row in tqdm(
            sdf.to_dict("records"),
            total=len(sdf),
            desc=f"Processing {split}",
        ):
            rel = Path(row["label"]) / Path(row["rel_path"]).name
            dst = out_path / f"images_{split}" / rel.with_suffix(".jpg")
            preprocess_one(row["abs_path"], dst, img_size)

    def export_index(frame: pd.DataFrame, filename: str) -> None:
        export_df = frame.copy()
        export_df = export_df[["rel_path", "label", "y"]].rename(
            columns={"rel_path": "filepath"}
        )
        export_df.to_csv(out_path / filename, index=False)

    export_index(train_df, "train_index.csv")
    export_index(valid_df, "valid_index.csv")

    with open(out_path / "schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "labels": labels,
                "label2id": label2id,
                "img_size": img_size,
                "val_ratio": val_ratio,
                "raw_dir": str(raw_path),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automatisasi preprocessing Diabetic Retinopathy"
    )
    parser.add_argument("--raw_dir", default="diabeticRetinophaty_raw")
    parser.add_argument(
        "--out_dir", default="preprocessing/diabeticRetinophaty_preprocessing"
    )
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(**vars(args))
