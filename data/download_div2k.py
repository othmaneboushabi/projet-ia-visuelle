from pathlib import Path
import argparse
import random
import urllib.request
import zipfile


FILES = {
    "train": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "valid": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f"Deja present: {output}")
        return
    print(f"Téléchargement: {url}")
    urllib.request.urlretrieve(url, output)


def limit_images(directory: Path, count: int, seed: int) -> None:
    files = sorted(directory.glob("*"))
    random.Random(seed).shuffle(files)
    keep = set(files[:count])
    for path in files[count:]:
        path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/DIV2K")
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--val-count", type=int, default=50)
    args = parser.parse_args()

    base = Path(args.output)
    base.mkdir(parents=True, exist_ok=True)
    for split, url in FILES.items():
        zip_path = base / f"{split}.zip"
        download(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(base)
        zip_path.unlink()

    limit_images(base / "DIV2K_train_HR", args.train_count, 7)
    limit_images(base / "DIV2K_valid_HR", args.val_count, 19)
    print("Dataset prêt dans", base)


if __name__ == "__main__":
    main()
