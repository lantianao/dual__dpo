"""
下载 LIBERO-Goal HDF5 数据

Usage:
    python download_libero_goal.py
"""

import zipfile
import urllib.request
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("/home/haodong/566/data/libero_goal_hdf5")
URL = "https://utexas.box.com/shared/static/iv5e4dos8yy2b212pkzkpxu9wbdgjfeg.zip"


class ProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "libero_goal.zip"

    print(f"Downloading libero_goal to {zip_path} ...")
    with ProgressBar(unit="B", unit_scale=True, miniters=1) as t:
        urllib.request.urlretrieve(URL, zip_path, reporthook=t.update_to)

    print("Extracting ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)

    zip_path.unlink()
    print(f"Done! Data saved to {DATA_DIR}")


if __name__ == "__main__":
    main()
