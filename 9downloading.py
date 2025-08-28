
import pathlib, requests, pandas as pd, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# configuration 
datasets = [
    {
        "csv": "/Users/jiaweixu/Desktop/project/balanced_metadata_2025-07-20.csv",
        "img_dir": "/Users/jiaweixu/Desktop/project/images_balanced",
        "fail_txt": "fail_ids_balanced.txt"
    },
    {
        "csv": "/Users/jiaweixu/Desktop/project/metadata_with_latest.csv",
        "img_dir": "/Users/jiaweixu/Desktop/project/images_imbalanced",
        "fail_txt": "fail_ids_imbalanced.txt"
    }
]

API_ROOT    = "https://api.isic-archive.com/api/v2"
HEADERS     = {"User-Agent": "ISIC-bulk-downloader/0.5", "Accept": "application/json"}
MAX_RETRY   = 3
MAX_WORKERS = 8

# helpers 
def pick_file_url(files: dict) -> str:
    """Prefer full image; otherwise largest thumbnail."""
    if "full" in files:
        return files["full"]["url"]
    thumbs = {k: v for k, v in files.items() if k.startswith("thumbnail_")}
    if thumbs:
        key = max(thumbs, key=lambda k: int(k.split("_")[1]))
        return thumbs[key]["url"]
    raise RuntimeError("no downloadable file")

def get_download_url(isic_id: str) -> str:
    meta_url = f"{API_ROOT}/images/{isic_id}?include=files"
    r = requests.get(meta_url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return pick_file_url(r.json().get("files", {}))

def download_one(isic_id: str, save_dir: pathlib.Path) -> bool:
    try:
        url = get_download_url(isic_id)
        r = requests.get(url, timeout=40)
        r.raise_for_status()
        (save_dir / f"{isic_id}.jpg").write_bytes(r.content)
        return True
    except Exception:
        return False

def download_with_retry(isic_id, save_dir, max_retry=MAX_RETRY):
    for _ in range(max_retry):
        if download_one(isic_id, save_dir):
            return True
        time.sleep(1)
    return False

def batch_download(isic_ids, save_dir, max_workers=MAX_WORKERS):
    fail_ids = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut2id = {ex.submit(download_with_retry, i, save_dir): i for i in isic_ids}
        pbar = tqdm(total=len(isic_ids), desc=save_dir.name)
        for fut in as_completed(fut2id):
            if not fut.result():
                fail_ids.append(fut2id[fut])
            pbar.update(1)
        pbar.close()
    return fail_ids

for ds in datasets:
    save_dir = pathlib.Path(ds["img_dir"]); save_dir.mkdir(exist_ok=True)
    ids = pd.read_csv(ds["csv"])['isic_id'].astype(str).tolist()

    print(f"\nDownloading {len(ids)} images from {ds['csv']} ...")
    failed = batch_download(ids, save_dir)

    ok = len(ids) - len(failed)
    print(f"Done. Success: {ok}  Fail: {len(failed)}")
    if failed:
        with open(ds["fail_txt"], "w") as f:
            f.write("\n".join(failed))
        print(f"Failed IDs saved to {ds['fail_txt']}")

print(" All downloads finished.")
