
"""
ISIC bulk downloader with class-based folders & resume support
"""

import pathlib, requests, time, shutil
import pandas as pd
from typing import Dict

# coloured console output 
try:
    from colorama import Fore, Style; Style.use = True          # type: ignore
    OK, FAIL, INFO, DIM, RESET = Fore.GREEN, Fore.RED, Fore.CYAN, Style.DIM, Style.RESET_ALL
except ImportError:
    OK = FAIL = INFO = DIM = RESET = ""

ROOT      = pathlib.Path("/Users/jiaweixu/Desktop/project")
CSV_META  = ROOT / "isic_to_tag_fst_stratified_3000.csv"
OUTROOT   = ROOT / "tagging_images"
LOG_OK    = OUTROOT / "download_ok.log"
LOG_FAIL  = OUTROOT / "download_failed.log"
OUTROOT.mkdir(parents=True, exist_ok=True)

#  constants 
API_ROOT         = "https://api.isic-archive.com/api/v2"
HEADERS          = {"User-Agent": "ISIC-bulk-downloader/0.5", "Accept": "application/json"}
TARGET_PER_CLASS = 1500
RETRIES_MAX      = 4

#  load metadata
print(f"{INFO}Reading metadata…{RESET}")
df = pd.read_csv(CSV_META, usecols=["isic_id", "diagnosis_1"])
df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]
id2diag: Dict[str, str] = dict(zip(df["isic_id"], df["diagnosis_1"]))

# ensure class folders
for d in ["Benign", "Malignant"]:
    (OUTROOT / d).mkdir(parents=True, exist_ok=True)

# move stray files back into class sub-folder (idempotent) 
moved = 0
for jpg in OUTROOT.glob("ISIC_*.jpg"):
    diag = id2diag.get(jpg.stem)
    if diag and not (OUTROOT / diag / jpg.name).exists():
        shutil.move(jpg, OUTROOT / diag / jpg.name)
        moved += 1
if moved:
    print(f"{INFO}Re-homed {moved} orphaned images{RESET}")

# helpers 
def read_ids(path: pathlib.Path) -> set[str]:
    return set(path.read_text().split()) if path.exists() else set()

done_ok     = read_ids(LOG_OK)
done_failed = read_ids(LOG_FAIL)

session = requests.Session(); session.headers.update(HEADERS)

def pick_file_url(files: dict) -> str:
    if "full" in files:
        return files["full"]["url"]
    thumbs = {k: v for k, v in files.items() if k.startswith("thumbnail_")}
    best   = max(thumbs, key=lambda k: int(k.split("_")[1]))
    return thumbs[best]["url"]

def get_image_url(isic_id: str) -> str:
    meta = session.get(f"{API_ROOT}/images/{isic_id}?include=files", timeout=20).json()
    return pick_file_url(meta["files"])

def download(isic_id: str, dst: pathlib.Path) -> bool:
    backoff = 3
    for attempt in range(1, RETRIES_MAX + 1):
        try:
            data = session.get(get_image_url(isic_id), timeout=40).content
            tmp = dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
            return True
        except Exception as e:
            if attempt == RETRIES_MAX:
                print(f"{FAIL}× {isic_id}: {e}{RESET}"); return False
            print(f"{DIM}Retry {isic_id} in {backoff}s ({attempt}/{RETRIES_MAX}){RESET}")
            time.sleep(backoff); backoff *= 2
    return False

# counters 
counter = {
    "Benign":    len(list((OUTROOT / "Benign").glob("ISIC_*.jpg"))),
    "Malignant": len(list((OUTROOT / "Malignant").glob("ISIC_*.jpg")))
}
print(f"{INFO}Initial counts: {counter}{RESET}")

# main loop 
for idx, isic_id in enumerate(id2diag, 1):
    diag = id2diag[isic_id]
    if counter[diag] >= TARGET_PER_CLASS:        # quota reached
        continue
    if isic_id in done_ok:                       # already downloaded
        counter[diag] += 1; continue

    dst = OUTROOT / diag / f"{isic_id}.jpg"
    if dst.exists():
        done_ok.add(isic_id); counter[diag] += 1; continue

    print(f"[{idx}/{len(id2diag)}] {isic_id} ({diag}) … ", end="", flush=True)
    if download(isic_id, dst):
        done_ok.add(isic_id); counter[diag] += 1
        LOG_OK.write_text("\n".join(sorted(done_ok)))
        print(f"{OK}done{RESET}")
    else:
        done_failed.add(isic_id)
        LOG_FAIL.write_text("\n".join(sorted(done_failed)))

    if all(v >= TARGET_PER_CLASS for v in counter.values()):
        print(f"{OK}\nReached {TARGET_PER_CLASS} per class. Stopping.{RESET}")
        break

print(f"""{INFO}
========== Finished ==========
Downloads per class: {counter}
OK log:     {LOG_OK}
Failed log: {LOG_FAIL}{RESET}
""")
