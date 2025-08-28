
"""
Hot-keys
  l → Light      d → Dark       u → NotSure
  Backspace      → Undo last label

After each label:
  1. Append to tone_tags.csv
  2. Move image to {ROOT}/{diagnosis}/{tone}/
"""

import tkinter as tk
from PIL import Image, ImageTk
import pandas as pd, pathlib, shutil, sys

# paths & constants 
ROOT        = pathlib.Path("/Users/jiaweixu/Desktop/project/tagging_images")
CSV_META    = ROOT.parent / "isic_to_tag_fst_stratified_3000.csv"
CSV_OUTPUT  = ROOT / "tone_tags.csv"

MAX_SIDE = 640
TONE_KEYS = {"l": "Light", "d": "Dark", "u": "NotSure"}


# shuffle metadata → file list
meta  = pd.read_csv(CSV_META, usecols=["isic_id", "diagnosis_1"])
paths = [
    ROOT / meta.loc[i, "diagnosis_1"] / f"{meta.loc[i,'isic_id']}.jpg"
    for i in meta.sample(frac=1, random_state=0).index
]

# existing tags
tags = {}
if CSV_OUTPUT.exists():
    df_old = pd.read_csv(CSV_OUTPUT)
    tags = dict(zip(df_old.isic_id, df_old.tone_label))

print(f"labeled: {len(tags)}/{len(paths)}")

idx = 0
while idx < len(paths) and paths[idx].stem in tags:
    idx += 1

# Tk interface 
win = tk.Tk()
win.configure(bg="#222")
canvas = tk.Label(win, bg="#222")
canvas.pack(expand=True, padx=5, pady=5)

def show():
    if idx >= len(paths):
        win.quit(); return
    img = Image.open(paths[idx])
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    img = img.resize((int(w * scale), int(h * scale)))
    canvas.imgtk = ImageTk.PhotoImage(img)
    canvas.config(image=canvas.imgtk)
    win.title(f"[{idx+1}/{len(paths)}]  {paths[idx].name}")

def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)

def relocate(tone: str):
    """Move current image into diagnosis/tone/"""
    diag = paths[idx].parent.name
    dst_dir = ROOT / diag / tone
    ensure_dir(dst_dir)
    dst_path = dst_dir / paths[idx].name
    if not dst_path.exists():
        shutil.move(paths[idx], dst_path)
    paths[idx] = dst_path

def write_csv():
    pd.DataFrame(tags.items(), columns=["isic_id", "tone_label"]).to_csv(CSV_OUTPUT, index=False)

def save_and_next(tone: str):
    global idx
    tags[paths[idx].stem] = tone
    relocate(tone)
    write_csv()
    idx += 1
    print(f"\rlabeled: {len(tags)}/{len(paths)}", end="")
    sys.stdout.flush()
    show()

def back(_=None):
    global idx
    if idx == 0:
        return
    idx -= 1
    prev = tags.pop(paths[idx].stem, None)
    if prev:
        diag = paths[idx].parent.parent.name
        dst = ROOT / diag / paths[idx].name
        ensure_dir(dst.parent)
        shutil.move(paths[idx], dst)
        paths[idx] = dst
    write_csv()
    print(f"\rlabeled: {len(tags)}/{len(paths)}", end="")
    sys.stdout.flush()
    show()

# key-bindings
for k, tone in TONE_KEYS.items():
    win.bind(k, lambda e, t=tone: save_and_next(t))
win.bind("<BackSpace>", back)

show()
win.mainloop()
