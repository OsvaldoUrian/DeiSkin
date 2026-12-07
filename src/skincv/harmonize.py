"""Penyeragaman resolusi & kompresi semua citra (uji shortcut kelas Normal)."""
from __future__ import annotations

import os

from PIL import Image

from .data import scan_dataset


def harmonize_dataset(src_root: str, dst_root: str, size: int = 150, quality: int = 75) -> int:
    """Resize semua citra ke size×size (bicubic) lalu simpan JPEG (quality, 4:2:0) dengan relpath identik.

    Jika dst_root sudah berisi jumlah file yang sama, tidak ada yang ditulis ulang.
    Mengembalikan jumlah file di dst_root.
    """
    df = scan_dataset(src_root)
    if os.path.isdir(dst_root):
        existing = sum(len(fs) for _, _, fs in os.walk(dst_root))
        if existing == len(df):
            return existing
    for rel in df["relpath"]:
        dst = os.path.join(dst_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(os.path.join(src_root, rel)) as im:
            out = im.convert("RGB").resize((size, size), Image.BICUBIC)
        out.save(dst, format="JPEG", quality=quality, subsampling="4:2:0", optimize=False, progressive=False)
    return len(df)
