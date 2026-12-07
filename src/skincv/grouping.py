"""Deteksi citra duplikat / hasil mirror dengan dHash, digabung via union-find."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

HASH_W, HASH_H = 17, 16  # 16x16 = 256 bit


def dhash_bits(img: Image.Image) -> np.ndarray:
    """Difference hash 256-bit (bool array) dari citra grayscale 17x16."""
    a = np.asarray(img.convert("L").resize((HASH_W, HASH_H), Image.LANCZOS), dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).flatten()


def find_groups(paths: list[str], max_hamming: int = 10) -> np.ndarray:
    """Id grup per path. Dua citra satu grup jika jarak Hamming dHash (atau dHash mirror) <= max_hamming.

    Id grup = indeks anggota pertama (terkecil) grup tersebut.
    """
    n = len(paths)
    h = np.empty((n, (HASH_W - 1) * HASH_H), dtype=bool)
    hm = np.empty_like(h)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            g = im.convert("L")
        h[i] = dhash_bits(g)
        hm[i] = dhash_bits(ImageOps.mirror(g))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        d_same = (h[i + 1:] != h[i]).sum(1)
        d_mirror = (hm[i + 1:] != h[i]).sum(1)
        close = np.nonzero(np.minimum(d_same, d_mirror) <= max_hamming)[0] + i + 1
        for j in close:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)  # root selalu indeks terkecil
    return np.array([find(i) for i in range(n)], dtype=int)
