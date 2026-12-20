import os, random, shutil, sys

random.seed(42)
SRC = sys.argv[1]            # folder containing real/ and fake/
PER_CLASS = 10000

for cls in ("real", "fake"):
    files = [f for f in os.listdir(os.path.join(SRC, cls))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(files)
    files = files[:PER_CLASS]
    n = len(files)
    parts = {"train": files[:int(.70 * n)],
             "val":   files[int(.70 * n):int(.85 * n)],
             "test":  files[int(.85 * n):]}
    for split, items in parts.items():
        dst = os.path.join("data", "image", split, cls)
        os.makedirs(dst, exist_ok=True)
        for f in items:
            shutil.copy(os.path.join(SRC, cls, f), os.path.join(dst, f))
    print(cls, {k: len(v) for k, v in parts.items()})