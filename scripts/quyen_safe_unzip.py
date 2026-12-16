"""Safely extract an untrusted zip into a new empty directory (rejects absolute paths, '..', symlink entries, and non-empty targets)."""
import os
import sys
import zipfile


def main(zip_path, dest):
    if os.path.exists(dest) and os.listdir(dest):
        sys.exit(f"{dest} is not empty")
    os.makedirs(dest, exist_ok=True)
    root = os.path.realpath(dest)
    with zipfile.ZipFile(zip_path) as z:
        bad = []
        for i in z.infolist():
            n = i.filename.replace("\\", "/")
            tgt = os.path.realpath(os.path.join(root, n))
            if n.startswith("/") or ".." in n.split("/") or (len(n) > 1 and n[1] == ":") or not (tgt == root or tgt.startswith(root + os.sep)):
                bad.append(i.filename)
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                bad.append("symlink:" + i.filename)
        if bad:
            sys.exit(f"UNSAFE entries, nothing extracted: {bad[:10]}")
        z.extractall(root)
        print(f"{zip_path}: {len(z.infolist())} entries, {sum(i.file_size for i in z.infolist())} bytes -> {dest}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
