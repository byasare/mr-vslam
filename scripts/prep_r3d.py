"""Shrink a Record3D .r3d export so it is easier to move around and process.

A .r3d file is a zip containing:
    metadata            JSON: intrinsics, image sizes, fps, ARKit poses
    rgbd/<i>.jpg        colour frame i
    rgbd/<i>.depth      LiDAR depth frame i (lzfse-compressed float32, metres)
    rgbd/<i>.conf       LiDAR confidence frame i (lzfse-compressed uint8)

This keeps every `stride`-th frame (default: down to ~10 Hz, the KITTI rate) and writes
the result as one or more zip "parts" of at most --part-mb each. Only the standard
library is used, so it runs in any Python 3.

    python scripts/prep_r3d.py path\\to\\recording.r3d
    python scripts/prep_r3d.py path\\to\\recording.r3d --hz 15 --part-mb 350
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

FRAME_RE = re.compile(r"^rgbd/(\d+)\.(jpg|depth|conf)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("r3d", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: <r3d folder>/campus_parts)")
    ap.add_argument("--hz", type=float, default=10.0, help="target frame rate to keep")
    ap.add_argument("--part-mb", type=float, default=350.0, help="max size of each output zip")
    args = ap.parse_args()

    out = args.out or args.r3d.parent / "campus_parts"
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.r3d) as src:
        names = src.namelist()
        meta = json.loads(src.read("metadata"))
        fps = float(meta.get("fps", 60))
        stride = max(1, round(fps / args.hz))

        frames = sorted({int(m.group(1)) for n in names if (m := FRAME_RE.match(n))})
        keep = set(frames[::stride])
        other = [n for n in names if not FRAME_RE.match(n)]
        print(f"{len(frames)} frames at {fps:g} fps -> keeping every {stride}th = {len(keep)} frames")

        # manifest so the loader knows the original frame numbering and stride
        info = {"source": args.r3d.name, "fps": fps, "stride": stride,
                "n_frames_total": len(frames), "kept": sorted(keep)}

        part_idx, part_bytes, zf = 0, 0, None
        limit = args.part_mb * 1e6

        def new_part():
            nonlocal part_idx, part_bytes, zf
            if zf is not None:
                zf.close()
            path = out / f"part_{part_idx:02d}.zip"
            zf = zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
            print(f"  writing {path.name}")
            part_idx += 1
            part_bytes = 0

        new_part()
        zf.writestr("prep_info.json", json.dumps(info))
        for n in other:                       # metadata, thumbnails, etc. go in part 0
            zf.writestr(n, src.read(n))

        for i, fid in enumerate(sorted(keep)):
            files = [f"rgbd/{fid}.{ext}" for ext in ("jpg", "depth", "conf")]
            blobs = [(f, src.read(f)) for f in files if f in src.NameToInfo]
            size = sum(len(b) for _, b in blobs)
            if part_bytes + size > limit:
                new_part()
            for f, b in blobs:
                zf.writestr(f, b)
            part_bytes += size
            if i % 500 == 0:
                print(f"  {i}/{len(keep)} frames")
        zf.close()

    parts = sorted(out.glob("part_*.zip"))
    total = sum(p.stat().st_size for p in parts) / 1e6
    print(f"Done: {len(parts)} part(s), {total:.0f} MB total, in {out}")


if __name__ == "__main__":
    main()
