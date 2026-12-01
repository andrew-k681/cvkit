"""Write a detector's boxes as YOLO labels, ready for `cvkit review` to correct.

`mine` scores frames; this keeps the boxes, for when the detector's proposal
is the starting point of the label rather than a reason to look at a frame.

With --tile the frame is also cut into overlapping native-resolution tiles. A
whole 1920-wide frame squeezed into a 640 input shrinks a 15px vehicle to 5px,
below what a COCO model finds; the same vehicle inside a 640 tile is seen at
full size. The whole-frame pass still runs, because an object wider than the
overlap is cut by every tile.

    cvkit prelabel --model yolo26x.pt --classes car,truck,bus,motorcycle \\
        --one-class vehicle --tile 640
    cvkit review --mode positive --classes vehicle

Output under --dest: images/ (copies), labels/ (what `review` edits) and
proposed/ (an untouched copy -- review overwrites labels/ in place, and the
difference between the two is how much the human corrected). A frame whose
label file already exists is skipped, so a rerun never overwrites an edit.
"""
import shutil
import time

from .. import config, detector, paths

MARGIN = 2  # px: a box this close to an inner tile border was cut by it


def tile_origins(w, h, size, overlap):
    """Top-left corners of size x size tiles covering w x h; the last tile sits flush."""
    def starts(n):
        if n <= size:
            return [0]
        step = max(1, int(size * (1 - overlap)))
        return list(range(0, n - size, step)) + [n - size]
    return [(x, y) for y in starts(h) for x in starts(w)]


def cut_by_tile(box, tx, ty, size, w, h):
    """True if the box touches a tile border that is not also the frame border."""
    x1, y1, x2, y2 = box
    return ((tx > 0 and x1 - tx <= MARGIN) or (ty > 0 and y1 - ty <= MARGIN)
            or (tx + size < w and tx + size - x2 <= MARGIN)
            or (ty + size < h and ty + size - y2 <= MARGIN))


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge(dets, thr):
    """Greedy NMS over (x1, y1, x2, y2, conf, cls): tiles overlap, so do their boxes."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(k[5] != d[5] or iou(k, d) < thr for k in keep):
            keep.append(d)
    return keep


def yolo_lines(dets, w, h):
    return "".join(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                   f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
                   for x1, y1, x2, y2, _, c in dets)


def add_args(ap):
    paths.add_root_arg(ap)
    detector.add_model_args(ap)
    ap.add_argument("--classes", required=True,
                    help="model classes to keep, names or ids, comma separated")
    ap.add_argument("--one-class", default=None, metavar="NAME",
                    help="write every kept class as class 0, and merge across them: "
                         "a COCO model boxes one pickup as both car and truck")
    ap.add_argument("--frames", default=None, help="frame directory (default: data/frames)")
    ap.add_argument("--dest", default=None, help="output (default: data/to_annotate)")
    ap.add_argument("--conf", type=float, default=0.1,
                    help="low on purpose: deleting a box is cheaper than drawing one")
    ap.add_argument("--tile", type=int, default=0,
                    help="also run on size x size native-resolution tiles (0 = off)")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--iou", type=float, default=0.5, help="merge threshold across tiles")
    return ap


def run(args):
    cv2 = config.require("cv2", "detect", "opencv-python")
    ws = paths.workspace(args)
    frames_dir = paths.resolve(args.frames, ws.frames)
    dest = paths.resolve(args.dest, ws.data / "to_annotate")
    for sub in ("images", "labels", "proposed"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    frames = sorted(frames_dir.rglob("*.jpg"))
    todo = [p for p in frames if not (dest / "labels" / (p.stem + ".txt")).exists()]
    if not todo:
        raise SystemExit(f"nothing to do: {len(frames)} frames in {frames_dir}, "
                         f"all already labelled in {dest}")
    print(f"{len(todo)} to label ({len(frames) - len(todo)} already done)")

    model, dev = detector.load(args.model,
                               paths.resolve(args.weights_dir, ws.weights), args.device)
    keep = detector.resolve_classes(model.names, args.classes)
    names = [args.one_class] if args.one_class else [model.names[i] for i in keep]
    print(f"model {args.model} on {dev}, imgsz={args.imgsz}, tile={args.tile or 'off'}, "
          f"classes={names}", flush=True)

    t0, failed, boxes = time.time(), 0, 0
    for n, p in enumerate(todo, 1):
        img = cv2.imread(str(p))
        if img is None:
            failed += 1
            print(f"  unreadable: {p}")
            continue
        h, w = img.shape[:2]
        origins = tile_origins(w, h, args.tile, args.overlap) if args.tile else []
        kw = dict(conf=args.conf, imgsz=args.imgsz, classes=keep, device=dev, verbose=False)
        # The whole frame goes alone: batched with the tiles it is letterboxed to a
        # square instead of a rectangle, and a box near --conf it found alone vanished.
        res = model.predict(img, **kw)
        if origins:
            res += model.predict([img[y:y + args.tile, x:x + args.tile]
                                  for x, y in origins], **kw)
        dets = []
        for r, org in zip(res, [None] + origins):
            for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                              r.boxes.cls.tolist()):
                if org:
                    x1, y1, x2, y2 = x1 + org[0], y1 + org[1], x2 + org[0], y2 + org[1]
                    if cut_by_tile((x1, y1, x2, y2), *org, args.tile, w, h):
                        continue
                dets.append((x1, y1, x2, y2, c, 0 if args.one_class else keep.index(int(k))))
        dets = merge(dets, args.iou)
        boxes += len(dets)

        shutil.copy2(p, dest / "images" / p.name)
        text = yolo_lines(dets, w, h)
        (dest / "proposed" / (p.stem + ".txt")).write_text(text)
        (dest / "labels" / (p.stem + ".txt")).write_text(text)   # last: marks it done
        if n % 10 == 0 or n == len(todo):
            rate = n / max(time.time() - t0, 1e-6)
            print(f"  {n}/{len(todo)}  {boxes} boxes  {rate:.1f} fps", flush=True)

    print(f"wrote {len(todo) - failed} label files to {dest}"
          + (f", {failed} unreadable" if failed else ""))
    print(f"next: cvkit review --mode positive --dest {dest} --classes {','.join(names)}")
    return 1 if failed else 0
