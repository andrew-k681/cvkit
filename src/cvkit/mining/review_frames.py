"""Review and correct collected frames, one at a time, in a window.

`verify` and `record` work in batches: six frames to a sheet, note the indices
that are wrong, type them into `--bad`. Quick when most frames are fine and you
are hunting the odd bad one. Awkward when you want to look at each frame
properly, and useless when the frame is fine but its boxes are not.

This is the same decision one frame at a time, with the boxes editable in place.
The frame you had to look at closely to judge is the frame you were already
looking at to fix, so judging and fixing are one pass rather than two.

Boxes come from whatever labels sit beside the images -- for a mined set, what a
detector proposed. Edits are written back when you leave the frame, and only if
you changed something.

    cvkit review --mode positive --dest data/to_annotate_vehicles --width 1280

mouse
    drag on empty space      draw a box in the current class
    drag inside a box        move it
    drag a corner or edge    resize it (handles appear on the selected box)
    click                    select the box under the cursor
    wheel                    zoom around the cursor

keys
    1 2 3 ...   class for new boxes; reclasses the selected box
    backspace   delete the selected box
    z / Z       undo / redo an edit on this frame
    r           reload this frame's labels from disk, discarding edits
    + - 0       zoom in, out, reset; arrow keys pan
    h           hide or show the boxes, to see what is under them

    space, k    keep -- frame and boxes are good, saves edits
    x, d        reject -- no target here; the frame does not go in
    f           park it -- worth keeping, still unsure; saves edits
    b           back one frame, clearing its verdict
    s           skip without recording a verdict
    q, esc      quit -- every verdict so far is already saved
"""
from pathlib import Path

from .. import paths
from .sheets import _common, names_in, record_names, rejected_file, verified_file

KEEP = {ord(" "), ord("k")}
DROP = {ord("x"), ord("d")}
FIX = {ord("f")}
QUIT = {ord("q"), 27}
DEL = {8, 127}

COLORS = ((80, 220, 100), (60, 140, 255), (200, 120, 255), (90, 220, 220))
HANDLE = 7          # px, in image space, for corner/edge hit tests
MIN_CANVAS = 240    # below this a reported window size is a glitch, not a drag


def needs_fix_file(mining):
    """Frames worth keeping that you did not want to settle yet."""
    return Path(mining) / "needs_fix.txt"


def _labels_for(img_path):
    p = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            out.append((int(parts[0]), *(float(x) for x in parts[1:5])))
    return out


class View:
    """Zoom and pan, mapping window pixels to image pixels.

    Small distant objects are most of this dataset, and a 1920-wide frame shown
    in a 1600-wide window puts a 40px vehicle under 34px of screen. Without zoom
    the boxes that most need correcting are the ones you cannot see to correct.
    """

    def __init__(self):
        self.z = 1.0
        self.ox = self.oy = 0.0

    def reset(self):
        self.__init__()

    def to_img(self, x, y, fit):
        return (self.ox + x / (fit * self.z), self.oy + y / (fit * self.z))

    def to_screen(self, x, y, fit):
        """Inverse of to_img. Rendering must use this, or boxes drift off the cursor."""
        return ((x - self.ox) * fit * self.z, (y - self.oy) * fit * self.z)

    def clamp(self, w, h, vw, vh, fit):
        # An axis that fits inside the window is centred, which needs a negative
        # offset; an axis larger than the window is kept inside the image.
        span_x, span_y = vw / (fit * self.z), vh / (fit * self.z)
        self.ox = ((w - span_x) / 2 if w <= span_x
                   else max(0.0, min(self.ox, w - span_x)))
        self.oy = ((h - span_y) / 2 if h <= span_y
                   else max(0.0, min(self.oy, h - span_y)))

    def zoom_at(self, x, y, factor, fit):
        ix, iy = self.to_img(x, y, fit)
        self.z = max(1.0, min(8.0, self.z * factor))
        self.ox, self.oy = ix - x / (fit * self.z), iy - y / (fit * self.z)


class Edit:
    """Boxes for the frame on screen, in image-space xyxy, with an undo stack."""

    def __init__(self):
        self.boxes, self.cls, self.sel = [], 1, -1
        self.undo, self.redo = [], []
        self.mode = None          # 'draw' | 'move' | 'resize'
        self.anchor = None
        self.grip = None          # which corner/edge is being dragged
        self.live = None
        self.dirty = False

    def load(self, rows, w, h):
        self.boxes = [[c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                       (cx + bw / 2) * w, (cy + bh / 2) * h]
                      for c, cx, cy, bw, bh in rows]
        self.sel, self.dirty = -1, False
        self.undo, self.redo, self.mode, self.live = [], [], None, None

    def snapshot(self):
        """Call before any mutation; that is what makes undo trustworthy."""
        self.undo.append([b[:] for b in self.boxes])
        self.redo.clear()
        self.dirty = True

    def undo_once(self):
        if self.undo:
            self.redo.append([b[:] for b in self.boxes])
            self.boxes = self.undo.pop()
            self.sel, self.dirty = -1, True

    def redo_once(self):
        if self.redo:
            self.undo.append([b[:] for b in self.boxes])
            self.boxes = self.redo.pop()
            self.sel, self.dirty = -1, True

    def rows(self, w, h):
        out = []
        for c, x1, y1, x2, y2 in self.boxes:
            x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
            y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
            if x2 - x1 < 2 or y2 - y1 < 2:      # a stray click is not a box
                continue
            out.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} "
                       f"{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        return out

    def hit(self, x, y, tol):
        """(index, grip) under the cursor. grip is None for a body hit.

        The selected box is tested first, so its handles stay reachable even
        when another box overlaps it.
        """
        order = ([self.sel] if 0 <= self.sel < len(self.boxes) else [])
        order += [i for i in range(len(self.boxes)) if i != self.sel]
        for i in order:
            _, x1, y1, x2, y2 = self.boxes[i]
            near_l, near_r = abs(x - x1) <= tol, abs(x - x2) <= tol
            near_t, near_b = abs(y - y1) <= tol, abs(y - y2) <= tol
            inside_x, inside_y = x1 - tol <= x <= x2 + tol, y1 - tol <= y <= y2 + tol
            if inside_x and inside_y:
                if near_l and near_t: return i, "tl"
                if near_r and near_t: return i, "tr"
                if near_l and near_b: return i, "bl"
                if near_r and near_b: return i, "br"
                if near_l: return i, "l"
                if near_r: return i, "r"
                if near_t: return i, "t"
                if near_b: return i, "b"
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return i, None
        return -1, None

    def apply_grip(self, x, y):
        b = self.boxes[self.sel]
        g = self.grip
        if "l" in g: b[1] = x
        if "r" in g: b[3] = x
        if "t" in g: b[2] = y
        if "b" in g: b[4] = y
        if g in ("tl", "tr", "bl", "br"):
            b[1], b[2], b[3], b[4] = (
                x if "l" in g else b[1], y if "t" in g else b[2],
                x if "r" in g else b[3], y if "b" in g else b[4])


def _render(cv2, np, img, ed, view, show, hud):
    """Scale the visible region into the window, draw on top.

    One uniform scale for both axes, the same one View.to_img inverts. Stretching
    the crop to fill the window instead gives x and y different scales whenever
    the frame and window shapes differ (a portrait clip in a landscape window),
    and every box then lands somewhere other than where it was drawn.
    """
    vw, vh = hud["vw"], hud["vh"]
    s = hud["fit"] * view.z
    m = np.float32([[s, 0, -view.ox * s], [0, s, -view.oy * s]])
    out = cv2.warpAffine(img, m, (vw, vh), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def px(x, y):
        sx, sy = view.to_screen(x, y, hud["fit"])
        return int(round(sx)), int(round(sy))

    if show:
        for j, (cls, bx1, by1, bx2, by2) in enumerate(ed.boxes):
            c = COLORS[cls % len(COLORS)]
            sel = j == ed.sel
            p1, p2 = px(bx1, by1), px(bx2, by2)
            cv2.rectangle(out, p1, p2, c, 3 if sel else 2)
            tag = hud["classes"][cls] if cls < len(hud["classes"]) else str(cls)
            cv2.putText(out, tag, (p1[0], max(p1[1] - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
            if sel:      # grips, so it is visible what can be dragged
                for hx in (bx1, (bx1 + bx2) / 2, bx2):
                    for hy in (by1, (by1 + by2) / 2, by2):
                        if (hx, hy) == ((bx1 + bx2) / 2, (by1 + by2) / 2):
                            continue
                        q = px(hx, hy)
                        cv2.rectangle(out, (q[0] - 4, q[1] - 4),
                                      (q[0] + 4, q[1] + 4), c, -1)
    for mx1, my1, mx2, my2, kind in hud.get("marks", ()):   # read-only hints, not labels
        c = (0, 165, 255) if kind == "gap" else (255, 0, 255)
        p1, p2 = px(mx1 - 6, my1 - 6), px(mx2 + 6, my2 + 6)
        for k in range(p1[0], p2[0], 12):                     # dashed outline
            cv2.line(out, (k, p1[1]), (min(k + 6, p2[0]), p1[1]), c, 2)
            cv2.line(out, (k, p2[1]), (min(k + 6, p2[0]), p2[1]), c, 2)
        for k in range(p1[1], p2[1], 12):
            cv2.line(out, (p1[0], k), (p1[0], min(k + 6, p2[1])), c, 2)
            cv2.line(out, (p2[0], k), (p2[0], min(k + 6, p2[1])), c, 2)
        cv2.putText(out, kind + "?", (p1[0], p2[1] + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
    if ed.mode == "draw" and ed.anchor and ed.live:
        cv2.rectangle(out, px(*ed.anchor), px(*ed.live),
                      COLORS[ed.cls % len(COLORS)], 2)

    bar = 60
    cv2.rectangle(out, (0, 0), (vw, bar), (0, 0, 0), -1)
    cv2.putText(out, f"{hud['i']}/{hud['total']}  {hud['name']}"
                     f"{'   *edited' if ed.dirty else ''}", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    cur = hud["classes"][ed.cls] if ed.cls < len(hud["classes"]) else str(ed.cls)
    cv2.putText(out, f"kept {hud['kept']}  rejected {hud['dropped']}  parked {hud['tofix']}"
                     f"   drawing: {cur}   zoom {view.z:.1f}x"
                     f"   [space]keep [x]reject [f]park [1/2]class [z]undo [h]hide [q]quit",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 200, 255), 1, cv2.LINE_AA)
    return out


def _save(img_path, ed, w, h):
    """Write edits beside the image, only when something changed.

    Rewriting an untouched file would round-trip every coordinate and make every
    frame look edited in a diff.
    """
    if not ed.dirty:
        return False
    d = img_path.parent.parent / "labels"
    d.mkdir(parents=True, exist_ok=True)
    rows = ed.rows(w, h)
    (d / (img_path.stem + ".txt")).write_text(
        ("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    ed.dirty = False
    return True


def _clear_verdict(ws, name):
    for f in (verified_file(ws.mining), rejected_file(ws.mining), needs_fix_file(ws.mining)):
        rest = names_in(f) - {name}
        Path(f).write_text(("\n".join(sorted(rest)) + "\n") if rest else "", encoding="utf-8")


def add_args(ap):
    _common(ap)
    ap.add_argument("--classes", default="person,vehicle",
                    help="class names in id order; 1 selects the first")
    ap.add_argument("--width", type=int, default=1280,
                    help="window width in points; raise it on a large display")
    ap.add_argument("--all", action="store_true",
                    help="include frames that already have a verdict")
    ap.add_argument("--marks",
                    help="JSON hints drawn as dashed boxes (not labels): a list of "
                         "{frame, kind, box: [cx, cy, w, h] px}, e.g. a temporal check's flags")
    return ap


def run(args):
    import cv2
    import numpy as np

    ws = paths.workspace(args)
    default_dest = ws.data / ("backgrounds" if args.mode == "background" else "to_annotate")
    dest = paths.resolve(args.dest, default_dest)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]

    seen = set() if args.all else (names_in(verified_file(ws.mining))
                                   | names_in(rejected_file(ws.mining))
                                   | names_in(needs_fix_file(ws.mining)))
    ps = [p for p in sorted((dest / "images").glob("*.jpg")) if p.name not in seen]
    if not ps:
        print(f"nothing pending in {dest} -- every frame has a verdict (--all to revisit)")
        return 0
    if seen:
        print(f"skipping {len(seen)} frame(s) with a recorded verdict")
    print(f"{len(ps)} to review from {dest}")

    marks = {}
    if getattr(args, "marks", None):
        import json
        for m in json.loads(Path(args.marks).read_text()):
            cx, cy, bw, bh = m["box"]
            marks.setdefault(m["frame"] + ".jpg", []).append(
                (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, m.get("kind", "check")))
        print(f"{sum(map(len, marks.values()))} hint(s) on {len(marks)} frame(s) from {args.marks}")

    ed, view = Edit(), View()
    ed.cls = min(ed.cls, len(classes) - 1)   # default 1 is "vehicle" in person,vehicle; a
    #                                          one-class list must draw class 0, not an id it lacks
    counts = {"keep": 0, "drop": 0, "fix": 0}
    edited = 0
    win = "cvkit review"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width, int(args.width * 9 / 16))
    st = {"fit": 1.0, "vw": args.width, "vh": int(args.width * 9 / 16), "show": True}

    def on_mouse(event, wx, wy, flags, _):
        ix, iy = view.to_img(wx, wy, st["fit"])
        tol = HANDLE / (st["fit"] * view.z)
        if event == cv2.EVENT_MOUSEWHEEL:
            view.zoom_at(wx, wy, 1.25 if flags > 0 else 0.8, st["fit"])
        elif event == cv2.EVENT_LBUTTONDOWN:
            i, grip = ed.hit(ix, iy, tol)
            if i >= 0:
                ed.sel, ed.grip = i, grip
                ed.mode = "resize" if grip else "move"
                ed.anchor = (ix, iy)
                ed.snapshot()
            else:
                ed.sel, ed.mode, ed.grip = -1, "draw", None
                ed.anchor = ed.live = (ix, iy)
        elif event == cv2.EVENT_MOUSEMOVE and ed.mode:
            if ed.mode == "draw":
                ed.live = (ix, iy)
            elif ed.mode == "resize":
                ed.apply_grip(ix, iy)
            elif ed.mode == "move":
                dx, dy = ix - ed.anchor[0], iy - ed.anchor[1]
                b = ed.boxes[ed.sel]
                b[1] += dx; b[2] += dy; b[3] += dx; b[4] += dy
                ed.anchor = (ix, iy)
        elif event == cv2.EVENT_LBUTTONUP and ed.mode:
            if ed.mode == "draw" and ed.anchor and ed.live:
                x0, y0 = ed.anchor
                if abs(ix - x0) > 4 and abs(iy - y0) > 4:
                    ed.snapshot()
                    ed.boxes.append([ed.cls, min(x0, ix), min(y0, iy),
                                     max(x0, ix), max(y0, iy)])
                    ed.sel = len(ed.boxes) - 1
            elif ed.mode in ("resize", "move"):
                b = ed.boxes[ed.sel]
                b[1], b[3] = sorted((b[1], b[3]))
                b[2], b[4] = sorted((b[2], b[4]))
            ed.mode = ed.anchor = ed.live = ed.grip = None

    cv2.setMouseCallback(win, on_mouse)
    i, loaded = 0, None
    try:
        while 0 <= i < len(ps):
            p = ps[i]
            img = cv2.imread(str(p))
            if img is None:
                print(f"  unreadable, skipped: {p.name}")
                i += 1
                continue
            h, w = img.shape[:2]
            if loaded != p.name:
                ed.load(_labels_for(p), w, h)
                view.reset()
                loaded = p.name
            # Adopt the window's size only when it reports a real one, so the
            # canvas follows a drag on the window edge. Before the first imshow
            # macOS answers 0x0, and there imshow resizes the window to fit the
            # image -- so taking that 0 once, floored, pinned the canvas at the
            # floor and every frame after it came up postage-stamp sized.
            rect = cv2.getWindowImageRect(win)
            if rect[2] >= MIN_CANVAS and rect[3] >= MIN_CANVAS:
                st["vw"], st["vh"] = rect[2], rect[3]
            st["fit"] = min(st["vw"] / w, st["vh"] / h)
            view.clamp(w, h, st["vw"], st["vh"], st["fit"])
            hud = dict(i=i + 1, total=len(ps), name=p.name, classes=classes,
                       kept=counts["keep"], dropped=counts["drop"], tofix=counts["fix"],
                       marks=marks.get(p.name, ()),
                       **{k: st[k] for k in ("vw", "vh", "fit")})
            cv2.imshow(win, _render(cv2, np, img, ed, view, st["show"], hud))

            # Poll rather than block: waitKey(0) sits in native code, so Ctrl-C
            # never reaches the interpreter and the close button does nothing.
            k = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == 255:
                continue

            def leave(verdict, path, save=True):
                nonlocal i, loaded, edited
                if save and _save(p, ed, w, h):
                    edited += 1
                if verdict:
                    counts[verdict] += 1
                    record_names(path, [p.name])
                i += 1
                loaded = None

            if k in QUIT:
                _save(p, ed, w, h)
                break
            elif k in KEEP:
                leave("keep", verified_file(ws.mining))
            elif k in DROP:
                # Not saved on purpose: a discarded frame should not leave edits behind.
                leave("drop", rejected_file(ws.mining), save=False)
            elif k in FIX:
                leave("fix", needs_fix_file(ws.mining))
            elif k == ord("s"):
                leave(None, None)
            elif k == ord("b") and i > 0:
                _save(p, ed, w, h)
                i -= 1
                loaded = None
                _clear_verdict(ws, ps[i].name)
            elif ord("1") <= k <= ord("9") and k - ord("1") < len(classes):
                nc = k - ord("1")
                if 0 <= ed.sel < len(ed.boxes):
                    ed.snapshot()
                    ed.boxes[ed.sel][0] = nc
                ed.cls = nc
            elif k in DEL and 0 <= ed.sel < len(ed.boxes):
                ed.snapshot()
                ed.boxes.pop(ed.sel)
                ed.sel = -1
            elif k == ord("z"):
                ed.undo_once()
            elif k == ord("Z"):
                ed.redo_once()
            elif k == ord("r"):
                ed.load(_labels_for(p), w, h)
            elif k == ord("h"):
                st["show"] = not st["show"]
            elif k in (ord("+"), ord("=")):
                view.zoom_at(st["vw"] / 2, st["vh"] / 2, 1.25, st["fit"])
            elif k == ord("-"):
                view.zoom_at(st["vw"] / 2, st["vh"] / 2, 0.8, st["fit"])
            elif k == ord("0"):
                view.reset()
            elif k in (81, 2):   view.ox -= 60 / view.z
            elif k in (83, 3):   view.ox += 60 / view.z
            elif k in (82, 0):   view.oy -= 60 / view.z
            elif k in (84, 1):   view.oy += 60 / view.z
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()

    done = sum(counts.values())
    print(f"\n{done} judged this session: {counts['keep']} kept, "
          f"{counts['drop']} rejected, {counts['fix']} parked")
    print(f"{edited} frame(s) had their boxes edited")
    print(f"totals: {len(names_in(verified_file(ws.mining)))} verified, "
          f"{len(names_in(rejected_file(ws.mining)))} rejected, "
          f"{len(names_in(needs_fix_file(ws.mining)))} parked")
    if len(ps) - i > 0:
        print(f"{len(ps) - i} still pending -- run the same command again to continue")
    return 0
