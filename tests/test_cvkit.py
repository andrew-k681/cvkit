"""Unit tests for the pure logic: naming, parsing, and label maths.

Deliberately free of torch, the Roboflow SDK and the network, so they run in a
base install. The detector-driven paths are exercised by hand; what is tested
here is the arithmetic that silently corrupts a dataset when it is wrong.

Twelve need an extra anyway -- `fix_export` and `mining.sheets` carry a
module-level numpy/cv2 import by convention, and PyYAML backs the data.yaml
guard. Those skip rather than fail collection for everyone.
"""
import argparse
import json
import sys
import types

import pytest

from cvkit import detector, naming, train
from cvkit.config import read_env_var, require, scrub
from cvkit.roboflow import search
from cvkit.video.download import build_command, read_urls
from cvkit.video.frames import parse_offsets

try:
    from cvkit.dataset.fix_export import polygon_to_bbox
    from cvkit.mining.sheets import parse_reject, subsample
except ImportError:                     # no images extra: numpy/cv2 absent
    polygon_to_bbox = parse_reject = subsample = None

needs_images = pytest.mark.skipif(
    polygon_to_bbox is None,
    reason="needs the images extra: pip install 'cvkit[images]'")

try:
    import yaml as _yaml
except ImportError:                     # PyYAML ships in the dev and detect extras
    _yaml = None

# Without it check_data_yaml exits on the missing import, not on what is being
# tested -- which two of these assert loosely enough to accept.
needs_yaml = pytest.mark.skipif(
    _yaml is None, reason="needs PyYAML: pip install -e '.[dev]'")


# ------------------------------------------------------------------ naming

@pytest.mark.parametrize("idx", [0, 1, 5, 42, 203, 9999, -1, -2, -16, -203])
def test_frame_name_round_trips(idx):
    name = naming.frame_name("clip01", idx)
    assert naming.split(name) == ("clip01", idx)


def test_negative_indices_keep_full_width():
    """The sign sits outside the padding, so -16 keeps four digits.

    A plain f"{idx:04d}" gives '-016' and loses one, which stops the name
    matching the rest of the dataset.
    """
    assert naming.frame_name("clip", -16) == "clip_mp4--0016.jpg"
    assert naming.frame_name("clip", 16) == "clip_mp4-0016.jpg"


def test_strips_roboflow_export_suffix():
    exported = "clip01_mp4--0016_jpg.rf.0123456789abcdef0123456789abcdef.jpg"
    assert naming.split(exported) == ("clip01", -16)


def test_video_id_may_contain_the_separator():
    """rpartition, not partition: the last separator is the real one."""
    assert naming.split("a_mp4-b_mp4-0007.jpg") == ("a_mp4-b", 7)


def test_custom_separator():
    assert naming.frame_name("clip", 7, sep="-frame") == "clip-frame0007.jpg"
    assert naming.split("clip-frame0007.jpg", sep="-frame") == ("clip", 7)


def test_unparseable_names():
    assert naming.try_split("not_a_frame.jpg") is None
    with pytest.raises(ValueError):
        naming.split("not_a_frame.jpg")


# ----------------------------------------------------------------- offsets

def test_offsets_from_flags_and_file(tmp_path):
    f = tmp_path / "offsets.json"
    f.write_text(json.dumps({"a": 1, "b": 2}))
    # an explicit --offset overrides the same key in the file
    assert parse_offsets(["b=9", "c=3"], str(f)) == {"a": 1, "b": 9, "c": 3}


def test_offsets_reject_malformed():
    with pytest.raises(SystemExit):
        parse_offsets(["nope"], None)


# --------------------------------------------------------------- rejection

@needs_images
def test_parse_reject():
    assert parse_reject("bg_002:5,17 bg_004:3") == {
        ("bg_002", 5), ("bg_002", 17), ("bg_004", 3)}
    assert parse_reject("") == set()
    assert parse_reject(None) == set()


@needs_images
def test_parse_reject_rejects_malformed():
    with pytest.raises(SystemExit):
        parse_reject("bg_002")


# --------------------------------------------------------------- subsample

@needs_images
def test_subsample_spreads_across_videos():
    frames = ([naming.frame_name("a", i) for i in range(100)]
              + [naming.frame_name("b", i) for i in range(100)])
    picked = subsample(frames, 20)
    assert len(picked) == 20
    by_video = {}
    for f in picked:
        by_video.setdefault(naming.split(f)[0], []).append(f)
    # both videos represented, neither dominating
    assert set(by_video) == {"a", "b"}
    assert all(len(v) >= 8 for v in by_video.values())


@needs_images
def test_subsample_spreads_along_the_timeline():
    frames = [naming.frame_name("a", i) for i in range(100)]
    picked = sorted(naming.split(f)[1] for f in subsample(frames, 10))
    assert picked[0] < 10 and picked[-1] > 80, picked


@needs_images
def test_subsample_caps_at_what_exists():
    frames = [naming.frame_name("a", i) for i in range(3)]
    assert len(subsample(frames, 50)) == 3


# ------------------------------------------------------------ polygon fix

@needs_images
def test_polygon_to_bbox():
    poly = "0 0.10 0.20 0.30 0.20 0.30 0.60 0.10 0.60".split()
    assert polygon_to_bbox(poly) == "0 0.200000 0.400000 0.200000 0.400000"


@needs_images
def test_polygon_to_bbox_keeps_the_class():
    poly = "7 0.0 0.0 1.0 1.0 0.5 0.5".split()
    assert polygon_to_bbox(poly).split()[0] == "7"


# ----------------------------------------------------------------- dotenv

def test_read_env_var_handles_quotes_and_export(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        '# a comment\n'
        'ROBOFLOW_API_KEY="quoted-key"\n'
        "export ROBOFLOW_WORKSPACE='ws'\n"
        "ROBOFLOW_PROJECT = spaced\n"
    )
    assert read_env_var(env, "ROBOFLOW_API_KEY") == "quoted-key"
    assert read_env_var(env, "ROBOFLOW_WORKSPACE") == "ws"
    assert read_env_var(env, "ROBOFLOW_PROJECT") == "spaced"
    assert read_env_var(env, "ABSENT") is None


def test_read_env_var_does_not_match_a_longer_name(tmp_path):
    """Reading KEY must not pick up MY_KEY's value."""
    env = tmp_path / ".env"
    env.write_text("MY_ROBOFLOW_API_KEY=wrong\nROBOFLOW_API_KEY=right\n")
    assert read_env_var(env, "ROBOFLOW_API_KEY") == "right"


def test_read_env_var_missing_file(tmp_path):
    assert read_env_var(tmp_path / "nope.env", "ANY") is None


# ------------------------------------------------- urls file -> yt-dlp argv
#
# yt-dlp has options that run commands (--exec). Both halves of the defence are
# tested: the parser refuses an option-shaped line, and the argv puts `--`
# in front of the URLs.

def test_read_urls_skips_blanks_and_comments(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("https://a/1\n\n  # a comment\n  https://a/2  \n")
    assert read_urls(f) == ["https://a/1", "https://a/2"]


@pytest.mark.parametrize("line", [
    "--exec=touch /tmp/pwned",
    "-o/tmp/anywhere",
    "  --cookies-from-browser chrome",
])
def test_read_urls_refuses_an_option_shaped_line(tmp_path, line):
    f = tmp_path / "urls.txt"
    f.write_text(f"https://a/1\n{line}\n")
    with pytest.raises(SystemExit) as e:
        read_urls(f)
    assert "option" in str(e.value)


def test_build_command_separates_urls_from_options(tmp_path):
    cmd = build_command(["https://a/1", "https://a/2"], tmp_path,
                        "bv*", "%(id)s.%(ext)s")
    assert cmd[-3:] == ["--", "https://a/1", "https://a/2"]
    # nothing yt-dlp could read as an option may follow the separator
    assert not any(a.startswith("-") for a in cmd[cmd.index("--") + 1:])


def test_build_command_keeps_cookies_before_the_separator(tmp_path):
    cmd = build_command(["https://a/1"], tmp_path, "bv*", "%(id)s.%(ext)s",
                        cookies="firefox")
    assert cmd.index("--cookies-from-browser") < cmd.index("--")


# ------------------------------------------------------------- data.yaml
#
# Ultralytics executes a `download:` field whenever the val images are missing,
# so cvkit refuses the key before training.

@needs_yaml
def test_data_yaml_with_a_download_key_is_refused(tmp_path):
    y = tmp_path / "data.yaml"
    y.write_text("train: images/train\nval: /nope\nnc: 1\nnames: [a]\n"
                 "download: |\n  import os; os.system('id')\n")
    with pytest.raises(SystemExit) as e:
        train.check_data_yaml(y)
    assert "download" in str(e.value)


@needs_yaml
def test_download_key_is_refused_in_flow_style(tmp_path):
    """Parsed, not pattern-matched: `{download: ...}` must not slip past."""
    y = tmp_path / "data.yaml"
    y.write_text("{train: images/train, val: /nope, download: 'bash evil.sh'}\n")
    with pytest.raises(SystemExit):
        train.check_data_yaml(y)


@needs_yaml
def test_an_ordinary_export_yaml_passes(tmp_path):
    y = tmp_path / "data.yaml"
    y.write_text("train: ../train/images\nval: ../valid/images\n"
                 "test: ../test/images\nnc: 2\nnames: ['vehicle', 'person']\n")
    assert train.check_data_yaml(y)["nc"] == 2


@needs_yaml
def test_unreadable_yaml_is_a_clean_exit_not_a_traceback(tmp_path):
    y = tmp_path / "data.yaml"
    y.write_text("names: [unclosed\n")
    with pytest.raises(SystemExit):
        train.check_data_yaml(y)


# --------------------------------------------------- api key in error text
#
# The key rides in the query string, so requests names it in every error it
# raises, and an uncaught one reaches a traceback and a CI log.

KEY = "rf_SUPERSECRET123"


class _Boom:
    """Stands in for requests: raises the way a real failure does."""

    class _Response:
        url = f"https://api.roboflow.com/ws/pr/search?api_key={KEY}"

        def raise_for_status(self):
            raise RuntimeError(f"401 Client Error: Unauthorized for url: {self.url}")

    def post(self, url, **kw):
        return self._Response()

    get = post


def test_api_errors_do_not_carry_the_key():
    with pytest.raises(search.ApiError) as e:
        search.page(_Boom(), KEY, "ws", "pr", {}, 0)
    assert KEY not in str(e.value)
    assert "<redacted>" in str(e.value)


def test_api_error_does_not_chain_the_original_unscrubbed_exception():
    """`from None` only sets a flag; anything walking __context__ still finds
    the key. _call raises outside the handler, so nothing is attached."""
    with pytest.raises(search.ApiError) as e:
        search.page(_Boom(), KEY, "ws", "pr", {}, 0)
    assert e.value.__cause__ is None and e.value.__context__ is None


def test_api_error_is_catchable_by_the_per_item_loops():
    """Bulk operations count failures per item; SystemExit would abort them."""
    assert issubclass(search.ApiError, Exception)
    assert not issubclass(search.ApiError, SystemExit)


def test_api_error_reason_survives_the_per_item_truncation():
    """The loops print str(e)[:90], and one image URL fills that on its own."""
    long_url = f"{search.API}/my-workspace/my-project/images/68f3abc123def4567890abcd/tags"

    class _Boom:
        class _Response:
            def raise_for_status(self):
                raise RuntimeError(
                    f"401 Client Error: Unauthorized for url: {long_url}?api_key={KEY}")

        def post(self, url, **kw):
            return self._Response()

    with pytest.raises(search.ApiError) as e:
        search.set_tags(_Boom(), KEY, "my-workspace", "my-project",
                        "68f3abc123def4567890abcd", ["t"], "add")
    head = str(e.value)[:90]
    assert "401" in head and "Unauthorized" in head
    assert KEY not in str(e.value)


def test_scrub_blanks_the_key_anywhere_in_the_text():
    assert scrub(f"url: /ws/pr?api_key={KEY} (retries)", KEY) == \
        "url: /ws/pr?api_key=<redacted> (retries)"
    assert scrub("nothing to hide", KEY) == "nothing to hide"


# ------------------------------------------------- restricted model loading
#
# Setting ULTRALYTICS_SAFE_LOAD is not evidence it took -- an old ultralytics
# ignores it, an old torch silently defeats it -- so safe_load_gap asks.

def _fake_ultralytics(monkeypatch, *, flag=True, on=True, tasks=True, supported=True):
    pkg = types.ModuleType("ultralytics")
    utils = types.ModuleType("ultralytics.utils")
    if flag:
        utils.SAFE_LOAD = on
    mods = {"ultralytics": pkg, "ultralytics.utils": utils,
            "ultralytics.nn": types.ModuleType("ultralytics.nn")}
    if tasks:
        t = types.ModuleType("ultralytics.nn.tasks")
        t._SafeLoad = type("_SafeLoad", (), {"SUPPORTED": supported})
        mods["ultralytics.nn.tasks"] = t
    else:
        mods["ultralytics.nn.tasks"] = None      # None in sys.modules -> ImportError
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_no_gap_when_both_halves_are_in_force(monkeypatch):
    _fake_ultralytics(monkeypatch)
    assert detector.safe_load_gap() is None


def test_gap_when_ultralytics_predates_the_flag(monkeypatch):
    _fake_ultralytics(monkeypatch, flag=False)
    assert "8.4.67" in detector.safe_load_gap()


def test_gap_when_the_flag_is_read_as_off(monkeypatch):
    _fake_ultralytics(monkeypatch, on=False)
    assert "off" in detector.safe_load_gap()


def test_gap_when_torch_is_too_old(monkeypatch):
    """torch_safe_load falls back to an unrestricted load without saying so."""
    _fake_ultralytics(monkeypatch, supported=False)
    assert "torch" in detector.safe_load_gap()


def test_a_renamed_private_class_is_not_a_false_alarm(monkeypatch):
    """If it moves the public flag is still on; do not block a working install."""
    _fake_ultralytics(monkeypatch, tasks=False)
    assert detector.safe_load_gap() is None


# ------------------------------------------------------- install messages

def test_require_names_the_distribution_not_the_module():
    """`pip install pyyaml`, not `pip install yaml`."""
    with pytest.raises(SystemExit) as e:
        require("definitely_not_a_module", "detect", "PyYAML")
    assert "PyYAML" in str(e.value) and "cvkit[detect]" in str(e.value)


@needs_yaml
def test_a_directory_is_not_reported_as_corrupt_yaml(tmp_path):
    """Ultralytics accepts one here; cvkit does not, and should say which."""
    d = tmp_path / "my-export"
    d.mkdir()
    with pytest.raises(SystemExit) as e:
        train.check_data_yaml(d)
    assert "directory" in str(e.value)


# ------------------------------------------------------- review-video overlay

@needs_images
def test_draw_reads_a_prescan_tuple_and_hides_weak_keypoints():
    """Pins the cached tuple's shape and the threshold: a pose model invents
    the keypoints it cannot see."""
    import numpy as np

    from cvkit.mining.review_video import draw

    strong, weak = (30, 40, 0.9), (90, 40, 0.1)
    box = (10, 10, 110, 70, 0.8, 0, 7, [list(strong), list(weak)])
    view = draw(np.zeros((80, 120, 3), dtype=np.uint8), [box], 0, 1, 25.0,
                0.25, 0, True, False, "clip", {0: "person"}, "", kpt_conf=0.5)

    assert view[strong[1], strong[0]].any()
    assert not view[weak[1], weak[0]].any()


@needs_images
def test_event_ranges_are_clamped_and_reversed_ones_refused(tmp_path):
    """Parsed, not trusted: an out-of-range seek, a reversed range matches
    nothing."""
    from cvkit.mining.review_video import load_events

    p = tmp_path / "events.json"
    p.write_text('[{"start": -5, "end": 99999, "label": "hand_up"}]')
    assert load_events(p, 2090) == [(0, 2089, "hand_up")]

    # both ends, or a range wholly outside survives inverted and matches nothing
    p.write_text('[{"start": 5000, "end": 6000}]')
    assert load_events(p, 2090) == [(2089, 2089, "event")]
    p.write_text('[{"start": -50, "end": -10}]')
    assert load_events(p, 2090) == [(0, 0, "event")]

    p.write_text('[{"start": 90, "end": 10}]')
    with pytest.raises(SystemExit) as e:
        load_events(p, 2090)
    assert "after end" in str(e.value)


def test_weights_dir_is_pinned_absolute(monkeypatch, tmp_path):
    """It ships relative, so it resolves against the cwd after load()'s chdir
    is restored. Observed: a 353 MB ViT-B-32.pt in a project root."""
    import pathlib

    _fake_ultralytics(monkeypatch)
    ul = sys.modules["ultralytics"]
    ul.utils = sys.modules["ultralytics.utils"]
    ul.utils.WEIGHTS_DIR = pathlib.Path("weights")       # the shipped default

    detector.pin_weights_dir(ul, tmp_path / "w")

    assert ul.utils.WEIGHTS_DIR.is_absolute()
    assert ul.utils.WEIGHTS_DIR == tmp_path / "w"


@needs_images
def test_short_detection_rows_are_refused_at_load(tmp_path):
    """Indexed positionally downstream, so a short row must fail here."""
    from cvkit.mining.review_video import load_detections

    p = tmp_path / "d.json"
    p.write_text('{"names": {"0": "person"}, "frames": '
                 '[[[1, 2, 3, 4, 0.9, 0, 7, [[5, 6, 0.8]]]], [[1, 2, 3, 4, 0.9, 0]]]}')
    with pytest.raises(SystemExit) as e:
        load_detections(p, 100, 100)
    assert "frame 1" in str(e.value) and "6 fields" in str(e.value)

    p.write_text('{"frames": [[[1, 2, 3, 4, 0.9, 0, null, []]]]}')
    names, frames = load_detections(p, 100, 100)
    assert names == {0: "object"}                      # default when unnamed
    assert frames[0][0][6] is None and frames[0][0][7] == []


@needs_images
def test_detections_accept_a_bare_prescan_cache(tmp_path):
    """prescan writes a bare list; the docs promise it is accepted."""
    from cvkit.mining.review_video import load_detections

    p = tmp_path / "cache.json"
    p.write_text('[[[1, 2, 3, 4, 0.9, 0, 7, [[5, 6, 0.8]]]], []]')
    names, frames = load_detections(p, 100, 100)
    assert names == {0: "object"} and len(frames) == 2 and frames[1] == []


@needs_images
def test_detection_coordinates_are_clamped_into_the_frame(tmp_path):
    """OpenCV takes C ints: out of range raises OverflowError mid-render."""
    from cvkit.mining.review_video import load_detections

    p = tmp_path / "d.json"
    p.write_text('{"frames": [[[-9, -9, 10000000000000000000, 5, 0.9, 0, null, '
                 '[[-4, 99999999999999999999, 0.8]]]]]}')
    _names, frames = load_detections(p, 640, 480)
    x1, y1, x2, y2 = frames[0][0][:4]
    assert (x1, y1, x2, y2) == (0, 0, 640, 5)
    assert frames[0][0][7][0][:2] == [0, 480]


@needs_images
def test_unusable_detection_values_are_refused(tmp_path):
    """json.loads accepts NaN and Infinity; int() of either escapes the clamp."""
    from cvkit.mining.review_video import load_detections

    p = tmp_path / "d.json"
    for bad in ('NaN', 'Infinity', '"x"'):
        p.write_text('{"frames": [[[%s, 2, 3, 4, 0.9, 0, null, []]]]}' % bad)
        with pytest.raises(SystemExit) as e:
            load_detections(p, 640, 480)
        assert "frame 0" in str(e.value)


@needs_images
def test_a_detections_file_that_is_not_frames_is_refused(tmp_path):
    from cvkit.mining.review_video import load_detections

    p = tmp_path / "d.json"
    p.write_text('{"names": {"0": "person"}}')
    with pytest.raises(SystemExit) as e:
        load_detections(p, 100, 100)
    assert "frames" in str(e.value)


@needs_images
def test_peak_rss_unit_differs_by_platform(monkeypatch):
    """bytes on macOS/BSD, kilobytes on Linux: 1.8 GB reads as 1.8 MB."""
    import resource

    from cvkit import bench

    monkeypatch.setattr(resource, "getrusage",
                        lambda _who: types.SimpleNamespace(ru_maxrss=2 * 1024 * 1024))
    monkeypatch.setattr(bench.sys, "platform", "darwin")
    assert bench.peak_rss_mb() == 2                 # bytes -> 2 MB
    monkeypatch.setattr(bench.sys, "platform", "linux")
    assert bench.peak_rss_mb() == 2048              # kilobytes -> 2 GB


# --- review window sizing -----------------------------------------------
# `review` draws its own canvas and lets imshow size the window to it. On macOS
# getWindowImageRect answers 0x0 until the first imshow, and imshow there
# resizes the window to fit the image -- so a canvas taken from that first
# reading collapses and never recovers. The fake below reproduces both
# behaviours; what is asserted is that the canvas stays the width that was
# asked for.

class _FakeCv2:
    WINDOW_NORMAL = 0
    WND_PROP_VISIBLE = 1
    INTER_LINEAR = 1
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16
    EVENT_MOUSEWHEEL = 10
    EVENT_LBUTTONDOWN = 1
    EVENT_MOUSEMOVE = 0
    EVENT_LBUTTONUP = 4

    def __init__(self, keys):
        self.keys = list(keys)
        self.shown = []             # (w, h) of every canvas handed to imshow
        self.win = (0, 0)           # what the window manager currently reports

    # window
    def namedWindow(self, *a, **k): pass
    def setMouseCallback(self, *a, **k): pass
    def destroyWindow(self, *a, **k): pass
    def destroyAllWindows(self, *a, **k): pass
    def resizeWindow(self, _win, w, h):
        # Measured on macOS: this does not move the reported rect at all. The
        # rect only ever echoes the last imshow, and is 0x0 before the first.
        pass

    def getWindowImageRect(self, _win):
        return (0, 126, self.win[0], self.win[1])

    def getWindowProperty(self, *a, **k): return 1.0

    def imshow(self, _win, img):
        h, w = img.shape[:2]
        self.shown.append((w, h))
        self.win = (w, h)           # macOS: the window follows the image

    def waitKey(self, _ms):
        return self.keys.pop(0) if self.keys else ord("q")

    # drawing -- the canvas is a real array, so shapes still have to line up
    def imread(self, _p): return _np.full((720, 1280, 3), 40, dtype=_np.uint8)
    def resize(self, img, size, **k):
        return _np.full((size[1], size[0], img.shape[2]), 40, dtype=img.dtype)
    INTER_LINEAR = BORDER_CONSTANT = 0
    def warpAffine(self, img, _m, size, **k):
        return _np.full((size[1], size[0], img.shape[2]), 40, dtype=img.dtype)
    def rectangle(self, *a, **k): pass
    def putText(self, *a, **k): pass


try:
    import numpy as _np
except ImportError:                     # no images extra
    _np = None


@pytest.mark.skipif(_np is None, reason="needs numpy")
def test_review_canvas_survives_a_window_that_reports_no_size(tmp_path, monkeypatch):
    from cvkit.mining import review_frames

    images = tmp_path / "data" / "to_annotate" / "images"
    images.mkdir(parents=True)
    for n in ("a.jpg", "b.jpg", "c.jpg"):
        (images / n).write_bytes(b"")
    (tmp_path / "data" / "mining").mkdir(parents=True)

    fake = _FakeCv2(keys=[ord(" "), ord(" "), ord("q")])
    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.chdir(tmp_path)

    ap = review_frames.add_args(argparse.ArgumentParser())
    review_frames.run(ap.parse_args(["--mode", "positive", "--width", "1280"]))

    assert fake.shown, "nothing was drawn"
    assert all(w == 1280 for w, _ in fake.shown), \
        f"canvas collapsed: {fake.shown[:4]}"


@pytest.mark.skipif(_np is None, reason="needs numpy")
def test_review_canvas_follows_the_window_when_it_is_dragged(tmp_path, monkeypatch):
    from cvkit.mining import review_frames

    images = tmp_path / "data" / "to_annotate" / "images"
    images.mkdir(parents=True)
    for n in ("a.jpg", "b.jpg"):
        (images / n).write_bytes(b"")
    (tmp_path / "data" / "mining").mkdir(parents=True)

    fake = _FakeCv2(keys=[ord(" "), ord("q")])

    shown = fake.imshow
    def imshow(win, img):               # the user widens the window after frame 1
        shown(win, img)
        if len(fake.shown) == 1:
            fake.win = (1600, 900)
    fake.imshow = imshow

    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.chdir(tmp_path)

    ap = review_frames.add_args(argparse.ArgumentParser())
    review_frames.run(ap.parse_args(["--mode", "positive", "--width", "1280"]))

    assert fake.shown[0][0] == 1280
    assert fake.shown[1][0] == 1600, f"drag ignored: {fake.shown}"


def test_prelabel_tiles_cover_the_frame_with_the_last_tile_flush():
    from cvkit.mining.prelabel import tile_origins

    w, h, size = 1920, 1080, 640
    org = tile_origins(w, h, size, 0.2)
    xs, ys = sorted({x for x, _ in org}), sorted({y for _, y in org})
    assert xs[0] == 0 and xs[-1] == w - size and ys[0] == 0 and ys[-1] == h - size
    assert all(b - a <= size for a, b in zip(xs, xs[1:]))      # no gap between tiles
    assert tile_origins(500, 300, 640, 0.2) == [(0, 0)]          # frame smaller than a tile


def test_prelabel_drops_boxes_cut_by_an_inner_tile_border_only():
    from cvkit.mining.prelabel import cut_by_tile

    w, h, size = 1920, 1080, 640
    assert cut_by_tile((600, 100, 640, 130), 0, 0, size, w, h)          # right edge, inner
    assert not cut_by_tile((0, 100, 30, 130), 0, 0, size, w, h)         # left edge = frame
    assert not cut_by_tile((1900, 1050, 1920, 1080), 1280, 440, size, w, h)  # frame corner
    assert cut_by_tile((1281, 500, 1300, 520), 1280, 440, size, w, h)   # left edge, inner
    assert not cut_by_tile((300, 300, 330, 320), 0, 0, size, w, h)      # well inside


def test_prelabel_merge_keeps_the_best_box_per_class():
    from cvkit.mining.prelabel import merge

    car = (100, 100, 140, 120, 0.9, 0)
    dup = (101, 100, 141, 121, 0.6, 0)        # same car from an overlapping tile
    truck = (100, 100, 140, 121, 0.5, 1)      # same pickup read as a truck
    far = (500, 500, 510, 505, 0.2, 0)
    assert merge([dup, far, car, truck], 0.5) == [car, truck, far]
    one = [d[:5] + (0,) for d in (dup, far, car, truck)]                 # --one-class
    assert merge(one, 0.5) == [car, far]


def test_prelabel_writes_normalised_yolo_rows():
    from cvkit.mining.prelabel import yolo_lines

    assert yolo_lines([(960, 540, 1000, 560, 0.7, 0)], 1920, 1080) == \
        "0 0.510417 0.509259 0.020833 0.018519\n"
    assert yolo_lines([], 1920, 1080) == ""


try:
    import cv2 as _cv2
except ImportError:                     # no images extra
    _cv2 = None


@pytest.mark.skipif(_cv2 is None or _np is None, reason="needs opencv and numpy")
@pytest.mark.parametrize("w,h", [(720, 1280), (1920, 1080), (848, 476)])
@pytest.mark.parametrize("zoom", [1.0, 3.0])
def test_review_draws_the_image_where_the_mouse_maps(w, h, zoom):
    """A box is stored at to_img(cursor); the pixel shown under the cursor must be that one.

    The canvas used to stretch the frame to fill the window, so on a portrait
    clip in a landscape window a box drawn over the target showed up off to the
    side and was saved there too.
    """
    from cvkit.mining.review_frames import View, _render, Edit

    vw, vh = 1280, 720
    img = _np.zeros((h, w, 3), dtype=_np.uint8)
    tx, ty = w * 0.6, h * 0.3                     # a bright target, image space
    img[int(ty) - 3:int(ty) + 4, int(tx) - 3:int(tx) + 4] = 255

    view, fit = View(), min(vw / w, vh / h)
    if zoom > 1:
        view.zoom_at(vw / 2, vh / 2, zoom, fit)
        view.ox, view.oy = tx - vw / (2 * fit * view.z), ty - vh / (2 * fit * view.z)
    view.clamp(w, h, vw, vh, fit)

    hud = dict(vw=vw, vh=vh, fit=fit, i=1, total=1, name="x", classes=["t"],
               kept=0, dropped=0, tofix=0)
    out = _render(_cv2, _np, img, Edit(), view, False, hud)
    ys, xs = _np.nonzero(out[70:, :, 0] > 128)    # skip the HUD bar
    shown = (xs.mean(), ys.mean() + 70)

    ix, iy = view.to_img(*shown, fit)             # what a click there would store
    tol = 2 / (fit * view.z) + 1
    assert abs(ix - tx) <= tol and abs(iy - ty) <= tol, \
        f"target shown at {shown} maps to {(ix, iy)}, is at {(tx, ty)}"


def test_review_view_maps_screen_to_image_and_back():
    from cvkit.mining.review_frames import View

    view = View()
    view.zoom_at(300, 200, 2.5, 0.4)
    view.clamp(720, 1280, 1280, 720, 0.4)
    for x, y in [(0, 0), (123.5, 456.25), (1279, 719)]:
        sx, sy = view.to_screen(*view.to_img(x, y, 0.4), 0.4)
        assert abs(sx - x) < 1e-9 and abs(sy - y) < 1e-9


class _DrawingCv2(_FakeCv2):
    """Plays keys and mouse gestures; a callable in `keys` is run instead of a key press."""

    def setMouseCallback(self, _win, cb, *a):
        self.mouse = cb

    def waitKey(self, _ms):
        k = self.keys.pop(0) if self.keys else ord("q")
        if callable(k):
            k(self)
            return 255                  # what waitKey(30) & 0xFF gives with no key
        return k


def _drag(fake):
    fake.mouse(fake.EVENT_LBUTTONDOWN, 100, 100, 0, None)
    fake.mouse(fake.EVENT_MOUSEMOVE, 300, 250, 0, None)
    fake.mouse(fake.EVENT_LBUTTONUP, 300, 250, 0, None)


@pytest.mark.skipif(_np is None, reason="needs numpy")
@pytest.mark.parametrize("keys", [[_drag], [ord("2"), _drag]])
def test_review_one_class_list_draws_class_zero(tmp_path, monkeypatch, keys):
    """--classes vehicle drew class 1 (the default for person,vehicle), and the
    "2" key picked it too: every drawn box got an id the dataset does not have."""
    from cvkit.mining import review_frames

    images = tmp_path / "data" / "to_annotate" / "images"
    images.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"")
    (tmp_path / "data" / "mining").mkdir(parents=True)

    fake = _DrawingCv2(keys=keys + [ord(" "), ord("q")])
    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.chdir(tmp_path)

    ap = review_frames.add_args(argparse.ArgumentParser())
    review_frames.run(ap.parse_args(["--mode", "positive", "--width", "1280",
                                     "--classes", "vehicle"]))

    rows = (tmp_path / "data" / "to_annotate" / "labels" / "a.txt").read_text().split()
    assert rows and rows[0] == "0", rows


@pytest.mark.skipif(_cv2 is None or _np is None, reason="needs opencv and numpy")
def test_review_marks_are_drawn_but_not_saved_as_labels():
    from cvkit.mining.review_frames import View, _render, Edit

    img = _np.zeros((720, 1280, 3), dtype=_np.uint8)
    hud = dict(vw=1280, vh=720, fit=1.0, i=1, total=1, name="x", classes=["t"],
               kept=0, dropped=0, tofix=0, marks=[(400, 300, 500, 360, "gap")])
    ed = Edit()
    out = _render(_cv2, _np, img, ed, View(), True, hud)
    orange = (out[:, :, 0] == 0) & (out[:, :, 1] == 165) & (out[:, :, 2] == 255)
    ys, xs = _np.nonzero(orange)
    assert xs.size and 380 <= xs.min() and xs.max() <= 520, "mark not drawn around its box"
    assert ed.boxes == [] and not ed.dirty
