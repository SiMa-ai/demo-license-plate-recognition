"""Unit tests for the licence-plate recognition demo. Host-only: no model, device or network.

Needs numpy, opencv-python-headless and PyYAML; pyneat is not required (main.py imports it lazily).
"""

from __future__ import annotations

import copy
import importlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("yaml")

from tests.utils.config_cases import load_example_main, write_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MAIN_PY = REPO_ROOT / "src" / "lpr" / "main.py"
CONFIG = REPO_ROOT / "configs" / "config.yaml"

main_module = load_example_main(MAIN_PY.parent, "lpr_demo_main")
plates = importlib.import_module("utils.plates")
voting = importlib.import_module("utils.voting")
cv2 = importlib.import_module("cv2")
main_module.cv2, main_module.np, main_module.plates = cv2, np, plates

CharRead, VoteConfig, TrackPlate, PlateRegistry = (voting.CharRead, voting.VoteConfig, voting.TrackPlate,
                                                   voting.PlateRegistry)

pytestmark = pytest.mark.unit


def chars(text: str, prob: float = 0.95) -> list:
    return [CharRead(c, prob) for c in text]


# ----------------------------------------------------------------------------- voting


def test_plate_is_not_shown_before_min_reads():
    track = TrackPlate(VoteConfig(min_reads=3))
    track.add(chars("LM17VWR"))
    track.add(chars("LM17VWR"))
    assert track.locked is None
    track.add(chars("LM17VWR"))
    assert track.locked is not None and track.locked.text == "LM17VWR"


def test_character_vote_outvotes_a_misread():
    track = TrackPlate(VoteConfig(min_reads=3))
    for text in ("KF19XXA", "KF19XXA", "KF1SXXA", "KF19XXA"):
        track.add(chars(text))
    assert track.locked.text == "KF19XXA"


def test_confident_character_beats_shaky_ones():
    """Per-character probabilities weigh the vote: one sure 'O' beats two unsure '0's."""
    track = TrackPlate(VoteConfig(min_reads=1, min_char_margin=0.0, min_read_conf=0.0))
    base = chars("AB12CD")
    sure = base[:5] + [CharRead("O", 0.99)]
    shaky = base[:5] + [CharRead("0", 0.30)]
    for read in (sure, shaky, shaky):
        track.add(read)
    assert track.consensus().text == "AB12CO"


def test_ambiguous_position_is_never_shown():
    """Two readings split 50/50 at one position: the margin rule keeps the plate hidden."""
    track = TrackPlate(VoteConfig(min_reads=3))
    for text in ("WU16YGC", "WU16YOC") * 3:
        track.add(chars(text))
        assert track.locked is None


def test_two_to_one_split_is_not_enough_to_show():
    track = TrackPlate(VoteConfig(min_reads=3))
    for text in ("WU16YGC", "WU16YOC", "WU16YGC"):
        track.add(chars(text))
    assert track.locked is None
    track.add(chars("WU16YGC"))
    assert track.locked.text == "WU16YGC"


def test_lock_is_dropped_when_reads_turn_ambiguous():
    track = TrackPlate(VoteConfig(min_reads=3))
    for _ in range(3):
        track.add(chars("WU16YGC"))
    assert track.locked.text == "WU16YGC"
    for _ in range(3):
        track.add(chars("WU16YOC"))
    assert track.locked is None


def test_length_vote_ignores_a_truncated_read():
    track = TrackPlate(VoteConfig(min_reads=3))
    for text in ("DA59VPP", "DA59VP", "DA59VPP", "DA59VPP"):
        track.add(chars(text))
    assert track.locked.text == "DA59VPP"


def test_whole_format_reads_outvote_fragments_and_stray_characters():
    track = TrackPlate(VoteConfig(min_reads=3))
    for text in ("JI7XNP", "JI7XNP", "JI7XNP", "JI7XNP", "CLJ17XNP"):
        track.add(chars(text), fits_format=False)
    for _ in range(3):
        track.add(chars("LJ17XNP"), fits_format=True)
    assert track.locked.text == "LJ17XNP"


def test_a_foreign_plate_is_shown_after_twice_the_reads():
    track = TrackPlate(VoteConfig(min_reads=3))
    for _ in range(5):
        track.add(chars("PLOQW653"), fits_format=False)
    assert track.locked is None
    track.add(chars("PLOQW653"), fits_format=False)
    assert track.locked.text == "PLOQW653"


def test_a_fragment_is_not_shown_before_whole_reads_arrive():
    track = TrackPlate(VoteConfig(min_reads=3))
    for text, fits in (("JI7XNP", False), ("JI7XNP", False), ("LJ17XNP", True), ("JI7XNP", False),
                       ("LJ17XNP", True), ("LJ17XNP", True)):
        track.add(chars(text), fits_format=fits)
        assert track.locked is None or track.locked.text == "LJ17XNP"
    assert track.locked.text == "LJ17XNP"


def test_fits_format_accepts_every_uk_format():
    for text, fits in (("LJ17XNP", True), ("A123BCD", True), ("ABC123D", True), ("JI7XNP", False),
                       ("PLOQW653", False)):
        assert plates.fits_format(chars(text), "uk") is fits
        assert plates.fits_format(chars(text), "any") is True


def test_low_confidence_and_bad_length_reads_are_rejected():
    track = TrackPlate(VoteConfig(min_read_conf=0.6, min_length=4, max_length=10))
    assert not track.add(chars("AB12CDE", prob=0.4))
    assert not track.add(chars("AB"))
    assert not track.add(chars("AB12CDEFGHIJK"))
    assert track.rejected == 3 and not track.reads


def test_lock_survives_a_burst_of_bad_reads():
    track = TrackPlate(VoteConfig(min_reads=3))
    for _ in range(6):
        track.add(chars("LM17VWR"))
    for _ in range(2):
        track.add(chars("LM17VWB"))
    assert track.locked.text == "LM17VWR"


def test_lock_changes_only_with_more_support():
    track = TrackPlate(VoteConfig(min_reads=3, window=6))
    for _ in range(3):
        track.add(chars("AB12CDE"))
    assert track.locked.text == "AB12CDE"
    for _ in range(6):   # window rolls fully over to a clearly different, better-supported plate
        track.add(chars("XY34ZZZ"))
    assert track.locked.text == "XY34ZZZ"


def test_two_vehicles_never_show_the_same_plate():
    registry = PlateRegistry(VoteConfig(min_reads=3))
    for _ in range(5):
        registry.add_read(1, chars("LM17VWR"))
    for _ in range(3):
        registry.add_read(2, chars("LM17VWR"))
    shown = registry.shown({1, 2}, frame_index=10)
    assert shown == {1: "LM17VWR", 2: None}


def test_a_partial_read_is_shown_as_the_known_full_plate():
    registry = PlateRegistry(VoteConfig(min_reads=3))
    for _ in range(4):
        registry.add_read(1, chars("LJ17XNP"))
    registry.shown({1}, frame_index=0)
    registry.forget(set())                       # the car leaves; it comes back under a new id
    for _ in range(4):
        registry.add_read(2, chars("JI7XNP"))
    assert registry.shown({2}, frame_index=50) == {2: "LJ17XNP"}


def test_fragment_rule_needs_a_real_overlap():
    assert voting.is_fragment("JI7XNP", "LJ17XNP")
    assert voting.is_fragment("LL590N", "LL59ONH")
    assert not voting.is_fragment("KF19XXA", "LJ17XNP")
    assert not voting.is_fragment("XNP", "LJ17XNP")          # too short to be the same plate
    assert not voting.is_fragment("LJ17XNP", "LJ17XNP")


def test_registry_forgets_ended_tracks():
    registry = PlateRegistry(VoteConfig(min_reads=1))
    registry.add_read(1, chars("AB12CDE"))
    registry.add_read(2, chars("XY34ZZZ"))
    registry.forget({2})
    assert set(registry.tracks) == {2}
    assert registry.reads_for(1) == 0 and registry.reads_for(2) == 1


@pytest.mark.parametrize("field,value", [("min_reads", 0), ("min_agreement", 1.5), ("min_char_margin", -0.1),
                                         ("min_read_conf", 2.0), ("min_length", 0), ("max_length", 2),
                                         ("window", 1)])
def test_vote_config_rejects_bad_values(field, value):
    cfg = VoteConfig(**{field: value, **({"min_length": 4} if field == "max_length" else {})})
    with pytest.raises(ValueError):
        cfg.validate()


# ----------------------------------------------------------------------------- plates


def test_plate_goes_to_the_vehicle_that_contains_it():
    vehicles = {1: (0, 0, 200, 200), 2: (300, 0, 500, 200)}
    plate = ((350, 150, 450, 180), 0.9)
    assert plates.assign_plates(vehicles, [plate]) == {2: plate}


def test_overlapping_vehicles_give_the_plate_to_the_nearer_smaller_box():
    """A big van box behind a car also contains the car's plate; the plate goes to the car."""
    vehicles = {1: (0, 0, 600, 400), 2: (100, 150, 350, 400)}
    plate = ((180, 340, 280, 370), 0.9)
    assert plates.assign_plates(vehicles, [plate]) == {2: plate}


def test_one_plate_per_vehicle_and_one_vehicle_per_plate():
    vehicles = {1: (0, 0, 400, 400)}
    strong, weak = ((50, 300, 150, 330), 0.9), ((200, 300, 300, 330), 0.5)
    assert plates.assign_plates(vehicles, [weak, strong]) == {1: strong}


def test_plate_outside_or_on_the_roof_is_not_assigned():
    vehicles = {1: (0, 100, 200, 300)}
    roof = ((50, 105, 150, 125), 0.9)            # centre inside the top quarter
    mostly_out = ((150, 250, 300, 280), 0.9)     # under 80 % inside
    assert plates.assign_plates(vehicles, [roof, mostly_out]) == {}


def test_assignment_does_not_depend_on_detection_order():
    vehicles = {1: (0, 0, 300, 300), 2: (250, 0, 600, 300)}
    a, b = ((50, 220, 150, 250), 0.8), ((350, 220, 450, 250), 0.7)
    assert plates.assign_plates(vehicles, [a, b]) == plates.assign_plates(dict(reversed(vehicles.items())), [b, a])


def test_charset_has_blank_plus_dictionary_lines(tmp_path):
    path = tmp_path / "dict.txt"
    path.write_text("A\nB\n \n", encoding="utf-8")
    assert plates.load_charset(path) == ["<blank>", "A", "B", " "]


def test_shipped_dictionary_matches_the_recognizer_classes():
    charset = plates.load_charset(REPO_ROOT / "models" / "en_dict.txt")
    assert len(charset) == 97


def test_ctc_merges_repeats_drops_blanks_and_keeps_probabilities():
    charset = ["<blank>", "A", "B"]
    steps = [1, 1, 0, 1, 2, 2, 0]
    logits = np.full((len(steps), 3), -5.0, np.float32)
    for t, k in enumerate(steps):
        logits[t, k] = 5.0
    reads = plates.ctc_decode(logits, charset)
    assert "".join(r.char for r in reads) == "AAB"
    assert all(0.99 < r.prob <= 1.0 for r in reads)


def test_ctc_of_all_blanks_is_empty():
    logits = np.zeros((10, 3), np.float32)
    logits[:, 0] = 1.0
    assert plates.ctc_decode(logits, ["<blank>", "A", "B"]) == []


def test_plate_chars_keeps_only_letters_and_digits_uppercased():
    reads = [CharRead(c, 0.9) for c in "lm17-vwr .GB"]
    assert "".join(r.char for r in plates.plate_chars(reads)) == "LM17VWRGB"


def test_wide_plates_are_read_as_one_line_squarer_ones_both_ways():
    wide = np.zeros((30, 150, 3), np.uint8)
    square = np.zeros((60, 100, 3), np.uint8)
    assert len(plates.plate_readings(wide)) == 1
    whole, (top, bottom) = plates.plate_readings(square)
    assert len(whole) == 1 and top.shape[0] > 30 and bottom.shape[0] > 30


@pytest.mark.parametrize("read,fixed", [("KFI9XXA", "KF19XXA"), ("ABI3ALB", "AB13ALB"), ("LL590NH", "LL59ONH"),
                                        ("LMI7VWR", "LM17VWR"), ("EJ13NLU", "EJ13NLU")])
def test_uk_format_fixes_look_alikes_by_position(read, fixed):
    out = plates.normalize(chars(read), "uk")
    assert "".join(c.char for c in out) == fixed


@pytest.mark.parametrize("read", ["PLOQW653", "LL590N", "A123BCD", "ABC123D", "KF19X7A"])
def test_reads_that_cannot_be_uk_format_are_kept_as_read(read):
    assert "".join(c.char for c in plates.normalize(chars(read), "uk")) == read


def test_any_format_keeps_every_read():
    assert "".join(c.char for c in plates.normalize(chars("KFI9XXA"), "any")) == "KFI9XXA"


def test_a_format_match_outranks_a_more_confident_misfit():
    two_lines = chars("LMI7VWR", 0.6)       # fits LL00LLL after the look-alike fix
    one_line = chars("W", 0.95)
    assert plates.read_rank(two_lines, "uk") > plates.read_rank(one_line, "uk")
    assert plates.read_rank(one_line, "any") > plates.read_rank(two_lines, "any")


def test_rec_input_is_48x320_rgb_right_padded():
    line = np.zeros((20, 100, 3), np.uint8)
    line[:, :, 0] = 255                       # blue in BGR
    out = plates.rec_input(line)
    assert out.shape == (48, 320, 3) and out.dtype == np.uint8
    assert out[0, 0].tolist() == [0, 0, 255]   # now RGB
    assert (out[:, 250:] == plates.REC_PAD).all()


def test_crop_plate_clips_to_frame_and_rejects_empty():
    frame = np.zeros((100, 100, 3), np.uint8)
    assert plates.crop_plate(frame, (90, 90, 120, 120)).shape[:2] == (12, 12)   # 6 % margin, clipped at 100
    assert plates.crop_plate(frame, (200, 200, 210, 210)) is None


@pytest.mark.parametrize("text,shown", [("LM17VWR", "LM17 VWR"), ("PLOQW653", "PLOQW653"), ("AB12", "AB12")])
def test_format_plate(text, shown):
    assert plates.format_plate(text) == shown


# ----------------------------------------------------------------------------- main helpers


def test_parse_boxes_clips_and_drops_bad_classes():
    payload = struct.pack("<I", 3)
    payload += struct.pack("<iiiifi", -10, 5, 50, 20, 0.9, 0)
    payload += struct.pack("<iiiifi", 10, 10, 20, 20, 0.8, 7)   # class out of range
    payload += struct.pack("<iiiifi", 90, 90, 30, 30, 0.7, 0)
    boxes = main_module.parse_boxes(payload, 100, 100, 1)
    assert [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in boxes] == [(0.0, 5.0, 40.0, 25.0), (90.0, 90.0, 100.0, 100.0)]


def test_parse_boxes_rejects_a_truncated_payload():
    with pytest.raises(RuntimeError):
        main_module.parse_boxes(struct.pack("<I", 2) + b"\0" * 24, 100, 100, 1)


def test_scene_cut_is_detected_and_a_steady_shot_is_not():
    scene = importlib.import_module("utils.scene")
    cuts = scene.SceneCuts()
    street = np.zeros((90, 160, 3), np.uint8)
    street[:45] = (200, 150, 90)
    sky = np.full((90, 160, 3), (30, 200, 240), np.uint8)
    assert cuts(street) is False
    assert cuts(street.copy()) is False
    assert cuts(sky) is True


def test_cleared_tracker_never_reuses_an_id(tmp_path):
    tracker = main_module.new_tracker(main_module.load_app_config(write_config(tmp_path, base_raw())))
    box = {"x1": 10.0, "y1": 10.0, "x2": 110.0, "y2": 90.0, "score": 0.9, "class_id": 0}
    for i in range(3):
        first = tracker.update([dict(box)], i)
    tracker.clear()
    assert not tracker.active_ids()
    for i in range(3, 6):
        second = tracker.update([dict(box)], i)
    assert first and second and second[0].track_id > first[0].track_id


def test_track_label_is_the_majority_class():
    votes: dict = {}
    dets = [{"x1": 0, "y1": 0, "x2": 100, "y2": 100, "class_id": 2}]
    for cls in (2, 7, 2):
        dets[0]["class_id"] = cls
        main_module.vote_labels(votes, {5: (0, 0, 100, 100)}, dets, [str(i) for i in range(8)])
    assert main_module.track_label(votes, 5) == "2"
    assert main_module.track_label(votes, 9) == "vehicle"


def base_raw() -> dict:
    import yaml
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["output"]["insight"]["host"] = "127.0.0.1"
    return raw


def test_plates_to_read_puts_unlocked_and_larger_plates_first(tmp_path):
    cfg = main_module.load_app_config(write_config(tmp_path, base_raw(), [(("plates", "max_reads_per_frame"), 2)]))
    registry = PlateRegistry(cfg.votes)
    for _ in range(3):
        registry.add_read(1, chars("LM17VWR"))
    assigned = {1: ((0, 0, 200, 40), 0.9), 2: ((0, 0, 80, 20), 0.9), 3: ((0, 0, 120, 30), 0.9),
                4: ((0, 0, 30, 10), 0.9)}   # 4 is below min_plate_width
    assert main_module.plates_to_read(assigned, registry, {1: 0}, 2, cfg) == [3, 2]
    # A locked vehicle is re-read once reread_every frames have passed.
    assert main_module.plates_to_read({1: assigned[1]}, registry, {1: 0}, cfg.reread_every, cfg) == [1]
    assert main_module.plates_to_read({1: assigned[1]}, registry, {1: 0}, 1, cfg) == []


def test_frame_metadata_is_compact_json():
    view = main_module.VehicleView(3, "car", (10.0, 20.0, 110.0, 70.0), "LM17VWR", (40, 60, 80, 68), 4)
    data = json.loads(main_module.frame_metadata([view], 1))
    assert data == {"vehicles": [{"id": 3, "label": "car", "plate": "LM17VWR", "reads": 4,
                                  "bbox": [10.0, 20.0, 100.0, 50.0]}], "plates_total": 1}


def test_vehicle_states_and_captions():
    view = main_module.VehicleView
    read = view(1, "car", (0, 0, 10, 10), "LM17VWR", (2, 6, 8, 8), 5)
    reading = view(2, "van", (0, 0, 10, 10), None, (2, 6, 8, 8), 0)
    voted = view(3, "car", (0, 0, 10, 10), None, None, 2)
    plain = view(4, "bus", (0, 0, 10, 10), None, None, 0)
    assert [main_module.vehicle_state(v) for v in (read, reading, voted, plain)] == ["read", "reading", "reading", "vehicle"]
    assert main_module.vehicle_caption(read) == "#1 car  LM17 VWR"
    assert main_module.vehicle_caption(reading) == "#2 van  reading..."
    assert main_module.vehicle_caption(plain) == "#4 bus"


def test_labels_of_side_by_side_vehicles_do_not_overlap():
    frame = np.zeros((400, 600, 3), np.uint8)
    placed: list = []
    a = main_module.draw_tag(frame, "#1 car  LM17 VWR", (10, 100, 200, 300), (0, 255, 0), placed)
    b = main_module.draw_tag(frame, "#2 car  reading...", (40, 100, 260, 300), (0, 255, 0), placed)
    assert not main_module._overlaps(a, b)


# ----------------------------------------------------------------------------- config


def test_shipped_config_validates_once_host_is_set(tmp_path):
    cfg = main_module.load_app_config(write_config(tmp_path, base_raw()))
    assert cfg.plate_decode == "yolov8" and cfg.vehicle_classes == ("car", "motorcycle", "bus", "truck")
    assert cfg.votes.min_reads >= 3


def test_shipped_config_paths_exist():
    raw = base_raw()
    for key in ("vehicle", "plate", "ocr"):
        assert (REPO_ROOT / raw["models"][key]["path"]).is_file(), raw["models"][key]["path"]
    assert (REPO_ROOT / raw["models"]["vehicle"]["labels"]).is_file()
    assert (REPO_ROOT / raw["models"]["ocr"]["dictionary"]).is_file()
    assert (REPO_ROOT / raw["source"]["video_path"]).is_file()


def test_vehicle_classes_exist_in_the_labels():
    labels = main_module.load_labels(REPO_ROOT / "models" / "coco_labels.txt")
    ids = main_module.class_ids(labels, ("car", "motorcycle", "bus", "truck"), "x")
    assert len(ids) == 4
    with pytest.raises(ValueError):
        main_module.class_ids(labels, ("spaceship",), "x")


BAD = [
    (("output", "insight", "host"), "<insight-host-ip>"),
    (("models", "plate", "decode"), "yolov5"),
    (("source", "type"), "webcam"),
    (("source", "type"), "rtsp"),                       # placeholder URL is still in the config
    (("detection", "plate_score_threshold"), 1.5),
    (("tracking", "high_score_threshold"), 0.1),        # below the vehicle score threshold
    (("tracking", "min_confirmed_hits"), 0),
    (("plates", "min_plate_width"), 4),
    (("plates", "max_reads_per_frame"), 0),
    (("plates", "reread_every"), 0),
    (("plates", "min_reads"), 0),
    (("plates", "window"), 1),
    (("plates", "min_agreement"), "high"),
    (("plates", "format"), "us"),
    (("plates", "format_weight"), 0.5),
    (("output", "save_every"), -1),
    (("output", "insight", "metadata_port"), 9000),
    (("output", "insight", "video_port"), 70000),
    (("runtime", "frames"), -1),
    (("models", "vehicle", "classes"), []),
]


@pytest.mark.parametrize("path,value", BAD, ids=["/".join(p) + "=" + str(v) for p, v in BAD])
def test_config_rejects(tmp_path, path, value):
    with pytest.raises(ValueError):
        main_module.load_app_config(write_config(tmp_path, base_raw(), [(path, value)]))


def test_config_rejects_a_non_mapping(tmp_path):
    with pytest.raises(ValueError):
        main_module.load_app_config(write_config(tmp_path, {}, root=["not", "a", "mapping"]))


def test_validate_config_only_cli(tmp_path):
    path = write_config(tmp_path, base_raw())
    result = subprocess.run([sys.executable, str(MAIN_PY), "--config", str(path), "--validate-config-only"],
                            capture_output=True, text=True, cwd=REPO_ROOT, check=False)
    assert result.returncode == 0, result.stderr
    assert "Config validated" in result.stdout


def test_missing_config_exits_2(tmp_path):
    result = subprocess.run([sys.executable, str(MAIN_PY), "--config", str(tmp_path / "nope.yaml")],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 2


def test_base_raw_is_not_shared_between_tests():
    a, b = base_raw(), base_raw()
    a["plates"]["min_reads"] = 99
    assert b["plates"]["min_reads"] != 99 and copy.deepcopy(a) == a


# ----------------------------------------------------------------------------- identity guards


def _det(x1, y1, x2, y2, score=0.9):
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": score, "class_id": 0}


def _guarded_tracker(**overrides):
    tracker_module = importlib.import_module("utils.tracker")
    options = dict(high_score_threshold=0.45, new_track_threshold=0.45, match_iou_threshold=0.2,
                   max_center_distance=1.5, max_missing_frames=20, min_confirmed_hits=1,
                   center_distance_enabled=True, max_size_ratio=1.5, max_predict_frames=5,
                   center_distance_max_missing=2)
    options.update(overrides)
    return tracker_module.ObjectTracker(tracker_module.TrackerConfig(**options))


def test_tracker_never_moves_a_near_vehicle_onto_a_far_one():
    tracker = _guarded_tracker()
    near = tracker.update([_det(400, 400, 700, 650)], 0)[0].track_id
    # The near car is hidden; a far, small car appears within the old distance gate.
    far = tracker.update([_det(560, 380, 620, 420)], 1)
    assert far and far[0].track_id != near


def test_tracker_without_guards_keeps_old_behaviour():
    tracker = _guarded_tracker(max_size_ratio=0.0, max_predict_frames=0, center_distance_max_missing=-1)
    near = tracker.update([_det(400, 400, 700, 650)], 0)[0].track_id
    assert tracker.update([_det(560, 380, 620, 420)], 1)[0].track_id == near


def test_tracker_matches_a_long_hidden_vehicle_only_by_overlap():
    tracker = _guarded_tracker()
    tid = tracker.update([_det(100, 100, 200, 180)], 0)[0].track_id
    # Seen again 10 frames later, nearby but not overlapping: a different vehicle.
    assert tracker.update([_det(215, 100, 315, 180)], 10)[0].track_id != tid
    # Seen again overlapping its old box: the same vehicle.
    tracker = _guarded_tracker()
    tid = tracker.update([_det(100, 100, 200, 180)], 0)[0].track_id
    assert tracker.update([_det(110, 100, 210, 180)], 10)[0].track_id == tid


def test_tracker_rejects_bad_guard_settings():
    tracker_module = importlib.import_module("utils.tracker")
    for bad in ({"max_size_ratio": 0.5}, {"max_predict_frames": -1}, {"center_distance_max_missing": -2}):
        with pytest.raises(ValueError):
            tracker_module.TrackerConfig(**bad).validate()


@pytest.mark.parametrize("box, jump", [
    ((105, 100, 205, 180), False),        # normal motion
    ((300, 100, 400, 180), True),         # moved two widths in one frame
    ((100, 100, 140, 130), True),         # shrank to a far vehicle's size
    ((100, 100, 210, 190), False),        # approaching: grows a little
])
def test_jumped(box, jump):
    assert main_module.jumped((100, 100, 200, 180), box, 0.6) is jump
    assert main_module.jumped((100, 100, 200, 180), box, 0.0) is False


def test_registry_drop_forgets_one_track():
    registry = voting.PlateRegistry(voting.VoteConfig())
    registry.tracks[1] = voting.TrackPlate(registry.cfg)
    registry.tracks[2] = voting.TrackPlate(registry.cfg)
    registry.drop(1)
    registry.drop(99)
    assert set(registry.tracks) == {2}
