import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanner import (CornerTracker, detect_edges, enhance, find_document, order_corners,
                     preprocess, scan, warp_document)
from scanner.detect import find_paper_border
from scanner.synthetic import DEFAULT_CORNERS, make_photo

GOLDEN = Path(__file__).resolve().parents[2] / "data" / "golden"


@pytest.mark.parametrize("points", [
    [[290, 130], [515, 260], [330, 565], [105, 435]],
    [[77, 240], [539, 220], [565, 452], [94, 473]],
])
def test_photo_corner_detection_ignores_background_frame(points):
    photo = np.full((700, 620, 3), (55, 85, 110), np.uint8)
    cv2.rectangle(photo, (2, 2), (617, 697), (20, 20, 20), 5)
    cv2.fillConvexPoly(photo, np.array(points, np.int32), (190, 203, 208))

    found = find_paper_border(photo)

    assert found is not None
    truth = order_corners(np.array(points))
    assert np.linalg.norm(found - truth, axis=1).max() < 10


def test_paper_border_finds_low_contrast_color_paper():
    """밝기가 배경과 거의 같은 색 종이: 기본 검출은 실패하고 보조 검출은 색 채널로 찾는다.
    (Dart: app/test/paper_border_test.dart 같은 장면)"""
    points = [[290, 130], [515, 260], [330, 565], [105, 435]]
    photo = np.full((700, 620, 3), 128, np.uint8)
    cv2.fillConvexPoly(photo, np.array(points, np.int32), (60, 140, 150))

    gray, _ = preprocess(photo)
    assert find_document(detect_edges(gray)) is None
    found = find_paper_border(photo)
    assert found is not None
    assert np.linalg.norm(found - order_corners(np.array(points)), axis=1).max() < 10


@pytest.fixture
def photo():
    return make_photo(DEFAULT_CORNERS)


def test_preprocess_resizes_and_returns_ratio(photo):
    gray, ratio = preprocess(photo)
    assert gray.ndim == 2
    assert max(gray.shape) == 480
    assert ratio == pytest.approx(1200 / 480)


def test_preprocess_accepts_gray_input(photo):
    gray, _ = preprocess(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
    assert gray.ndim == 2


def test_detects_document_corners(photo):
    gray, ratio = preprocess(photo)
    corners = find_document(detect_edges(gray))
    assert corners is not None
    found = order_corners(corners) * ratio
    err = np.linalg.norm(found - DEFAULT_CORNERS, axis=1).max()
    assert err < 15, f"꼭짓점 오차 {err:.1f}px"


def test_no_document_returns_none():
    blank = np.full((600, 800, 3), 80, np.uint8)
    gray, _ = preprocess(blank)
    assert find_document(detect_edges(gray)) is None


def test_order_corners_any_input_order():
    tl, tr, br, bl = DEFAULT_CORNERS
    shuffled = np.array([br, tl, bl, tr])
    np.testing.assert_allclose(order_corners(shuffled), DEFAULT_CORNERS)


@pytest.mark.parametrize("deg", [0, 15, 30, 40, 45, 50, 60, 89])
def test_order_corners_rotated_gives_distinct_clockwise_points(deg):
    """45° 근처에서도 꼭짓점이 겹치지 않고, 시계 방향이며, 좌상(x+y 최소)부터 시작한다."""
    a = np.deg2rad(deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rect = np.array([[-150, -200], [150, -200], [150, 200], [-150, 200]], np.float32)
    pts = (rect @ rot.T + [400, 400]).astype(np.float32)
    for perm in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]):
        out = order_corners(pts[perm])
        assert len({tuple(p) for p in out.round(3)}) == 4
        # 시계 방향(이미지 좌표, y 아래) = 신발끈 공식 넓이가 양수
        x, y = out[:, 0], out[:, 1]
        assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
        assert np.argmin(out.sum(axis=1)) == 0


def test_warp_output_size():
    img = np.zeros((900, 1200, 3), np.uint8)
    out = warp_document(img, DEFAULT_CORNERS)
    tl, tr, br, bl = DEFAULT_CORNERS
    expected_w = round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    expected_h = round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    assert out.shape[:2] == (expected_h, expected_w)


@pytest.mark.parametrize("mode", ["color", "gray", "global", "otsu", "adaptive"])
def test_enhance_modes(photo, mode):
    out = enhance(photo, mode)
    if mode == "color":
        assert out.ndim == 3
    else:
        assert out.ndim == 2
    if mode in ("global", "otsu", "adaptive"):
        assert set(np.unique(out)) <= {0, 255}


def test_full_scan(photo):
    result, fr = scan(photo)
    assert result is not None
    assert fr.corners_full is not None


def test_tracker_becomes_stable_and_survives_dropouts():
    t = CornerTracker(stable_frames=5, max_missed=2)
    stable = False
    for _ in range(10):
        _, stable = t.update(DEFAULT_CORNERS + np.random.uniform(-1, 1, (4, 2)))
    assert stable
    smoothed, stable = t.update(None)  # 한 프레임 놓쳐도 결과 유지
    assert smoothed is not None and not stable
    for _ in range(3):
        smoothed, _ = t.update(None)
    assert smoothed is None


@pytest.mark.skipif(not (GOLDEN / "golden.json").exists(), reason="골든 데이터 없음")
def test_golden_matches():
    """Dart 구현(app/test/golden_test.dart)과 같은 기준 데이터로 비교한다."""
    spec = json.loads((GOLDEN / "golden.json").read_text(encoding="utf-8"))
    for case in spec["cases"]:
        encoded = (GOLDEN / case["image"]).read_bytes()
        img = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        gray, ratio = preprocess(img)
        corners = find_document(detect_edges(gray))
        assert corners is not None, case["image"]
        found = order_corners(corners) * ratio
        err = np.linalg.norm(found - np.array(case["corners"]), axis=1).max()
        assert err < spec["tolerance_px"], f'{case["image"]}: {err:.1f}px'
