"""3~4단계: 문서 영역 검출 + 꼭짓점 정렬 (담당: 신승준)

앱(Dart)의 lib/pipeline/detect.dart 와 같은 동작을 유지할 것.
"""
from __future__ import annotations

import cv2
import numpy as np

# 문서로 인정할 최소 면적 (처리 이미지 면적 대비 비율)
MIN_AREA_RATIO = 0.10

# approxPolyDP 의 epsilon = APPROX_EPS * 둘레
APPROX_EPS = 0.02

# 면적 상위 몇 개의 윤곽선만 검사할지
TOP_K = 5


def find_document(edges: np.ndarray) -> np.ndarray | None:
    """엣지 맵에서 문서(꼭짓점 4개인 볼록 다각형)를 찾는다.

    Returns:
        corners: float32 (4, 2) 배열, 처리 이미지 좌표계. 정렬되지 않은 상태.
        못 찾으면 None.
    """
    h, w = edges.shape[:2]
    min_area = MIN_AREA_RATIO * h * w

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:TOP_K]

    for c in contours:
        if cv2.contourArea(c) < min_area:
            break
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, APPROX_EPS * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    # TODO(신승준): 4각형이 안 나올 때 convexHull / minAreaRect 로 근사하는 대안
    return None


def order_corners(corners: np.ndarray) -> np.ndarray:
    """꼭짓점을 좌상, 우상, 우하, 좌하 순서로 정렬한다.

    1) 무게중심 기준 각도(atan2)로 정렬해 시계 방향 순서를 만든다 (이미지 좌표는 y 가 아래로 증가).
    2) x+y 가 가장 작은 점(좌상)이 맨 앞에 오도록 돌린다.

    예전의 'x+y / y-x 최소·최대' 방식은 문서가 45° 근처로 기울면 같은 점을 두 번 골라
    꼭짓점이 겹쳤다. 각도 정렬은 항상 서로 다른 네 점을 돌려준다.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles, kind="stable")]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)

def find_paper_border(image: np.ndarray) -> np.ndarray | None:
    """Find a page quad at any rotation from luminance and color edges."""
    height, width = image.shape[:2]
    scale = min(1.0, 600 / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    if min(w, h) < 8:
        return None

    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab_b = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 2]
    kernel = np.ones((5, 5), np.uint8)
    best, best_score = None, 0.0
    padding = 0.015 * min(w, h)

    for channel, thresholds in (
        (gray, ((25, 70), (45, 120))),
        (lab_b, ((12, 36),)),
        (small[:, :, 2], ((45, 120),)),
    ):
        blurred = cv2.GaussianBlur(channel, (5, 5), 0)
        for low, high in thresholds:
            edges = cv2.Canny(blurred, low, high)
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
                area = cv2.contourArea(contour)
                if not MIN_AREA_RATIO * w * h <= area <= 0.88 * w * h:
                    continue
                hull = cv2.convexHull(contour)
                solidity = area / cv2.contourArea(hull)
                if solidity < 0.80:
                    continue
                quad = cv2.approxPolyDP(hull, APPROX_EPS * cv2.arcLength(hull, True), True)
                if len(quad) != 4 or not cv2.isContourConvex(quad):
                    continue
                points = quad.reshape(4, 2)
                near_edge = np.any((points < padding) | (points > [w - 1 - padding, h - 1 - padding]), axis=1)
                edge_count = np.count_nonzero(near_edge)
                if edge_count >= 3:
                    continue
                score = area * solidity * (1 - 0.12 * edge_count)
                if score > best_score:
                    best, best_score = points, score

    if best is None:
        return None
    return order_corners(best) * np.array([width / w, height / h], np.float32)
