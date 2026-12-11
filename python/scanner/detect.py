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
    """Recover a large page when its edge contour is interrupted."""
    scale = min(1.0, 600 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, mask = cv2.threshold(cv2.GaussianBlur(saturation, (7, 7), 0), 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(quad) != 4 or not 0.3*w*h < cv2.contourArea(contour) < 0.96*w*h:
            continue
        points = quad.reshape(4, 2)
        if np.all((points > 1) & (points < [w-2, h-2])) and cv2.contourArea(contour) > 0.92*cv2.contourArea(hull):
            return order_corners(points.astype(np.float32)) / scale

    line_image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(line_image, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return None
    sides = {}
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2-x1, y2-y1
        x, y = (x1+x2)/(2*w), (y1+y2)/(2*h)
        if abs(dx) > 0.28*w and abs(dy) < 0.25*abs(dx) and (y < 0.3 or y > 0.7):
            side = "top" if y < 0.3 else "bottom"
        elif abs(dy) > 0.25*h and abs(dx) < 0.25*abs(dy) and (x < 0.25 or x > 0.75):
            side = "left" if x < 0.25 else "right"
        else:
            continue
        length = np.hypot(dx, dy)
        if side not in sides or length > sides[side][0]:
            sides[side] = length, np.array([-dy, dx, dy*x1-dx*y1])
    if len(sides) != 4:
        return None
    points = []
    for horizontal, vertical in [('top','left'), ('top','right'), ('bottom','right'), ('bottom','left')]:
        cross = np.cross(sides[horizontal][1], sides[vertical][1])
        point = cross[:2] / cross[2]
        if np.any(point < [-0.04*w, -0.04*h]) or np.any(point > [1.04*w, 1.04*h]):
            return None
        points.append(np.clip(point, 0, [w-1, h-1]))
    return np.array(points, np.float32) / scale
