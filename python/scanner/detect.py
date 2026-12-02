"""3~4단계: 문서 영역 검출 + 꼭짓점 정렬 (담당: 신승준)

앱(Dart)의 lib/pipeline/detect.dart 와 같은 동작을 유지할 것.

면적(볼록 껍질 기준)이 큰 윤곽선부터 다음 두 방법을 차례로 시도하고, 모두 실패하면 3)을 쓴다.

  1) 긴 변 4개로 복원 (_quad_from_sides)
     윤곽선을 촘촘히 근사해 선분으로 나누고, 같은 직선 위의 선분끼리 묶어 길이가 가장 긴 직선 4개를
     문서의 네 변으로 본다. 이웃한 두 변의 교점이 꼭짓점이다.
     손가락이 변을 파거나(어두운 손가락) 변 밖으로 튀어나와도(피부색 손가락), 모서리 하나를 가리거나
     모서리가 접혀도 네 변의 나머지 부분은 직선으로 남아 있으므로 꼭짓점을 되찾을 수 있다.
  2) 기존 4각형 근사
     approxPolyDP 로 꼭짓점 4개짜리 볼록 다각형이 나오면 그대로 쓴다. 1)이 실패할 때만 쓴다.
     (문서 일부가 화면 밖으로 나가 변이 화면 가장자리에 붙은 경우 등)
  3) 화면 전체의 긴 직선으로 복원 (_quad_from_all_lines, 그레이 영상이 있을 때만)
     실제 사진에서는 문서 테두리가 모서리에서 끊겨 윤곽선 여러 개로 쪼개지거나(밝은 책상, 클리어파일),
     노트북·화면 테두리와 이어져 하나의 큰 윤곽선에 묻힌다. 그러면 1)·2)는 윤곽선 하나 안에서 네 변을
     찾지 못한다. 3)은 모든 윤곽선의 긴 선분을 모아 직선으로 묶고, 마주보는 직선 두 쌍으로 만들 수 있는
     4각형 중 '선분이 덮는 비율² × 면적' 이 가장 큰 것을 고른다.

문서는 바깥(책상·배경)보다 밝다는 점도 쓴다 (_side_diffs: 각 변을 따라 안쪽·바깥쪽 밝기를 비교).
  - 1)·2)의 결과: 네 변 안팎 밝기 차의 평균이 MIN_CONTRAST 이상이어야 한다.
    문서 안쪽 글자 단락이나 표의 윤곽을 문서로 잡는 것을 막는다 (글자 단락은 안쪽이 더 어둡다).
  - 3)의 결과: 변마다 '안쪽이 POOL_SIDE_DIFF 이상 밝은 지점' 이 POOL_BRIGHT_FRAC 이상이어야 한다.
    노트북 테두리나 글자 줄 경계를 문서의 변으로 고르는 것을 막는다.

1)의 결과는 '네 변이 실제 윤곽선으로 얼마나 덮여 있는가(SIDE_MIN_COVERAGE)'로 문서가 아닌 물체를 거른다.
원은 짧은 선분이 조금씩 꺾이며 이어지므로 같은 직선으로 묶이는 길이가 둘레의 일부밖에 안 되고,
다각형·L자 모양은 네 변으로 복원한 4각형의 둘레 중 비어 있는 부분이 많다.
(처음에는 '볼록 껍질 대비 면적'으로 걸렀는데, 손이 크게 들어오면 껍질이 커져서 맞게 찾은 사각형까지 버렸다.)
같은 직선 위의 선분이 꼭짓점 밖으로 많이 삐져나가면(SIDE_MAX_OVERHANG, L자 모양 등) 바깥 테두리가 아니므로 버리고,
꼭짓점이 화면 가장자리에 닿으면(문서가 같은 밝기의 배경과 붙어 버린 경우)도 버린다.
"""
from __future__ import annotations

import cv2
import numpy as np

# 문서로 인정할 최소 면적 (처리 이미지 면적 대비 비율)
MIN_AREA_RATIO = 0.10

# approxPolyDP 의 epsilon = APPROX_EPS * 둘레 (방법 2)
APPROX_EPS = 0.02

# 면적 상위 몇 개의 윤곽선만 검사할지
TOP_K = 5

# [방법 1] 선분으로 나눌 때의 촘촘한 근사 epsilon (둘레 대비)
SIDE_EPS = 0.005

# [방법 1] 두 선분을 같은 직선으로 묶는 기준: 각도 차(도), 직선까지 거리(처리 이미지 대각선 대비)
SIDE_ANGLE_TOL = 6.0
SIDE_DIST_TOL = 0.015

# [방법 1] 변으로 인정할 최소 길이 (둘레/4 대비). 이보다 짧은 직선만 남으면 4각형이 아니다.
SIDE_MIN_RATIO = 0.15

# [방법 1] 복원한 4각형의 네 변 위에 실제 선분이 덮고 있는 길이 / 4각형 둘레 의 하한.
# 틀린 사각형을 띄우는 것보다 못 찾는 편이 낫기 때문에 가린 문서가 통과하는 선에서 높게 잡는다.
SIDE_MIN_COVERAGE = 0.8

# [방법 1] 변과 같은 직선 위인데 꼭짓점 밖으로 삐져나간 선분 길이 / 변 길이 의 상한 (L자 모양은 0.5 이상)
SIDE_MAX_OVERHANG = 0.25

# [방법 1] 꼭짓점이 화면 가장자리에서 이 거리(px, 처리 이미지 기준) 안에 있으면 버린다.
SIDE_BORDER_MARGIN = 2

# [밝기] 변마다 비교할 지점 수, 변에서 안쪽으로 떨어진 거리(px)
BRIGHT_SAMPLES = 24
BRIGHT_OFFSET = 4.0

# [방법 1·2] 네 변 안팎 밝기 차(안쪽 - 바깥쪽, 바깥도 BRIGHT_OFFSET) 평균의 하한
# 합성 문서는 최소 26, 실제 사진에서 잘못 잡힌 글자 단락은 -10 이었다.
MIN_CONTRAST = 10.0

# [방법 3] 선분 근사 epsilon = POOL_EPS * (가로 + 세로), 선분 최소 길이 = POOL_SEG_MIN * 긴 변
POOL_EPS = 0.005
POOL_SEG_MIN = 0.05

# [방법 3] 후보 직선: 선분이 덮는 길이 >= POOL_LINE_MIN * 짧은 변, 길이 순 상위 POOL_TOP 개
POOL_LINE_MIN = 0.15
POOL_TOP = 12

# [방법 3] 마주보는 변: 각도 차 <= POOL_PAR_TOL(도), 거리 >= POOL_MIN_GAP * 짧은 변
#          이웃한 변: 각도 차 >= POOL_CROSS_TOL(도)
POOL_PAR_TOL = 35.0
POOL_MIN_GAP = 0.25
POOL_CROSS_TOL = 45.0

# [방법 3] 꼭짓점이 화면 밖으로 나가도 되는 정도 (가로·세로 대비). 문서 모서리가 살짝 잘린 사진도 받는다.
POOL_OUTSIDE = 0.05

# [방법 3] 네 변 위를 선분이 덮는 비율의 하한 (1·2보다 낮다: 실제 사진은 테두리가 군데군데 끊긴다)
POOL_MIN_COVERAGE = 0.6

# [방법 3] 변마다 밝기 비교: 바깥쪽은 POOL_OFFSET_OUT(px)에서 잰다 (글자 줄 두께보다 멀리).
# 안쪽이 POOL_SIDE_DIFF 이상 밝은 지점이 POOL_BRIGHT_FRAC 이상이어야 한다.
POOL_OFFSET_OUT = 10.0
POOL_SIDE_DIFF = 8.0
POOL_BRIGHT_FRAC = 0.6


def find_document(edges: np.ndarray, gray: np.ndarray | None = None) -> np.ndarray | None:
    """엣지 맵에서 문서(꼭짓점 4개인 볼록 다각형)를 찾는다.

    Args:
        edges: detect_edges 결과
        gray: preprocess 결과 그레이 영상 (같은 크기). 주면 밝기 검사와 방법 3을 쓴다.

    Returns:
        corners: float32 (4, 2) 배열, 처리 이미지 좌표계. 정렬되지 않은 상태.
        못 찾으면 None.
    """
    h, w = edges.shape[:2]
    min_area = MIN_AREA_RATIO * h * w

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 끊기거나 파인 윤곽선은 contourArea 가 작게 나오므로 볼록 껍질 면적으로 순위를 매긴다.
    candidates = []
    for c in contours:
        _, _, bw, bh = cv2.boundingRect(c)
        if bw * bh < min_area:  # 껍질 면적 <= 외접 사각형 면적이므로 미리 거른다
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area >= min_area:
            candidates.append((hull_area, c))
    candidates.sort(key=lambda t: t[0], reverse=True)

    def brighter_inside(quad: np.ndarray) -> bool:
        if gray is None:
            return True
        diffs = [d for side in _side_diffs(gray, quad, BRIGHT_OFFSET, BRIGHT_OFFSET) for d in side]
        return bool(diffs) and float(np.mean(diffs)) >= MIN_CONTRAST

    for _, c in candidates[:TOP_K]:
        quad = _quad_from_sides(c, w, h)
        if quad is not None and brighter_inside(quad):
            return quad
        if cv2.contourArea(c) >= min_area:
            approx = cv2.approxPolyDP(c, APPROX_EPS * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32)
                if brighter_inside(quad):
                    return quad

    return None if gray is None else _quad_from_all_lines(edges, gray)


def _quad_from_sides(contour: np.ndarray, img_w: int, img_h: int) -> np.ndarray | None:
    """윤곽선에서 가장 긴 직선 4개를 찾아 이웃한 직선의 교점을 꼭짓점으로 돌려준다. 실패하면 None."""
    peri = cv2.arcLength(contour, True)
    poly = cv2.approxPolyDP(contour, SIDE_EPS * peri, True).reshape(-1, 2).astype(np.float64)
    n = len(poly)
    if n < 4:
        return None

    # 1. 선분을 같은 직선끼리 묶는다. 묶음 = [단위 법선, 법선 방향 거리, 누적 길이, 선분 목록]
    angle_tol = np.cos(np.deg2rad(SIDE_ANGLE_TOL))
    dist_tol = SIDE_DIST_TOL * float(np.hypot(img_w, img_h))
    groups: list[list] = []
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        length = float(np.linalg.norm(q - p))
        if length < 1e-6:
            continue
        normal = np.array([p[1] - q[1], q[0] - p[0]]) / length
        mid = (p + q) / 2
        for g in groups:
            if abs(float(g[0] @ normal)) >= angle_tol and abs(float(g[0] @ mid) - g[1]) <= dist_tol:
                g[2] += length
                g[3].append((p, q))
                break
        else:
            groups.append([normal, float(normal @ mid), length, [(p, q)]])

    groups.sort(key=lambda g: g[2], reverse=True)
    if len(groups) < 4 or groups[3][2] < SIDE_MIN_RATIO * peri / 4:
        return None

    # 2. 각 묶음의 선분들에 직선을 맞춘다 (선분 위 균일 분포의 최소제곱 직선)
    lines = [(*_fit_line(g[3]), g[3]) for g in groups[:4]]

    # 3. 문서 중심에서 본 방향 순서로 변을 정렬하고, 이웃한 변의 교점을 구한다
    center = poly.mean(axis=0)

    def direction(line):
        point, d, _ = line
        foot = point + float((center - point) @ d) * d
        return np.arctan2(foot[1] - center[1], foot[0] - center[0])

    lines.sort(key=direction)
    corners = []
    for i in range(4):
        x = _intersect(lines[i], lines[(i + 1) % 4])
        if x is None:
            return None
        corners.append(x)
    quad = np.array(corners, np.float32)
    if not _is_convex(quad) or _touches_border(quad, img_w, img_h):
        return None

    # 4. 각 변(꼭짓점 i-1 ~ i) 위에 실제 선분이 얼마나 있는지 센다.
    #    같은 직선 위인데 꼭짓점 밖으로 많이 삐져나간 선분이 있으면 이 4각형은 윤곽의 바깥 테두리가 아니다
    #    (L자 모양 등). 손가락 테두리가 우연히 변과 한 직선에 놓이는 정도는 봐준다.
    covered = 0.0
    for i, (point, d, segments) in enumerate(lines):
        ta = float((corners[i - 1] - point) @ d)
        tb = float((corners[i] - point) @ d)
        lo, hi = min(ta, tb), max(ta, tb)
        overhang = 0.0
        for p, q in segments:
            t1, t2 = sorted((float((p - point) @ d), float((q - point) @ d)))
            covered += max(0.0, min(hi, t2) - max(lo, t1))
            overhang += max(0.0, min(t2, lo - dist_tol) - t1) + max(0.0, t2 - max(t1, hi + dist_tol))
        if overhang > SIDE_MAX_OVERHANG * (hi - lo):
            return None
    return quad if covered >= SIDE_MIN_COVERAGE * _perimeter(quad) else None


def _quad_from_all_lines(edges: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
    """[방법 3] 모든 윤곽선의 긴 선분을 직선으로 묶고, 마주보는 직선 두 쌍으로 4각형을 만든다."""
    h, w = edges.shape[:2]
    short, long_ = min(w, h), max(w, h)

    # 1. 모든 윤곽선(안쪽 포함)을 근사해서 긴 선분만 모은다
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    eps, seg_min = POOL_EPS * (w + h), POOL_SEG_MIN * long_
    segments = []
    for c in contours:
        if cv2.arcLength(c, False) < seg_min:
            continue
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            if float(np.linalg.norm(q - p)) >= seg_min:
                segments.append((p, q))

    # 2. 긴 선분부터 같은 직선끼리 묶는다 (기준은 방법 1과 같다)
    segments.sort(key=lambda s: -float(np.linalg.norm(s[1] - s[0])))
    angle_tol = np.cos(np.deg2rad(SIDE_ANGLE_TOL))
    dist_tol = SIDE_DIST_TOL * float(np.hypot(w, h))
    groups: list[list] = []
    for p, q in segments:
        length = float(np.linalg.norm(q - p))
        normal = np.array([p[1] - q[1], q[0] - p[0]]) / length
        mid = (p + q) / 2
        for g in groups:
            if abs(float(g[0] @ normal)) >= angle_tol and abs(float(g[0] @ mid) - g[1]) <= dist_tol:
                g[2].append((p, q))
                break
        else:
            groups.append([normal, float(normal @ mid), [(p, q)]])

    lines = []  # (지나는 점, 단위 방향, 선분 목록, 덮는 길이)
    for g in groups:
        point, d = _fit_line(g[2])
        covered = _covered_length(point, d, g[2], -np.inf, np.inf)
        if covered >= POOL_LINE_MIN * short:
            lines.append((point, d, g[2], covered))
    lines.sort(key=lambda line: -line[3])
    lines = lines[:POOL_TOP]

    # 3. 마주보는 직선 쌍: 거의 평행하고 충분히 떨어져 있을 것
    par, cross = np.cos(np.deg2rad(POOL_PAR_TOL)), np.cos(np.deg2rad(POOL_CROSS_TOL))
    pairs = []
    for a in range(len(lines)):
        for b in range(a + 1, len(lines)):
            (pa, da, _, _), (pb, db, _, _) = lines[a], lines[b]
            if abs(float(da @ db)) < par:
                continue
            if abs(float(da[0] * (pb[1] - pa[1]) - da[1] * (pb[0] - pa[0]))) < POOL_MIN_GAP * short:
                continue
            pairs.append((a, b))

    # 4. 직선 쌍 두 개로 4각형을 만들어 검사하고, 덮는 비율² × 면적이 가장 큰 것을 고른다
    best, best_score = None, -1.0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (a1, a2), (b1, b2) = pairs[i], pairs[j]
            if len({a1, a2, b1, b2}) < 4 or abs(float(lines[a1][1] @ lines[b1][1])) > cross:
                continue
            order = [lines[a1], lines[b1], lines[a2], lines[b2]]
            corners = []
            for k in range(4):
                x = _intersect(order[k], order[(k + 1) % 4])
                if x is None or not (-POOL_OUTSIDE * w <= x[0] <= (1 + POOL_OUTSIDE) * w
                                     and -POOL_OUTSIDE * h <= x[1] <= (1 + POOL_OUTSIDE) * h):
                    break
                corners.append(x)
            if len(corners) < 4:
                continue
            quad = np.array(corners, np.float32)
            area = _polygon_area(quad)
            if not _is_convex(quad) or area < MIN_AREA_RATIO * w * h:
                continue
            covered = 0.0
            for k, (point, d, segs, _) in enumerate(order):
                ta, tb = float((corners[k - 1] - point) @ d), float((corners[k] - point) @ d)
                covered += _covered_length(point, d, segs, min(ta, tb), max(ta, tb))
            coverage = covered / _perimeter(quad)
            if coverage < POOL_MIN_COVERAGE:
                continue
            score = coverage * coverage * area
            if score <= best_score:
                continue
            sides = _side_diffs(gray, quad, BRIGHT_OFFSET, POOL_OFFSET_OUT)
            if all(not s or sum(d >= POOL_SIDE_DIFF for d in s) >= POOL_BRIGHT_FRAC * len(s) for s in sides):
                best, best_score = quad, score
    return best


def _covered_length(point, d, segments, lo: float, hi: float) -> float:
    """직선 위 [lo, hi] 구간을 선분들이 덮는 길이 (겹치는 부분은 한 번만 센다)"""
    spans = sorted(tuple(sorted((float((p - point) @ d), float((q - point) @ d)))) for p, q in segments)
    total, cur_a, cur_b = 0.0, None, None
    for a, b in spans:
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total


def _side_diffs(gray: np.ndarray, quad: np.ndarray, off_in: float, off_out: float) -> list[list[float]]:
    """변마다 BRIGHT_SAMPLES 지점에서 (안쪽 off_in 밝기 - 바깥쪽 off_out 밝기). 화면 밖 지점은 뺀다."""
    h, w = gray.shape[:2]
    q = quad.astype(np.float64)
    center = q.mean(axis=0)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        side = []
        if length > 0:
            normal = np.array([a[1] - b[1], b[0] - a[0]]) / length
            if float(normal @ (center - (a + b) / 2)) < 0:
                normal = -normal  # 안쪽 방향
            for k in range(BRIGHT_SAMPLES):
                p = a + (b - a) * ((k + 0.5) / BRIGHT_SAMPLES)
                xi, yi = p + normal * off_in
                xo, yo = p - normal * off_out
                if min(xi, yi, xo, yo) < 0 or max(xi, xo) > w - 1 or max(yi, yo) > h - 1:
                    continue
                side.append(float(gray[int(yi + 0.5), int(xi + 0.5)]) - float(gray[int(yo + 0.5), int(xo + 0.5)]))
        out.append(side)
    return out


def _polygon_area(pts: np.ndarray) -> float:
    """신발끈 공식"""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _fit_line(segments) -> tuple[np.ndarray, np.ndarray]:
    """선분들 위에 고르게 퍼진 점들에 대한 최소제곱 직선 (지나는 점, 단위 방향).

    선분 p→q 위 균일 분포의 평균은 (p+q)/2, 2차 모멘트는 (ppᵀ + qqᵀ)/3 + (pqᵀ + qpᵀ)/6 이므로
    점을 뽑지 않고 길이 가중 합으로 바로 계산한다. (Dart 와 같은 식)
    """
    total = 0.0
    mean = np.zeros(2)
    second = np.zeros((2, 2))
    for p, q in segments:
        length = float(np.linalg.norm(q - p))
        total += length
        mean += length * (p + q) / 2
        second += length * ((np.outer(p, p) + np.outer(q, q)) / 3 + (np.outer(p, q) + np.outer(q, p)) / 6)
    mean /= total
    cov = second / total - np.outer(mean, mean)
    theta = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    return mean, np.array([np.cos(theta), np.sin(theta)])


def _intersect(a, b) -> np.ndarray | None:
    """두 직선 (점, 방향, ...) 의 교점. 거의 평행하면 None."""
    pa, da, pb, db = a[0], a[1], b[0], b[1]
    denom = da[0] * db[1] - da[1] * db[0]
    if abs(denom) < 1e-6:
        return None
    t = ((pb[0] - pa[0]) * db[1] - (pb[1] - pa[1]) * db[0]) / denom
    return pa + t * da


def _touches_border(quad: np.ndarray, img_w: int, img_h: int) -> bool:
    m = SIDE_BORDER_MARGIN
    return any(x <= m or y <= m or x >= img_w - 1 - m or y >= img_h - 1 - m for x, y in quad)


def _perimeter(quad: np.ndarray) -> float:
    q = quad.astype(np.float64)
    return float(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum())


def _is_convex(quad: np.ndarray) -> bool:
    """네 꼭짓점에서 외적의 부호가 모두 같으면 볼록"""
    q = quad.astype(np.float64)
    signs = []
    for i in range(4):
        o, a, b = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        signs.append((a[0] - o[0]) * (b[1] - a[1]) - (a[1] - o[1]) * (b[0] - a[0]))
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def order_corners(corners: np.ndarray) -> np.ndarray:
    """꼭짓점을 좌상, 우상, 우하, 좌하 순서로 정렬한다.

    좌상: x+y 최소, 우하: x+y 최대, 우상: y-x 최소, 좌하: y-x 최대
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )
