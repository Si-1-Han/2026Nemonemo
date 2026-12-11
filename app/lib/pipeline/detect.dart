// 3~4단계: 문서 영역 검출 + 꼭짓점 정렬 (담당: 신승준)
// Python 레퍼런스: python/scanner/detect.py — 동작과 파라미터를 맞출 것.
import 'dart:math' as math;

import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'quad.dart';

const double kMinAreaRatio = 0.10;
const double kApproxEps = 0.02;
const int kTopK = 5;

/// 엣지 맵에서 꼭짓점 4개인 볼록 다각형을 찾는다. (정렬 전, 처리 이미지 좌표계)
Quad? findDocument(cv.Mat edges) {
  final minArea = kMinAreaRatio * edges.rows * edges.cols;
  final (contours, hierarchy) = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  hierarchy.dispose();

  final byArea = <(double, cv.VecPoint)>[
    for (final c in contours) (cv.contourArea(c), c),
  ]..sort((a, b) => b.$1.compareTo(a.$1));

  Quad? found;
  for (final (area, c) in byArea.take(kTopK)) {
    if (area < minArea) break;
    final peri = cv.arcLength(c, true);
    final approx = cv.approxPolyDP(c, kApproxEps * peri, true);
    if (approx.length == 4 && cv.isContourConvex(approx)) {
      found = Quad([for (final p in approx) Pt(p.x.toDouble(), p.y.toDouble())]);
      approx.dispose();
      break;
    }
    approx.dispose();
  }
  contours.dispose();

  // TODO(신승준): 4각형이 안 나올 때 convexHull / minAreaRect 대안
  return found;
}

/// 좌상, 우상, 우하, 좌하 순서로 정렬
///
/// 1) 무게중심 기준 각도(atan2)로 정렬해 시계 방향 순서를 만든다 (이미지 좌표는 y 가 아래로 증가).
/// 2) x+y 가 가장 작은 점(좌상)이 맨 앞에 오도록 돌린다.
/// 예전의 합·차 방식은 45° 근처에서 같은 점을 두 번 골랐다. 각도 정렬은 항상 서로 다른 네 점을 준다.
Quad orderCorners(Quad q) {
  final cx = q.pts.fold(0.0, (s, p) => s + p.x) / 4;
  final cy = q.pts.fold(0.0, (s, p) => s + p.y) / 4;
  final byAngle = [
    for (final p in q.pts) (math.atan2(p.y - cy, p.x - cx), p),
  ]..sort((a, b) => a.$1.compareTo(b.$1));
  final pts = [for (final (_, p) in byAngle) p];

  var start = 0;
  for (var i = 1; i < 4; i++) {
    if (pts[i].x + pts[i].y < pts[start].x + pts[start].y) start = i;
  }
  return Quad([for (var i = 0; i < 4; i++) pts[(start + i) % 4]]);
}
