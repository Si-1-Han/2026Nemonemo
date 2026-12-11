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

  return found;
}

/// 촬영한 컬러 사진에서 회전 방향과 관계없이 종이의 네 꼭짓점을 찾는다.
Quad? findPaperBorder(cv.Mat image) {
  final scale = math.min(1.0, 600 / math.max(image.cols, image.rows));
  final w = (image.cols * scale).round();
  final h = (image.rows * scale).round();
  if (math.min(w, h) < 8) return null;

  final small = cv.resize(image, (w, h), interpolation: cv.INTER_AREA);
  final gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY);
  final lab = cv.cvtColor(small, cv.COLOR_BGR2Lab);
  final labB = cv.extractChannel(lab, 2);
  final red = cv.extractChannel(small, 2);
  final kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5));
  small.dispose();
  lab.dispose();

  final padding = 0.015 * math.min(w, h);
  Quad? best;
  var bestScore = 0.0;
  try {
    for (final (channel, thresholds) in [
      (gray, [(25.0, 70.0), (45.0, 120.0)]),
      (labB, [(12.0, 36.0)]),
      (red, [(45.0, 120.0)]),
    ]) {
      final blurred = cv.gaussianBlur(channel, (5, 5), 0);
      try {
        for (final (low, high) in thresholds) {
          final edges = cv.canny(blurred, low, high);
          final closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel);
          edges.dispose();
          final (contours, hierarchy) =
              cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
          hierarchy.dispose();
          closed.dispose();
          try {
            final byArea = [
              for (final contour in contours) (cv.contourArea(contour), contour),
            ]..sort((a, b) => b.$1.compareTo(a.$1));
            for (final (area, contour) in byArea.take(12)) {
              if (area < kMinAreaRatio * w * h || area > 0.88 * w * h) continue;
              final hullMat = cv.convexHull(contour);
              final hull = cv.VecPoint.fromMat(hullMat);
              hullMat.dispose();
              try {
                final solidity = area / cv.contourArea(hull);
                if (solidity < 0.80) continue;
                final quad = cv.approxPolyDP(hull, kApproxEps * cv.arcLength(hull, true), true);
                try {
                  if (quad.length != 4 || !cv.isContourConvex(quad)) continue;
                  final points = [for (final p in quad) Pt(p.x.toDouble(), p.y.toDouble())];
                  final edgeCount = points.where((p) =>
                      p.x < padding || p.y < padding ||
                      p.x > w - 1 - padding || p.y > h - 1 - padding).length;
                  if (edgeCount >= 3) continue;
                  final score = area * solidity * (1 - 0.12 * edgeCount);
                  if (score > bestScore) {
                    best = Quad(points);
                    bestScore = score;
                  }
                } finally {
                  quad.dispose();
                }
              } finally {
                hull.dispose();
              }
            }
          } finally {
            contours.dispose();
          }
        }
      } finally {
        blurred.dispose();
      }
    }
  } finally {
    gray.dispose();
    labB.dispose();
    red.dispose();
    kernel.dispose();
  }
  return best == null ? null : orderCorners(best).scale(image.cols / w, image.rows / h);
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
