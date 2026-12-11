// 보조 검출(findPaperBorder)과 촬영 시 검출 순서(detectForCapture) 검증
//
// Python 쪽 같은 장면: python/tests/test_pipeline.py
//   test_photo_corner_detection_ignores_background_frame, test_paper_border_finds_low_contrast_color_paper
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/pipeline/detect.dart';
import 'package:nemonemo/pipeline/quad.dart';
import 'package:nemonemo/pipeline/scanner.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

const _w = 620, _h = 700;

/// 배경색 [bg] 위에 [points] 모양 종이([paper] 색)를 그린 BGR 이미지
cv.Mat _scene(List<List<int>> points, cv.Scalar bg, cv.Scalar paper, {bool frame = false}) {
  final img = cv.Mat.fromScalar(_h, _w, cv.MatType.CV_8UC3, bg);
  if (frame) {
    // Python: cv2.rectangle(photo, (2, 2), (617, 697), (20, 20, 20), 5)
    cv.rectangle(img, cv.Rect(2, 2, 616, 696), cv.Scalar(20, 20, 20, 0), thickness: 5);
  }
  final poly = cv.VecVecPoint.fromList([
    [for (final p in points) cv.Point(p[0], p[1])],
  ]);
  cv.fillPoly(img, poly, paper);
  poly.dispose();
  return img;
}

Quad _truth(List<List<int>> points) =>
    orderCorners(Quad([for (final p in points) Pt(p[0].toDouble(), p[1].toDouble())]));

void main() {
  const rotated = [
    [290, 130],
    [515, 260],
    [330, 565],
    [105, 435],
  ];
  const wide = [
    [77, 240],
    [539, 220],
    [565, 452],
    [94, 473],
  ];

  group('findPaperBorder', () {
    for (final points in [rotated, wide]) {
      test('사진 테두리 틀이 있어도 종이를 찾는다 $points', () {
        final img = _scene(points, cv.Scalar(55, 85, 110, 0), cv.Scalar(190, 203, 208, 0), frame: true);
        addTearDown(img.dispose);
        final found = findPaperBorder(img);
        expect(found, isNotNull);
        expect(found!.maxDistance(_truth(points)), lessThan(10));
      });
    }

    test('밝기가 배경과 거의 같은 색 종이도 색 채널로 찾는다 (기본 검출은 실패)', () {
      // 배경 회색 128, 종이 그레이값 134 → 밝기만 보는 기본 검출로는 경계가 안 보인다
      final img = _scene(rotated, cv.Scalar(128, 128, 128, 0), cv.Scalar(60, 140, 150, 0));
      addTearDown(img.dispose);
      expect(detectFrame(img), isNull);
      final found = findPaperBorder(img);
      expect(found, isNotNull);
      expect(found!.maxDistance(_truth(rotated)), lessThan(10));
    });

    test('문서가 없으면 null', () {
      final img = cv.Mat.fromScalar(_h, _w, cv.MatType.CV_8UC3, cv.Scalar(80, 80, 80, 0));
      addTearDown(img.dispose);
      expect(findPaperBorder(img), isNull);
    });
  });

  group('detectForCapture (촬영 시 검출 순서)', () {
    test('기본 검출이 실패할 때만 보조 검출 결과를 쓴다', () {
      final img = _scene(rotated, cv.Scalar(128, 128, 128, 0), cv.Scalar(60, 140, 150, 0));
      addTearDown(img.dispose);
      final found = detectForCapture(img);
      expect(found, isNotNull);
      expect(found!.maxDistance(_truth(rotated)), lessThan(10));
    });

    final golden = File('../data/golden/golden.json');
    test('기본 검출이 성공하면 그 결과를 그대로 쓴다 (프리뷰와 같은 방법)', () {
      final spec = jsonDecode(golden.readAsStringSync()) as Map<String, dynamic>;
      for (final c in spec['cases'] as List) {
        final img = cv.imread('../data/golden/${c['image']}');
        final expected = detectFrame(img);
        final got = detectForCapture(img);
        img.dispose();
        expect(expected, isNotNull, reason: c['image'] as String);
        expect(got!.maxDistance(expected!), 0, reason: c['image'] as String);
      }
    }, skip: golden.existsSync() ? false : 'data/golden 없음');
  });
}
