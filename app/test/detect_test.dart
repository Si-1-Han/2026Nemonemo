// 문서 검출 '긴 변 4개로 복원' 테스트 (담당: 신승준)
// Python: python/tests/test_detect.py 와 같은 상황
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/pipeline/detect.dart';
import 'package:nemonemo/pipeline/edges.dart';
import 'package:nemonemo/pipeline/quad.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

cv.VecPoint contourOf(List<List<int>> pts) => cv.VecPoint.fromList([for (final p in pts) cv.Point(p[0], p[1])]);

void main() {
  test('한 변이 파이고 모서리 하나가 잘린 윤곽선에서 원래 네 꼭짓점을 복원한다', () {
    final contour = contourOf([
      [100, 100], [300, 100], [300, 150], [360, 150], [360, 100], [500, 100], // 위 변이 파임
      [500, 380], [480, 400], // 우하단이 잘림
      [100, 400],
    ]);
    final q = quadFromSides(contour, 600, 500);
    contour.dispose();
    expect(q, isNotNull);
    final ordered = orderCorners(Quad(q!));
    final expected = Quad(const [Pt(100, 100), Pt(500, 100), Pt(500, 400), Pt(100, 400)]);
    expect(ordered.maxDistance(expected), lessThan(0.5));
  });

  test('원은 4각형으로 복원하지 않는다', () {
    final contour = contourOf([
      for (var i = 0; i < 120; i++)
        [(300 + 150 * math.cos(i * math.pi / 60)).round(), (250 + 150 * math.sin(i * math.pi / 60)).round()],
    ]);
    expect(quadFromSides(contour, 600, 500), isNull);
    contour.dispose();
  });

  test('L자 모양은 둘레가 비어 있어 버린다', () {
    final contour = contourOf([
      [100, 100], [250, 100], [250, 250], [400, 250], [400, 400], [100, 400],
    ]);
    expect(quadFromSides(contour, 600, 500), isNull);
    contour.dispose();
  });

  test('안쪽이 바깥보다 어두운 사각형(글자 단락 등)은 밝기 검사로 버린다', () {
    final gray = cv.Mat.fromScalar(800, 600, cv.MatType.CV_8UC1, cv.Scalar.all(235));
    cv.rectangle(gray, cv.Rect(150, 200, 300, 400), cv.Scalar.all(90), thickness: -1);
    final edges = detectEdges(gray);
    expect(findDocument(edges), isNotNull); // 밝기를 안 보면 잡힌다
    expect(findDocument(edges, gray: gray), isNull); // 밝기를 보면 버린다
    edges.dispose();
    gray.dispose();
  });

  test('밝은 문서는 밝기 검사를 통과한다', () {
    final gray = cv.Mat.fromScalar(800, 600, cv.MatType.CV_8UC1, cv.Scalar.all(60));
    cv.rectangle(gray, cv.Rect(150, 200, 300, 400), cv.Scalar.all(230), thickness: -1);
    final edges = detectEdges(gray);
    final q = findDocument(edges, gray: gray);
    expect(q, isNotNull);
    final expected = Quad(const [Pt(150, 200), Pt(449, 200), Pt(449, 599), Pt(150, 599)]);
    expect(orderCorners(q!).maxDistance(expected), lessThan(6));
    edges.dispose();
    gray.dispose();
  });
}
