// 촬영 처리(processCapture) 검증: 다시 검출한 좌표 검증(③) + 프리뷰→사진 좌표 보정(④)
//
// 실행: app 폴더에서 `flutter test test/capture_test.dart` (PC용 OpenCV 사용)
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/pipeline/quad.dart';
import 'package:nemonemo/pipeline/scanner.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

void main() {
  group('mapPreviewToPhoto', () {
    const q = Quad([Pt(0, 0), Pt(1, 0), Pt(1, 1), Pt(0, 1)]);

    test('비율이 같거나 모르면 사진 크기만 곱한다', () {
      for (final aspect in [null, 300 / 400]) {
        final m = mapPreviewToPhoto(q, 300, 400, previewAspect: aspect);
        expect(m.maxDistance(const Quad([Pt(0, 0), Pt(300, 0), Pt(300, 400), Pt(0, 400)])), lessThan(1e-9));
      }
    });

    test('프리뷰가 더 좁으면(9:16 vs 3:4) 사진의 가운데 세로 띠에 해당한다', () {
      final m = mapPreviewToPhoto(q, 300, 400, previewAspect: 9 / 16);
      // 프리뷰 폭 = 사진 폭의 (9/16)/(3/4) = 75% → x 37.5 ~ 262.5
      expect(m.maxDistance(const Quad([Pt(37.5, 0), Pt(262.5, 0), Pt(262.5, 400), Pt(37.5, 400)])), lessThan(1e-9));
    });

    test('프리뷰가 더 납작하면(16:9 vs 4:3) 사진의 가운데 가로 띠에 해당한다', () {
      final m = mapPreviewToPhoto(q, 400, 300, previewAspect: 16 / 9);
      // 프리뷰 높이 = 사진 높이의 (4/3)/(16/9) = 75% → y 37.5 ~ 262.5
      expect(m.maxDistance(const Quad([Pt(0, 37.5), Pt(400, 37.5), Pt(400, 262.5), Pt(0, 262.5)])), lessThan(1e-9));
    });
  });

  group('chooseCaptureCorners', () {
    const a = Quad([Pt(100, 100), Pt(900, 100), Pt(900, 700), Pt(100, 700)]);
    final near = Quad([for (final p in a.pts) p + const Pt(30, -20)]); // 3% 이내
    final far = Quad([for (final p in a.pts) p * 0.5]); // 꼭짓점이 최대 450px(45%) 차이

    test('프리뷰와 가까우면 다시 검출한 좌표를 쓴다', () {
      final (c, s) = chooseCaptureCorners(near, a, 1000, 1000);
      expect(s, CornerSource.redetected);
      expect(identical(c, near), isTrue);
    });

    test('프리뷰와 너무 다르면 프리뷰 좌표를 쓴다', () {
      final (c, s) = chooseCaptureCorners(far, a, 1000, 1000);
      expect(s, CornerSource.previewMismatch);
      expect(identical(c, a), isTrue);
    });

    test('다시 검출에 실패하면 프리뷰 좌표, 프리뷰가 없으면 다시 검출한 좌표를 쓴다', () {
      expect(chooseCaptureCorners(null, a, 1000, 1000), (a, CornerSource.previewNotFound));
      expect(chooseCaptureCorners(a, null, 1000, 1000), (a, CornerSource.redetected));
      expect(chooseCaptureCorners(null, null, 1000, 1000), (null, CornerSource.previewNotFound));
    });
  });

  group('processCapture (골든 이미지)', () {
    final dir = Directory('../data/golden');
    final specFile = File('${dir.path}/golden.json');
    final skip = specFile.existsSync() ? false : 'data/golden 없음';

    late Map<String, dynamic> c0;
    late Quad truth;
    late Uint8List bytes;
    late int w, h;
    double tol = 0;

    setUp(() {
      if (!specFile.existsSync()) return;
      final spec = jsonDecode(specFile.readAsStringSync()) as Map<String, dynamic>;
      tol = (spec['tolerance_px'] as num).toDouble();
      c0 = (spec['cases'] as List).first as Map<String, dynamic>;
      truth = Quad.fromList([for (final p in c0['corners'] as List) ...(p as List).cast<num>()]);
      final file = File('${dir.path}/${c0['image']}');
      bytes = file.readAsBytesSync();
      final img = cv.imread(file.path);
      w = img.cols;
      h = img.rows;
      img.dispose();
    });

    test('프리뷰가 정답 근처면 다시 검출한 좌표를 쓴다', () {
      final preview = truth.normalized(w, h);
      final r = processCapture(bytes, preview)!;
      expect(r.source, CornerSource.redetected);
      expect(r.corners.maxDistance(truth), lessThan(tol));
    }, skip: skip);

    test('프리뷰가 엉뚱한 곳이면 프리뷰 좌표를 쓰고 그렇다고 알려 준다', () {
      const preview = Quad([Pt(0.05, 0.05), Pt(0.3, 0.05), Pt(0.3, 0.3), Pt(0.05, 0.3)]);
      final r = processCapture(bytes, preview)!;
      expect(r.source, CornerSource.previewMismatch);
      expect(r.corners.maxDistance(preview.scale(w.toDouble(), h.toDouble())), lessThan(1e-6));
    }, skip: skip);

    test('프리뷰 비율이 사진과 달라도(가운데를 자른 정사각형 프리뷰) 같은 문서로 인정한다', () {
      // 프리뷰 = 사진 가운데의 h x h 정사각형. 프리뷰 기준 정규화 좌표를 만든다.
      final offset = (w - h) / 2;
      final preview = Quad([for (final p in truth.pts) Pt((p.x - offset) / h, p.y / h)]);
      final r = processCapture(bytes, preview, previewAspect: 1.0)!;
      expect(r.source, CornerSource.redetected);
      expect(r.corners.maxDistance(truth), lessThan(tol));
      // 보정된 프리뷰 좌표도 정답과 같은 위치를 가리킨다
      expect(mapPreviewToPhoto(preview, w, h, previewAspect: 1.0).maxDistance(truth), lessThan(1e-6));
    }, skip: skip);

    test('사진에 문서가 없으면 프리뷰 좌표로 보정한다', () {
      final blank = cv.Mat.zeros(h, w, cv.MatType.CV_8UC3);
      final jpeg = encodeJpeg(blank);
      blank.dispose();
      final preview = truth.normalized(w, h);
      final r = processCapture(jpeg, preview)!;
      expect(r.source, CornerSource.previewNotFound);
      expect(r.corners.maxDistance(truth), lessThan(1e-6));
    }, skip: skip);
  });
}
