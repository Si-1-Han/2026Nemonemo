// 파이프라인 통합 (담당: 전성재)
// Python 레퍼런스: python/scanner/pipeline.py
//
//  - detectFrame   : 라이브 루프. 1~4단계. 매 프레임 (저해상도)
//  - processCapture: 촬영 시. 고해상도 사진에서 다시 검출 → 5~6단계
import 'dart:isolate';
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'detect.dart';
import 'edges.dart';
import 'enhance.dart';
import 'preprocess.dart';
import 'quad.dart';
import 'warp.dart';

/// 1~4단계. 반환되는 꼭짓점은 입력 이미지(img) 좌표계.
Quad? detectFrame(cv.Mat img) {
  final (gray, ratio) = preprocess(img);
  final edges = detectEdges(gray);
  final found = findDocument(edges);
  gray.dispose();
  edges.dispose();
  if (found == null) return null;
  return orderCorners(found).scale(ratio);
}

/// 사진에서 다시 검출한 사각형이 프리뷰 사각형과 이만큼(0~1 정규화 좌표, 꼭짓점 최대 거리)보다
/// 멀면 다른 물체를 잡은 것으로 보고 프리뷰 좌표를 쓴다. 촬영 순간의 손떨림은 이보다 작다.
const double kRedetectMaxShift = 0.10;

/// 촬영 결과에 쓴 꼭짓점이 어디서 왔는지
enum CornerSource {
  /// 사진에서 다시 검출한 좌표 (프리뷰와 비슷하거나, 비교할 프리뷰가 없음)
  redetected,

  /// 사진에서 찾지 못해 프리뷰 좌표를 사용
  previewNotFound,

  /// 사진에서 찾았지만 프리뷰와 너무 달라 프리뷰 좌표를 사용
  previewMismatch,
}

class CaptureResult {
  const CaptureResult({required this.warpedJpeg, required this.corners, required this.source});

  /// 원근 변환까지 끝난 컬러 이미지(JPEG). 모드를 바꿀 때마다 여기서 다시 enhance 한다.
  /// (cv.Mat 은 Isolate 사이에 보낼 수 없어서 바이트로 주고받는다)
  final Uint8List warpedJpeg;
  final Quad corners;
  final CornerSource source;

  /// 고해상도 사진에서 다시 검출한 좌표를 썼는지 (false 면 프리뷰 좌표를 사용)
  bool get redetected => source == CornerSource.redetected;
}

/// 프리뷰 프레임 기준 0~1 좌표를 사진 픽셀 좌표로 옮긴다.
///
/// 프리뷰 스트림과 사진의 가로세로 비율이 다르면, 둘 다 같은 센서의 가운데를 잘라 쓰므로
/// 프리뷰는 사진의 가운데 영역에 해당한다. [previewAspect] = 프리뷰 width / height (똑바로 세운 기준).
/// null 이거나 비율이 같으면 단순히 사진 크기를 곱한다.
Quad mapPreviewToPhoto(Quad normalized, int photoWidth, int photoHeight, {double? previewAspect}) {
  final photoAspect = photoWidth / photoHeight;
  var fx = 1.0, fy = 1.0; // 사진에서 프리뷰가 차지하는 비율
  if (previewAspect != null && previewAspect.isFinite && previewAspect > 0) {
    if (previewAspect < photoAspect) {
      fx = previewAspect / photoAspect; // 프리뷰가 더 좁다 → 좌우가 잘림
    } else {
      fy = photoAspect / previewAspect; // 프리뷰가 더 납작하다 → 위아래가 잘림
    }
  }
  return Quad([
    for (final p in normalized.pts)
      Pt(((p.x - 0.5) * fx + 0.5) * photoWidth, ((p.y - 0.5) * fy + 0.5) * photoHeight),
  ]);
}

/// 다시 검출한 좌표와 프리뷰 좌표(둘 다 사진 픽셀 좌표) 중 무엇을 쓸지 고른다.
(Quad?, CornerSource) chooseCaptureCorners(
  Quad? detected,
  Quad? preview,
  int photoWidth,
  int photoHeight, {
  double maxShift = kRedetectMaxShift,
}) {
  if (detected == null) return (preview, CornerSource.previewNotFound);
  if (preview == null) return (detected, CornerSource.redetected);
  final shift = detected
      .normalized(photoWidth, photoHeight)
      .maxDistance(preview.normalized(photoWidth, photoHeight));
  return shift <= maxShift ? (detected, CornerSource.redetected) : (preview, CornerSource.previewMismatch);
}

/// 촬영한 사진(BGR)에서 문서 꼭짓점을 찾는다. 반환 좌표는 사진 픽셀 좌표계.
///
/// 1) 프리뷰와 같은 기본 검출([detectFrame])을 먼저 쓴다. 화면에서 본 사각형과 같은 방법이라
///    결과가 일관되고, 지금 잘 되는 장면은 그대로 유지된다.
/// 2) 기본 검출이 실패할 때만 회전·저대비에 강한 보조 검출([findPaperBorder])을 쓴다.
///    (보조 검출을 먼저 쓰면 잘 찾던 장면에서도 책·노트 같은 다른 사각형을 고를 수 있다)
Quad? detectForCapture(cv.Mat img) => detectFrame(img) ?? findPaperBorder(img);

/// 촬영한 JPEG 바이트를 처리한다. Isolate 안에서 호출할 것.
///
/// [previewCorners]: 프리뷰에서 추적하던 꼭짓점 (프리뷰 프레임 기준 0~1 정규화).
///   다시 검출한 결과를 검증하고, 검출 실패·불일치 시 대신 쓴다.
/// [previewAspect]: 프리뷰 프레임의 width / height (똑바로 세운 기준). 사진과 비율이 다를 때 좌표 보정용.
CaptureResult? processCapture(
  Uint8List jpeg,
  Quad? previewCorners, {
  double? aspectRatio,
  double? previewAspect,
}) {
  // imdecode 는 EXIF 회전 정보를 반영해 똑바로 세운 이미지를 준다.
  final img = cv.imdecode(jpeg, cv.IMREAD_COLOR);
  if (img.isEmpty) {
    img.dispose();
    return null;
  }

  final preview = previewCorners == null
      ? null
      : mapPreviewToPhoto(previewCorners, img.cols, img.rows, previewAspect: previewAspect);
  final (corners, source) = chooseCaptureCorners(detectForCapture(img), preview, img.cols, img.rows);
  if (corners == null) {
    img.dispose();
    return null;
  }

  final warped = warpDocument(img, corners, aspectRatio: aspectRatio);
  img.dispose();
  final bytes = encodeJpeg(warped, quality: 95);
  warped.dispose();
  return CaptureResult(warpedJpeg: bytes, corners: corners, source: source);
}

/// 결과 이미지를 JPEG 바이트로 인코딩
Uint8List encodeJpeg(cv.Mat img, {int quality = 92}) {
  final params = cv.VecI32.fromList([cv.IMWRITE_JPEG_QUALITY, quality]);
  final (ok, bytes) = cv.imencode('.jpg', img, params: params);
  params.dispose();
  if (!ok) throw StateError('JPEG 인코딩 실패');
  return bytes;
}

/// 원근 변환된 이미지에 모드를 적용해 JPEG 로 돌려준다. Isolate 안에서 호출할 것.
Uint8List renderResult(Uint8List warpedJpeg, ScanMode mode) {
  final warped = cv.imdecode(warpedJpeg, cv.IMREAD_COLOR);
  final out = enhance(warped, mode);
  final bytes = encodeJpeg(out);
  warped.dispose();
  out.dispose();
  return bytes;
}

// ---------------------------------------------------------------------------
// 화면(State)에서 부르는 백그라운드 실행 함수
//
// Isolate.run 클로저를 위젯 State 메서드 안에서 만들면, 같은 메서드의 다른 클로저
// (예: setState(() => ...))가 쓰는 this(State)까지 함께 다른 Isolate 로 보내려 한다.
// State 에는 카메라 컨트롤러·위젯 트리처럼 보낼 수 없는 객체가 있어
// "Illegal argument in isolate message: object is unsendable" 오류가 난다.
// 그래서 클로저는 반드시 이 최상위 함수들 안에서 만든다 (매개변수만 붙잡는다).
// ---------------------------------------------------------------------------

/// [processCapture] 를 별도 Isolate 에서 실행한다. 화면 코드는 Isolate.run 대신 이것을 쓸 것.
Future<CaptureResult?> processCaptureInBackground(
  Uint8List jpeg,
  Quad? previewCorners, {
  double? aspectRatio,
  double? previewAspect,
}) =>
    Isolate.run(
      () => processCapture(jpeg, previewCorners, aspectRatio: aspectRatio, previewAspect: previewAspect),
      debugName: 'process-capture',
    );

/// [renderResult] 를 별도 Isolate 에서 실행한다. 화면 코드는 Isolate.run 대신 이것을 쓸 것.
Future<Uint8List> renderResultInBackground(Uint8List warpedJpeg, ScanMode mode) =>
    Isolate.run(() => renderResult(warpedJpeg, mode), debugName: 'render-result');
