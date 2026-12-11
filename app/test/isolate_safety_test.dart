// 화면 코드에서 사진 처리를 백그라운드 Isolate 로 보낼 때 State 까지 끌려가지 않는지 검증한다.
//
// 배경: 위젯 State 메서드 안에서 Isolate.run(() => ...) 를 직접 부르면, 같은 메서드의
// setState(() => ...) 클로저가 쓰는 this(State)까지 보내려다
// "Illegal argument in isolate message: object is unsendable" 로 실패한다.
// 그래서 화면은 scanner.dart 의 *InBackground 최상위 함수만 쓴다.
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/pipeline/enhance.dart';
import 'package:nemonemo/pipeline/quad.dart';
import 'package:nemonemo/pipeline/scanner.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

/// 실제 화면 State 를 흉내 낸다: 다른 Isolate 로 보낼 수 없는 객체를 들고 있고,
/// this 를 쓰는 setState 클로저와 백그라운드 호출이 같은 메서드 안에 있다.
class _FakeScreenState {
  final unsendable = ReceivePort(); // CameraController, 위젯 트리 등을 대신함
  bool busy = false;

  void setState(void Function() fn) => fn();

  Future<CaptureResult?> capture(Uint8List jpeg, Quad? preview) async {
    setState(() => busy = true);
    try {
      return await processCaptureInBackground(jpeg, preview, previewAspect: 1.0);
    } finally {
      setState(() => busy = false);
    }
  }

  Future<Uint8List> render(Uint8List warped, ScanMode mode) async {
    setState(() => busy = true);
    try {
      return await renderResultInBackground(warped, mode);
    } finally {
      setState(() => busy = false);
    }
  }
}

void main() {
  final photo = File('../data/golden/synthetic_01.jpg');
  final skip = photo.existsSync() ? false : 'data/golden 없음';

  test('State 메서드 안에서 불러도 촬영 처리가 백그라운드에서 끝난다', () async {
    final state = _FakeScreenState();
    addTearDown(state.unsendable.close);
    final r = await state.capture(photo.readAsBytesSync(), null);
    expect(r, isNotNull);
    expect(r!.source, CornerSource.redetected);
    expect(state.busy, isFalse);
  }, skip: skip);

  test('State 메서드 안에서 불러도 결과 이미지 렌더링이 백그라운드에서 끝난다', () async {
    final state = _FakeScreenState();
    addTearDown(state.unsendable.close);
    final capture = await state.capture(photo.readAsBytesSync(), null);
    for (final mode in ScanMode.values) {
      final bytes = await state.render(capture!.warpedJpeg, mode);
      final img = cv.imdecode(bytes, cv.IMREAD_UNCHANGED);
      expect(img.isEmpty, isFalse, reason: mode.name);
      img.dispose();
    }
  }, skip: skip);

  test('화면 코드(lib/screens)는 Isolate.run 을 직접 부르지 않는다', () {
    final offenders = <String>[];
    for (final f in Directory('lib/screens').listSync(recursive: true).whereType<File>()) {
      if (!f.path.endsWith('.dart')) continue;
      final lines = f.readAsLinesSync();
      for (var i = 0; i < lines.length; i++) {
        final code = lines[i].split('//').first;
        if (code.contains('Isolate.run')) offenders.add('${f.path}:${i + 1}');
      }
    }
    expect(offenders, isEmpty, reason: 'scanner.dart 의 *InBackground 함수를 쓸 것');
  });
}
