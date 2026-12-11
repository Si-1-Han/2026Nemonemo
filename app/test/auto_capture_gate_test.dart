import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/camera/auto_capture_gate.dart';

void main() {
  late DateTime now;
  AutoCaptureGate makeGate() =>
      AutoCaptureGate(cooldown: const Duration(seconds: 2), clearFrames: 5, now: () => now);

  setUp(() => now = DateTime(2026, 1, 1));

  test('촬영 전에는 안정되면 바로 자동 촬영한다', () {
    final g = makeGate();
    expect(g.update(detected: true, stable: false), isFalse);
    expect(g.update(detected: true, stable: true), isTrue);
  });

  test('촬영 후 문서가 그대로 있으면 시간이 지나도 다시 찍지 않는다', () {
    final g = makeGate()..onCaptured();
    now = now.add(const Duration(seconds: 10));
    expect(g.waitingForClear, isTrue);
    expect(g.update(detected: true, stable: true), isFalse);
  });

  test('문서를 치웠다가 다시 비추고, 대기 시간이 지나면 다시 찍는다', () {
    final g = makeGate()..onCaptured();
    for (var i = 0; i < 5; i++) {
      g.update(detected: false, stable: false);
    }
    expect(g.waitingForClear, isFalse);
    now = now.add(const Duration(seconds: 2));
    expect(g.update(detected: true, stable: true), isTrue);
  });

  test('문서를 치웠어도 대기 시간 안이면 찍지 않는다', () {
    final g = makeGate()..onCaptured();
    for (var i = 0; i < 5; i++) {
      g.update(detected: false, stable: false);
    }
    now = now.add(const Duration(milliseconds: 1999));
    expect(g.update(detected: true, stable: true), isFalse);
  });

  test('검출이 잠깐(clearFrames 미만) 끊긴 것은 치운 것으로 보지 않는다', () {
    final g = makeGate()..onCaptured();
    for (var i = 0; i < 4; i++) {
      g.update(detected: false, stable: false);
    }
    g.update(detected: true, stable: false);
    g.update(detected: false, stable: false);
    now = now.add(const Duration(seconds: 10));
    expect(g.waitingForClear, isTrue);
    expect(g.update(detected: true, stable: true), isFalse);
  });

  test('다시 촬영하면 조건이 처음부터 다시 걸린다', () {
    final g = makeGate()..onCaptured();
    for (var i = 0; i < 5; i++) {
      g.update(detected: false, stable: false);
    }
    now = now.add(const Duration(seconds: 3));
    expect(g.update(detected: true, stable: true), isTrue);
    g.onCaptured();
    expect(g.update(detected: true, stable: true), isFalse);
  });
}
