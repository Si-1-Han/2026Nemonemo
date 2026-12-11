import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:nemonemo/pipeline/detect.dart';
import 'package:nemonemo/pipeline/quad.dart';
import 'package:nemonemo/pipeline/tracker.dart';

void main() {
  const q = Quad([Pt(0.2, 0.1), Pt(0.8, 0.12), Pt(0.85, 0.9), Pt(0.15, 0.88)]);

  test('orderCorners 는 입력 순서와 관계없이 좌상-우상-우하-좌하로 정렬', () {
    final shuffled = Quad([q.br, q.tl, q.bl, q.tr]);
    expect(orderCorners(shuffled).maxDistance(q), 0);
  });

  test('orderCorners 는 45° 근처로 기울어도 꼭짓점이 겹치지 않고 시계 방향이다', () {
    for (final deg in [0, 15, 30, 40, 45, 50, 60, 89]) {
      final a = deg * math.pi / 180;
      final rect = [const Pt(-150, -200), const Pt(150, -200), const Pt(150, 200), const Pt(-150, 200)];
      final pts = [
        for (final p in rect)
          Pt(p.x * math.cos(a) - p.y * math.sin(a) + 400, p.x * math.sin(a) + p.y * math.cos(a) + 400),
      ];
      for (final perm in [
        [0, 1, 2, 3],
        [2, 0, 3, 1],
        [3, 2, 1, 0],
      ]) {
        final out = orderCorners(Quad([for (final i in perm) pts[i]])).pts;
        for (var i = 0; i < 4; i++) {
          for (var j = i + 1; j < 4; j++) {
            expect((out[i] - out[j]).length, greaterThan(1), reason: '$deg°: $i, $j 겹침');
          }
        }
        var area2 = 0.0; // 신발끈 공식: 시계 방향(이미지 좌표)이면 양수
        for (var i = 0; i < 4; i++) {
          final p = out[i], n = out[(i + 1) % 4];
          area2 += p.x * n.y - n.x * p.y;
        }
        expect(area2, greaterThan(0), reason: '$deg°');
        final s0 = out[0].x + out[0].y;
        expect(out.every((p) => p.x + p.y >= s0), isTrue, reason: '$deg°: 좌상이 맨 앞이 아님');
      }
    }
  });

  test('정지한 사각형이 이어지면 안정 상태가 된다', () {
    final t = CornerTracker(stableFrames: 5);
    var stable = false;
    for (var i = 0; i < 10; i++) {
      (_, stable) = t.update(q);
    }
    expect(stable, isTrue);
    expect(t.stability, 1.0);
  });

  test('검출이 잠깐 끊겨도 이전 결과를 유지하고, 오래 끊기면 지운다', () {
    final t = CornerTracker(maxMissed: 2);
    t.update(q);
    expect(t.update(null).$1, isNotNull);
    t.update(null);
    expect(t.update(null).$1, isNull);
  });

  test('크게 움직이면 안정 카운트가 초기화된다', () {
    final t = CornerTracker(stableFrames: 3);
    for (var i = 0; i < 5; i++) {
      t.update(q);
    }
    final moved = q.scale(1.2);
    final (_, stable) = t.update(moved);
    expect(stable, isFalse);
  });
}
