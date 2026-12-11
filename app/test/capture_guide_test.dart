import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nemonemo/widgets/capture_guide.dart';

const _size = Size(360, 640);

Widget _wrap(Widget child) => MaterialApp(
      home: Scaffold(
        body: Align(
          alignment: Alignment.topLeft,
          child: SizedBox(width: _size.width, height: _size.height, child: child),
        ),
      ),
    );

Finder get _frame => find.byWidgetPredicate((w) => w is CustomPaint && w.painter is GuideFramePainter);

void main() {
  testWidgets('문서를 못 찾았으면 가이드 사각형과 안내 문구가 보인다', (tester) async {
    await tester.pumpWidget(_wrap(const CaptureGuide(detected: false)));
    expect(_frame, findsOneWidget);
    expect(find.text(kGuideHint), findsOneWidget);
  });

  testWidgets('안내 문구는 가이드 사각형 바로 위에 놓인다', (tester) async {
    for (final aspect in [kA4Portrait, 1 / kA4Portrait]) {
      await tester.pumpWidget(_wrap(CaptureGuide(detected: false, paperAspect: aspect)));
      // 테스트 화면 크기에 따라 위젯 크기가 줄 수 있으므로 실제 그려진 크기 기준으로 계산
      final area = tester.getRect(find.byType(CaptureGuide));
      final rect = guideRect(area.size, aspect).shift(area.topLeft);
      final hint = tester.getRect(find.ancestor(of: find.text(kGuideHint), matching: find.byType(DecoratedBox)).first);
      expect(hint.bottom, closeTo(rect.top - kGuideHintGap, 0.5), reason: '문구 아래쪽 = 사각형 위쪽 - 간격');
      expect(hint.top, greaterThanOrEqualTo(0), reason: '화면 밖으로 나가지 않는다');
      expect(hint.center.dx, closeTo(rect.center.dx, 0.5), reason: '가로 가운데 정렬');
    }
  });

  testWidgets('문서를 찾으면 가이드와 안내 문구를 모두 숨긴다', (tester) async {
    await tester.pumpWidget(_wrap(const CaptureGuide(detected: true)));
    expect(_frame, findsNothing);
    expect(find.text(kGuideHint), findsNothing);
  });

  test('가이드 사각형은 화면 가운데, 요청한 비율로, 화면 안에 들어간다', () {
    for (final aspect in [kA4Portrait, 1 / kA4Portrait]) {
      final r = guideRect(_size, aspect);
      expect(r.width / r.height, closeTo(aspect, 1e-9));
      expect(r.center.dx, closeTo(180, 1e-9));
      expect(r.center.dy, closeTo(320, 1e-9));
      expect(r.width, lessThanOrEqualTo(_size.width * 0.80 + 1e-9));
      expect(r.height, lessThanOrEqualTo(_size.height * 0.78 + 1e-9));
    }
  });
}
