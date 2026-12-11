// 촬영 가이드: 문서 위치 가이드라인 + 안내 문구 (담당: 전성재)
//
// 문서를 아직 못 찾았을 때 화면 가운데에 A4 비율 점선 가이드 사각형을 그리고,
// 그 바로 위에 "문서를 사각형 안에 맞춰 주세요" 안내를 띄운다.
// 문서를 찾으면 아무것도 그리지 않는다 (검출된 사각형이 대신 보인다).
import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

/// 문서를 못 찾았을 때 가이드 사각형 위에 보이는 안내
const String kGuideHint = '문서를 사각형 안에 맞춰 주세요';

/// 안내 문구와 가이드 사각형 위쪽 변 사이 간격(px)
const double kGuideHintGap = 8;

/// A4 세로 비율 (width / height)
const double kA4Portrait = 1 / 1.41421356237;

class CaptureGuide extends StatelessWidget {
  const CaptureGuide({super.key, required this.detected, this.paperAspect});

  /// 문서를 찾았는지. 찾았으면 가이드를 숨긴다 (검출된 사각형이 대신 보인다).
  final bool detected;

  /// 가이드 사각형의 width / height. null 이면 A4 세로.
  final double? paperAspect;

  @override
  Widget build(BuildContext context) {
    if (detected) return const SizedBox.shrink();
    final aspect = paperAspect ?? kA4Portrait;
    return LayoutBuilder(builder: (context, constraints) {
      final size = constraints.biggest;
      final rect = guideRect(size, aspect);
      return Stack(
        fit: StackFit.expand,
        children: [
          CustomPaint(painter: GuideFramePainter(aspect)),
          // 안내 문구의 아래쪽을 가이드 사각형 위쪽 변에 맞춘다 (문구 높이와 관계없이 바로 위에 붙는다)
          Positioned(
            left: 12,
            right: 12,
            bottom: size.height - rect.top + kGuideHintGap,
            child: const Center(child: _Pill(icon: Icons.crop_free, text: kGuideHint)),
          ),
        ],
      );
    });
  }
}

/// 화면 안에 들어가는 가장 큰 [aspect] 비율 사각형(가로 80%, 세로 78% 이내)을 가운데에 놓는다.
Rect guideRect(Size size, double aspect) {
  final maxW = size.width * 0.80, maxH = size.height * 0.78;
  final w = math.min(maxW, maxH * aspect);
  final h = w / aspect;
  return Rect.fromCenter(center: size.center(Offset.zero), width: w, height: h);
}

class GuideFramePainter extends CustomPainter {
  GuideFramePainter(this.aspect);
  final double aspect;

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    final rect = guideRect(size, aspect);
    final paint = Paint()
      ..color = Colors.white.withValues(alpha: 0.85)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2;

    // 점선 테두리
    final path = Path()..addRRect(RRect.fromRectAndRadius(rect, const Radius.circular(10)));
    for (final metric in path.computeMetrics()) {
      for (var d = 0.0; d < metric.length; d += 16) {
        canvas.drawPath(metric.extractPath(d, math.min(d + 9, metric.length)), paint);
      }
    }

    // 네 모서리를 굵은 꺾쇠로 강조
    final corner = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4
      ..strokeCap = StrokeCap.round;
    final len = math.min(rect.width, rect.height) * 0.12;
    for (final (p, dx, dy) in [
      (rect.topLeft, 1.0, 1.0),
      (rect.topRight, -1.0, 1.0),
      (rect.bottomRight, -1.0, -1.0),
      (rect.bottomLeft, 1.0, -1.0),
    ]) {
      canvas.drawLine(p, p + Offset(dx * len, 0), corner);
      canvas.drawLine(p, p + Offset(0, dy * len), corner);
    }
  }

  @override
  bool shouldRepaint(GuideFramePainter old) => old.aspect != aspect;
}

class _Pill extends StatelessWidget {
  const _Pill({required this.icon, required this.text});
  final IconData icon;
  final String text;

  @override
  Widget build(BuildContext context) => DecoratedBox(
        decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(20)),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon, color: Colors.white, size: 16),
              const SizedBox(width: 6),
              Flexible(
                child: Text(text, style: const TextStyle(color: Colors.white, fontSize: 13)),
              ),
            ],
          ),
        ),
      );
}
