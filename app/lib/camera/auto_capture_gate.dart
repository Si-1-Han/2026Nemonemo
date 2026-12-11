// 자동 촬영 재무장 조건 (담당: 전성재)
//
// 촬영 직후 같은 문서를 곧바로 다시 찍지 않도록, 아래 두 조건을 모두 만족해야 자동 촬영을 다시 허용한다.
//  1) 촬영 후 [cooldown] 이 지났다.
//  2) 촬영 후 문서가 [clearFrames] 프레임 연속으로 검출되지 않았다 (화면에서 치웠다).
// 1) 만 있으면 시간이 지나 같은 문서가 다시 찍히고, 2) 만 있으면 검출이 잠깐 끊겼다 돌아올 때 바로 다시 찍힌다.
// 수동 촬영 버튼은 이 조건과 관계없이 항상 동작한다.

class AutoCaptureGate {
  AutoCaptureGate({
    this.cooldown = const Duration(seconds: 2),
    this.clearFrames = 5,
    DateTime Function()? now,
  }) : _now = now ?? DateTime.now;

  final Duration cooldown;
  final int clearFrames;
  final DateTime Function() _now;

  DateTime? _blockedUntil;
  bool _waitForClear = false;
  int _absentFrames = 0;

  /// 촬영(자동·수동, 성공·실패 모두)이 끝나고 라이브 루프로 돌아갈 때 호출한다.
  void onCaptured() {
    _blockedUntil = _now().add(cooldown);
    _waitForClear = true;
    _absentFrames = 0;
  }

  /// 문서를 치우기를 기다리는 중인지 (UI 안내용)
  bool get waitingForClear => _waitForClear;

  /// 지금 자동 촬영이 허용되는 상태인지
  bool get armed {
    final until = _blockedUntil;
    return !_waitForClear && (until == null || !_now().isBefore(until));
  }

  /// 프레임마다 호출한다. [detected]: 이번 프레임의 검출 성공 여부, [stable]: 트래커의 안정 여부.
  /// 반환: 지금 자동 촬영해야 하는지
  bool update({required bool detected, required bool stable}) {
    if (detected) {
      _absentFrames = 0;
    } else if (++_absentFrames >= clearFrames) {
      _waitForClear = false;
    }
    return stable && armed;
  }
}
