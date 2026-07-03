"""또래(peer) 보정 기회 점수 — '여기 진입할 만한가'를 신호등 등급으로.

절대 잔차(예측−실제)만으로는 서울 +2와 경북 +2가 같아 보이는 함정이 있다.
그래서 ① 모델 공급부족(예측−실제)과 ② 또래(유사 상권) 대비 공급부족을 절반씩
섞어 '또래 보정 공급부족도(gap)'를 만들고, 여기에 시장규모·예측 확신도를 곱해
0~100 점수와 🟢/🟡/🔴 등급을 낸다. 모든 신호는 reasons에 투명하게 노출.
"""
from __future__ import annotations


def score_opportunity(predicted, actual, peer_avg=None, market_pop=0.0,
                      pred_spread=None, ood_km=0.0):
    """
    predicted   : 모델이 추정한 수요(빨래방 수)
    actual      : 현재 반경 내 실제 빨래방 수
    peer_avg    : 유사 상권 동들의 실제 빨래방 평균 (없으면 모델 잔차만 사용)
    market_pop  : 시장 규모 — 행정동 총인구 (없으면 0)
    pred_spread : 앙상블 5개 모델 예측의 표준편차 (작을수록 확신↑)
    ood_km      : 학습셋 최근접 거리(km) — 크면 학습 범위 밖이라 신뢰↓
    """
    predicted = float(predicted)
    actual    = float(actual)
    market_pop = float(market_pop or 0.0)

    model_under = predicted - actual                       # 모델 기준 공급부족
    if peer_avg is None:
        peer_under = model_under
    else:
        peer_under = float(peer_avg) - actual              # 또래 대비 공급부족
    gap = 0.5 * model_under + 0.5 * peer_under              # 또래 보정 공급부족도

    # 예측 확신도 0.3~1.0
    conf = 1.0
    if pred_spread is not None:
        conf *= max(0.3, 1.0 - float(pred_spread) / (abs(predicted) + 2.0))
    if ood_km and ood_km > 10:
        conf *= 0.5
    conf = max(0.0, min(1.0, conf))

    # 시장규모 가중 0~1 (동 인구 15,000명에서 포화)
    market_factor = min(1.0, market_pop / 15000.0) if market_pop > 0 else 0.0
    # 공급부족 가중 0~1 (또래 보정 +4개 이상이면 만점)
    gap_factor = max(0.0, min(1.0, gap / 4.0))

    score = round(100 * gap_factor * market_factor * conf)

    # 신호등 등급
    if gap <= 0.5 or market_pop < 5000:
        grade, label, emoji = "red", "지금은 들어가기 어려워요", "🔴"
    elif gap >= 2.0 and market_pop >= 15000 and conf >= 0.6:
        grade, label, emoji = "green", "들어갈 만한 좋은 자리예요", "🟢"
    else:
        grade, label, emoji = "yellow", "가능성 있는 자리예요", "🟡"

    reasons = [
        f"AI가 본 적정 미술학원 수 {predicted:.0f}개 · 지금 실제 {actual:.0f}개",
    ]
    if peer_avg is not None:
        reasons.append(
            f"비슷한 동네들은 평균 {float(peer_avg):.1f}개인데, 여기는 {actual:.0f}개예요"
        )
    reasons.append(
        "→ 비슷한 동네보다 미술학원이 적어 들어갈 틈이 있어요" if gap >= 2.0
        else "→ 비슷한 동네보다 미술학원이 많아 경쟁이 셀 수 있어요" if gap <= 0.5
        else "→ 비슷한 동네와 미술학원 수가 엇비슷해요")
    reasons.append(f"동네 인구 {int(market_pop):,}명 (시장 크기)")
    reasons.append(f"예측 신뢰도 {conf:.0%}"
                   + (f" — 학습 지역 밖이라 참고만 하세요" if ood_km and ood_km > 10 else ""))

    return {
        "score": int(score),
        "grade": grade,
        "label": label,
        "emoji": emoji,
        "gap": round(gap, 2),
        "peer_avg": round(float(peer_avg), 1) if peer_avg is not None else None,
        "confidence": round(conf, 2),
        "market_pop": int(market_pop),
        "reasons": reasons,
    }
