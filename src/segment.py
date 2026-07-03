# -*- coding: utf-8 -*-
"""세그먼트(연령대) 수요지수 — 사용자가 고른 타겟층에 맞춰 수요·기회를 재계산.

배경: 미술학원(공급)은 81%가 세그먼트 라벨이 없어 '유아 미술학원 수'를 셀 수 없다.
→ 공급을 세그먼트로 못 쪼개니, '수요'를 세그먼트별 시설/인구로 잡는다.
   유아=어린이집, 초등=초등학교, 중등=중학교, 고등=고등학교, 성인=직장인·1인가구.

다중 선택(예: 유아+중등) = 선택된 세그먼트의 정규화 수요를 '합산'한 뒤
수도권 전체에서 백분위로 환산 → 0~100 수요지수. 31가지 조합 모두 추론 시점 계산.
공급(미술학원 수) 백분위와 비교해 '수요 높고 공급 부족' 기회를 판정한다.
"""
from __future__ import annotations
import numpy as np

# 세그먼트 → 수요 신호 정의.
#   미술학원 수요는 '집(거주지)' 기반. 유아~고등 시설(어린이집·초중고)은 주거지에
#   위치하므로 facility 카운트가 곧 '집 근처 수요' 프록시가 된다.
#   성인만 예외: '집 거주 성인'(adult_pop·1인가구)을 주신호로, '직장 근처'(corp_cnt)는
#   보조로 가중. demo=가중치 딕셔너리(컬럼→가중치), 각 컬럼을 백분위화 후 가중평균.
SEGMENTS = {
    "유아": {"label": "유아", "emoji": "🧸", "facility": ["daycare_cnt", "kinder_cnt"], "demo": {}},
    "초등": {"label": "초등", "emoji": "🎒", "facility": ["school_cnt"],  "demo": {}},
    "중등": {"label": "중등", "emoji": "📐", "facility": ["mid_cnt"],     "demo": {}},
    "고등": {"label": "고등", "emoji": "📚", "facility": ["high_cnt"],    "demo": {}},
    # 성인: 집 기반(거주 성인+1인가구) 0.8 + 직장 근처(직장인) 0.2
    "성인": {"label": "성인", "emoji": "🧑", "facility": [],
             "demo": {"adult_pop": 0.5, "single_hh_ratio": 0.3, "corp_cnt": 0.2}},
}
SEG_ORDER = ["유아", "초등", "중등", "고등", "성인"]


def _level(score: int) -> str:
    """0~100 점수를 '많다/적다' 일상어로 (전문용어 회피)."""
    if score >= 80: return "아주 많은 편"
    if score >= 60: return "많은 편"
    if score >= 40: return "보통"
    if score >= 20: return "적은 편"
    return "아주 적은 편"


def _rank_pct(arr: np.ndarray, v: float) -> float:
    """v가 arr 분포에서 차지하는 백분위(0~1). 동률은 ≤ 비율."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return 0.0
    return float((arr <= v).sum()) / len(arr)


class SegmentIndex:
    """수도권 동들의 세그먼트별 정규화 수요를 보관, 조합별 수요지수를 계산."""

    def __init__(self, df):
        # df: 수도권 행정동 (adm_cd7, laundry_cnt, + 세그먼트 신호 컬럼들)
        self.adm = df["adm_cd7"].astype(str).str.strip().values
        self.supply = df["laundry_cnt"].astype(float).values  # 미술학원 수(공급)
        # 각 세그먼트의 동별 '정규화 수요' 0~1 (min-max). demo는 컬럼 백분위 평균.
        self.norm = {}            # seg -> np.array(len=n_dong) 0~1
        self._raw = {}            # seg -> 동별 원시 수요값(표시용)
        for seg, cfg in SEGMENTS.items():
            self.norm[seg], self._raw[seg] = self._build_segment(df, cfg)
        # adm_cd7 → row index
        self._idx = {a: i for i, a in enumerate(self.adm)}
        self.n = len(self.adm)

    def _build_segment(self, df, cfg):
        n = len(df)
        if cfg["facility"]:
            raw = np.zeros(n)
            for c in cfg["facility"]:
                if c in df.columns:
                    raw = raw + df[c].astype(float).values
            norm = self._minmax(raw)
            return norm, raw
        # demo: 각 컬럼을 백분위화(0~1)한 뒤 가중평균 → 0~1
        num = np.zeros(n); wsum = 0.0
        for c, w in cfg["demo"].items():
            if c in df.columns:
                v = df[c].astype(float).values
                pct = v.argsort().argsort() / max(1, n - 1)   # rank 백분위 0~1
                num = num + w * pct; wsum += w
        raw = num / wsum if wsum > 0 else np.zeros(n)
        return raw, raw  # demo는 이미 0~1, raw=norm

    @staticmethod
    def _minmax(v):
        v = np.asarray(v, dtype=float)
        lo, hi = v.min(), v.max()
        return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

    def _combined_array(self, selected):
        """선택된 세그먼트들의 정규화 수요 합(동별)."""
        return np.sum([self.norm[s] for s in selected], axis=0)

    def segment_values(self, adm_cd7):
        """한 동의 세그먼트별 정규화 수요(0~1) + 백분위(0~100)."""
        i = self._idx.get(str(adm_cd7).strip())
        out = {}
        for seg in SEG_ORDER:
            if i is None:
                out[seg] = {"norm": None, "pct": None, "raw": None}
            else:
                out[seg] = {
                    "norm": round(float(self.norm[seg][i]), 3),
                    "pct": round(100 * _rank_pct(self.norm[seg], self.norm[seg][i])),
                    "raw": round(float(self._raw[seg][i]), 2),
                }
        return out

    def score(self, adm_cd7, selected, actual=None, peer_avg=None, predicted=None):
        """선택 조합의 수요지수 + '또래 보정' 공급 판정 (상단 기회판정과 동일 기준).
        adm_cd7: 조회 동, selected: ['유아','중등',...],
        actual: 실제 미술학원 수, peer_avg: 유사 상권 평균 실제 수, predicted: 모델 예측."""
        selected = [s for s in selected if s in SEGMENTS] or SEG_ORDER
        i = self._idx.get(str(adm_cd7).strip())
        if i is None:
            return None
        combined = self._combined_array(selected)
        demand_pct = round(100 * _rank_pct(combined, float(combined[i])))   # 세그먼트 수요 백분위

        # 공급 판정 = 또래 보정 공급부족도 (opportunity.py와 동일 정의)
        act  = float(actual) if actual is not None else float(self.supply[i])
        pred = float(predicted) if predicted is not None else act
        model_under = pred - act
        peer_under  = (float(peer_avg) - act) if peer_avg is not None else model_under
        gap = 0.5 * model_under + 0.5 * peer_under     # +면 공급부족(기회), −면 포화

        # 등급: 고른 또래가 적으면 부적합, 아니면 비슷한 동네 대비 학원 많고적음으로 판정
        if demand_pct < 33:
            grade, label, emoji = "red", "이 또래가 적은 동네예요", "🔴"
        elif gap <= 0.5:
            grade, label, emoji = "red", "미술학원이 이미 많아요", "🔴"
        elif gap >= 2.0 and demand_pct >= 60:
            grade, label, emoji = "green", "들어갈 만해요", "🟢"
        else:
            grade, label, emoji = "yellow", "무난해요", "🟡"

        per = self.segment_values(adm_cd7)
        sel_labels = [SEGMENTS[s]["emoji"] + SEGMENTS[s]["label"] for s in selected]
        reasons = [
            f"고른 연령층: {' + '.join(sel_labels)}",
            f"이 동네는 {'·'.join(selected)} 또래가 수도권에서 {_level(demand_pct)}이에요 (100점 중 {demand_pct}점)",
        ]
        if peer_avg is not None:
            reasons.append(f"비슷한 동네들은 미술학원이 평균 {float(peer_avg):.1f}개인데, 여기는 {act:.0f}개 있어요")
        reasons.append(
            "비슷한 동네보다 미술학원이 적어서 들어갈 틈이 있어요" if gap >= 2.0
            else "비슷한 동네보다 미술학원이 많아 경쟁이 셀 수 있어요" if gap <= 0.5
            else "비슷한 동네와 미술학원 수가 엇비슷해요")
        return {
            "selected": selected,
            "demand_index": demand_pct,
            "actual": round(act),
            "peer_avg": round(float(peer_avg), 1) if peer_avg is not None else None,
            "gap": round(gap, 1),
            "grade": grade, "label": label, "emoji": emoji,
            "per_segment": [
                {"seg": s, "label": SEGMENTS[s]["label"], "emoji": SEGMENTS[s]["emoji"], **per[s]}
                for s in SEG_ORDER
            ],
            "reasons": reasons,
        }


def build_index(df):
    """필수 컬럼이 있으면 SegmentIndex, 없으면 None."""
    need = {"adm_cd7", "laundry_cnt"}
    if not need.issubset(df.columns):
        return None
    return SegmentIndex(df.copy())
