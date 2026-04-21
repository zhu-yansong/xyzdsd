from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor


@dataclass
class FeatureRow:
    sleep_duration: float
    sleep_offset_min: float
    regularity_std: float
    pre_sleep_stimulus: float
    exercise_min: float
    environment_penalty: float


class SleepRecord(BaseModel):
    sleep_start_hour: float = Field(..., ge=0, le=23.99)
    wake_hour: float = Field(..., ge=0, le=23.99)
    screen_time_min: int = Field(..., ge=0, le=480)
    caffeine_cups: int = Field(..., ge=0, le=10)
    exercise_min: int = Field(..., ge=0, le=240)
    noise_level: int = Field(3, ge=1, le=10)
    light_level: int = Field(3, ge=1, le=10)
    satisfaction: int = Field(..., ge=1, le=10)


class PredictRequest(BaseModel):
    current: SleepRecord
    history: list[SleepRecord] = Field(default_factory=list)


class TrainRequest(BaseModel):
    records: list[SleepRecord]


model: RandomForestRegressor | None = None
feature_columns = [
    "sleep_duration",
    "sleep_offset_min",
    "regularity_std",
    "pre_sleep_stimulus",
    "exercise_min",
    "environment_penalty",
]

app = FastAPI(title="SleepAI Backend", version="1.0.0")
FEATURE_NAME_MAP = {
    "sleep_duration": "睡眠时长",
    "sleep_offset_min": "入睡延后分钟数",
    "regularity_std": "作息规律波动",
    "pre_sleep_stimulus": "睡前刺激指数",
    "exercise_min": "运动时长",
    "environment_penalty": "环境干扰指数",
}


def _normalize_sleep_start_hour(hour: float) -> float:
    # Keep nighttime continuity: 0~6 mapped to 24~30.
    return hour + 24 if hour < 6 else hour


def _compute_sleep_duration(start_hour: float, wake_hour: float) -> float:
    duration = wake_hour - start_hour
    if duration <= 0:
        duration += 24
    return float(duration)


def _sleep_offset_minutes(start_hour: float, target_hour: float = 23.5) -> float:
    start = _normalize_sleep_start_hour(start_hour)
    target = _normalize_sleep_start_hour(target_hour)
    return float(max((start - target) * 60, 0))


def _pre_sleep_stimulus(screen_time_min: int, caffeine_cups: int) -> float:
    screen_score = min(screen_time_min / 120, 2.0)
    caffeine_score = min(caffeine_cups / 2, 2.0)
    return float(screen_score + caffeine_score)


def _regularity_std(history: list[SleepRecord], current: SleepRecord) -> float:
    starts = [_normalize_sleep_start_hour(r.sleep_start_hour) for r in history[-6:]]
    starts.append(_normalize_sleep_start_hour(current.sleep_start_hour))
    if len(starts) <= 1:
        return 0.0
    return float(np.std(starts))


def _environment_penalty(noise_level: int, light_level: int) -> float:
    return float((noise_level + light_level) / 2)


def build_features(current: SleepRecord, history: list[SleepRecord]) -> FeatureRow:
    return FeatureRow(
        sleep_duration=_compute_sleep_duration(current.sleep_start_hour, current.wake_hour),
        sleep_offset_min=_sleep_offset_minutes(current.sleep_start_hour),
        regularity_std=_regularity_std(history, current),
        pre_sleep_stimulus=_pre_sleep_stimulus(current.screen_time_min, current.caffeine_cups),
        exercise_min=float(current.exercise_min),
        environment_penalty=_environment_penalty(current.noise_level, current.light_level),
    )


def sleep_critical_weight(feature: FeatureRow) -> float:
    # Penalize severe sleep deficit samples more during training.
    weight = 1.0
    if feature.sleep_duration < 6:
        weight += 1.2
    if feature.sleep_duration < 5:
        weight += 0.8
    if feature.sleep_offset_min >= 90:
        weight += 0.5
    return weight


def rule_based_score(feature: FeatureRow, satisfaction: int) -> float:
    base = 70.0
    base += (feature.sleep_duration - 7.0) * 8
    base -= feature.sleep_offset_min * 0.08
    base -= feature.regularity_std * 10
    base -= feature.pre_sleep_stimulus * 7
    base += min(feature.exercise_min, 60) * 0.2
    base -= feature.environment_penalty * 1.5
    base += (satisfaction - 5) * 3
    return float(np.clip(base, 0, 100))


def score_to_label(score: float) -> str:
    if score >= 75:
        return "good"
    if score >= 50:
        return "medium"
    return "poor"


def build_suggestions(feature: FeatureRow, top_feature: str, score: float) -> list[str]:
    suggestions: list[str] = []
    if score < 50:
        suggestions.append(
            "【优先级最高】近3天先执行“固定作息”策略：每天同一时间上床和起床，允许波动不超过30分钟。"
            "连续执行7天后再观察评分变化，避免频繁更改策略导致节律紊乱。"
        )
    if feature.sleep_offset_min > 30:
        target_minutes = min(int(feature.sleep_offset_min), 120)
        suggestions.append(
            f"【入睡时间干预】你当前入睡偏晚约{target_minutes}分钟。"
            "建议每2天提前15分钟上床，逐步将入睡时间收敛到23:30前；"
            "睡前30分钟只做低刺激活动（洗漱、拉伸、阅读纸质书），不要临时学习或高强度游戏。"
        )
    if feature.pre_sleep_stimulus > 1.5:
        suggestions.append(
            "【睡前刺激控制】睡前90分钟开始“降刺激窗口”：手机切换灰度并关闭短视频，"
            "咖啡/奶茶最晚不超过下午2点。若必须看屏幕，开启护眼模式并每15分钟休息1分钟。"
        )
    if feature.exercise_min < 20:
        suggestions.append(
            f"【运动补偿】你当天运动约{int(feature.exercise_min)}分钟，建议提升到25~40分钟。"
            "优先选择快走、慢跑或骑行，并尽量安排在白天或傍晚，避免睡前2小时进行高强度训练。"
        )
    if feature.environment_penalty > 5:
        suggestions.append(
            "【环境优化】当前卧室干扰偏高。建议把室内光线调暗、窗帘遮光，"
            "必要时使用耳塞或白噪音；睡眠时段尽量维持安静和固定温度，减少夜间醒来次数。"
        )
    if feature.regularity_std > 0.8:
        suggestions.append(
            "【规律性提升】你的作息波动较大，建议固定“起床锚点”（每天固定起床时间），"
            "即使晚睡也不要补觉过多，白天最多午休20分钟，以便更快重建稳定睡眠节律。"
        )
    if not suggestions:
        suggestions.append(
            "【保持策略】当前习惯整体不错，继续保持固定作息、适量运动和低刺激睡前流程。"
            "建议每周复盘一次评分趋势，若连续3天下降超过10分，再针对单一因素做微调。"
        )
    top_feature_cn = FEATURE_NAME_MAP.get(top_feature, top_feature)
    suggestions.append(
        f"【个性化重点】当前影响最大的因素是“{top_feature_cn}”。"
        "未来一周请优先只优化这一项，并记录执行情况，便于判断该因素的真实改善收益。"
    )
    return suggestions


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/train")
def train(req: TrainRequest) -> dict[str, Any]:
    global model
    if len(req.records) < 8:
        return {"ok": False, "message": "至少需要8条记录训练模型。"}

    feature_rows: list[FeatureRow] = []
    targets: list[float] = []
    sample_weights: list[float] = []
    rolling_history: list[SleepRecord] = []
    for record in req.records:
        f = build_features(record, rolling_history)
        feature_rows.append(f)
        targets.append(rule_based_score(f, record.satisfaction))
        sample_weights.append(sleep_critical_weight(f))
        rolling_history.append(record)

    x = pd.DataFrame([asdict(row) for row in feature_rows])[feature_columns]
    y = np.array(targets)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(x, y, sample_weight=np.array(sample_weights))
    return {
        "ok": True,
        "message": "训练完成（已启用 Sleep-Critical 样本加权）",
        "samples": len(req.records),
        "avg_weight": round(float(np.mean(sample_weights)), 3),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    feature = build_features(req.current, req.history)
    feature_map = asdict(feature)
    x = pd.DataFrame([feature_map])[feature_columns]

    if model is None:
        score = rule_based_score(feature, req.current.satisfaction)
        source = "rule"
        importances = {
            "sleep_offset_min": 0.24,
            "pre_sleep_stimulus": 0.22,
            "sleep_duration": 0.20,
            "regularity_std": 0.16,
            "environment_penalty": 0.10,
            "exercise_min": 0.08,
        }
    else:
        score = float(np.clip(model.predict(x)[0], 0, 100))
        source = "model"
        importances = dict(zip(feature_columns, model.feature_importances_.tolist()))

    top_feature = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[0][0]
    top_feature_cn = FEATURE_NAME_MAP.get(top_feature, top_feature)
    label = score_to_label(score)
    suggestions = build_suggestions(feature, top_feature, score)
    return {
        "score": round(score, 2),
        "label": label,
        "source": source,
        "features": feature_map,
        "importance": importances,
        "explanation": (
            f"你最近晚睡和睡前刺激行为对评分影响更明显，当前最高影响项是{top_feature_cn}。"
            "系统对严重睡眠不足样本采用更高训练权重，能更敏感识别高风险状态。"
        ),
        "suggestions": suggestions,
    }
