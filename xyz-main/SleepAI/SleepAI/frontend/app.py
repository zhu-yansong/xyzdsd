from __future__ import annotations

import random
from datetime import date

import altair as alt
import pandas as pd
import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000"
FEATURE_NAME_MAP = {
    "sleep_duration": "睡眠时长",
    "sleep_offset_min": "入睡延后分钟数",
    "regularity_std": "作息规律波动",
    "pre_sleep_stimulus": "睡前刺激指数",
    "exercise_min": "运动时长",
    "environment_penalty": "环境干扰指数",
}
RECORD_COLUMN_MAP = {
    "sleep_start_hour": "入睡时间（小时）",
    "wake_hour": "起床时间（小时）",
    "screen_time_min": "睡前刷手机（分钟）",
    "caffeine_cups": "咖啡/奶茶杯数",
    "exercise_min": "运动时长（分钟）",
    "noise_level": "噪音强度",
    "light_level": "光照强度",
    "satisfaction": "主观满意度",
}
LABEL_MAP = {"good": "良好", "medium": "一般", "poor": "较差"}

st.set_page_config(page_title="睡眠智能分析系统", layout="wide")
st.markdown(
    """
    <style>
    /* 隐藏 Streamlit 默认英文菜单 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    /* 隐藏 Vega 图表英文操作菜单（三点按钮和弹出项） */
    .vega-embed .vega-actions-wrapper {display: none !important;}
    .vega-embed .vega-actions {display: none !important;}
    .vega-embed details {display: none !important;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("SleepAI: 睡眠质量分析与个性化建议")
st.caption("AI核心目标：回答你为什么睡不好，以及怎么改进。")

if "history" not in st.session_state:
    st.session_state.history = []
if "score_history" not in st.session_state:
    st.session_state.score_history = []

with st.sidebar:
    st.header("今日记录输入")
    record_date = st.date_input("日期", value=date.today())
    sleep_start_hour = st.slider("入睡时间（小时）", 0.0, 23.5, 23.5, 0.5)
    wake_hour = st.slider("起床时间（小时）", 0.0, 23.5, 7.0, 0.5)
    screen_time_min = st.slider("睡前刷手机（分钟）", 0, 240, 60, 10)
    caffeine_cups = st.slider("咖啡/奶茶杯数", 0, 6, 1, 1)
    exercise_min = st.slider("运动时长（分钟）", 0, 120, 20, 5)
    noise_level = st.slider("噪音强度（1低-10高）", 1, 10, 3, 1)
    light_level = st.slider("光照强度（1低-10高）", 1, 10, 3, 1)
    satisfaction = st.slider("主观满意度（1-10）", 1, 10, 6, 1)
    submit = st.button("记录并预测", type="primary")
    train = st.button("用当前历史训练模型")
    seed_data = st.button("一键生成20条示例数据")
    clear_data = st.button("清空本地历史")

current_record = {
    "sleep_start_hour": sleep_start_hour,
    "wake_hour": wake_hour,
    "screen_time_min": screen_time_min,
    "caffeine_cups": caffeine_cups,
    "exercise_min": exercise_min,
    "noise_level": noise_level,
    "light_level": light_level,
    "satisfaction": satisfaction,
}

if submit:
    payload = {"current": current_record, "history": st.session_state.history}
    try:
        response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.session_state.history.append(current_record)
        st.session_state.score_history.append(
            {"date": record_date.strftime("%Y-%m-%d"), "score": result["score"]}
        )
        label_cn = LABEL_MAP.get(result["label"], result["label"])
        st.success(f"睡眠评分：{result['score']} / 100（{label_cn}）")
        st.markdown(f"**解释**：{result['explanation']}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("特征影响（模型解释）")
            imp_df = pd.DataFrame(
                [{"feature": k, "importance": v} for k, v in result["importance"].items()]
            ).sort_values("importance", ascending=False)
            imp_df["feature"] = imp_df["feature"].map(
                lambda item: FEATURE_NAME_MAP.get(item, item)
            )
            feature_chart = (
                alt.Chart(imp_df)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "feature:N",
                        sort=None,
                        axis=alt.Axis(title="特征", labelAngle=0, labelLimit=180),
                    ),
                    y=alt.Y("importance:Q", title="影响权重"),
                    tooltip=[
                        alt.Tooltip("feature:N", title="特征"),
                        alt.Tooltip("importance:Q", title="影响权重", format=".3f"),
                    ],
                )
            )
            st.altair_chart(feature_chart, use_container_width=True)

        with col2:
            st.subheader("干预建议")
            for idx, text in enumerate(result["suggestions"], start=1):
                st.write(f"{idx}. {text}")
    except requests.RequestException as exc:
        st.error(f"请求后端失败：{exc}")

if seed_data:
    generated_dates = pd.date_range(end=date.today(), periods=20).strftime("%Y-%m-%d").tolist()
    for idx, d in enumerate(generated_dates):
        record = {
            "sleep_start_hour": random.choice([22.5, 23.0, 23.5, 0.0, 0.5, 1.0]),
            "wake_hour": random.choice([6.0, 6.5, 7.0, 7.5, 8.0]),
            "screen_time_min": random.randint(20, 180),
            "caffeine_cups": random.randint(0, 4),
            "exercise_min": random.randint(0, 60),
            "noise_level": random.randint(1, 8),
            "light_level": random.randint(1, 8),
            "satisfaction": random.randint(3, 9),
        }
        st.session_state.history.append(record)
        st.session_state.score_history.append({"date": d, "score": None})
        if idx >= 19:
            break
    st.success("已生成20条示例记录，可直接点击“用当前历史训练模型”。")

if clear_data:
    st.session_state.history = []
    st.session_state.score_history = []
    st.info("历史数据已清空。")

if train:
    try:
        response = requests.post(
            f"{BACKEND_URL}/train",
            json={"records": st.session_state.history},
            timeout=15,
        )
        response.raise_for_status()
        result = response.json()
        if result.get("ok"):
            st.success(
                f"训练成功，样本数：{result['samples']}，平均权重：{result.get('avg_weight', '暂无')}"
            )
        else:
            st.warning(result.get("message", "训练失败"))
    except requests.RequestException as exc:
        st.error(f"训练请求失败：{exc}")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("睡眠评分趋势")
    if st.session_state.score_history:
        score_df = pd.DataFrame(st.session_state.score_history)
        if "score" in score_df:
            score_df = score_df.dropna(subset=["score"])
        if not score_df.empty:
            trend_chart = (
                alt.Chart(score_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("date:N", title="日期", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("score:Q", title="评分", scale=alt.Scale(domain=[0, 100])),
                    tooltip=[
                        alt.Tooltip("date:N", title="日期"),
                        alt.Tooltip("score:Q", title="评分", format=".2f"),
                    ],
                )
            )
            st.altair_chart(trend_chart, use_container_width=True)
        else:
            st.info("暂无可绘制的评分数据。")
    else:
        st.info("先提交至少一条记录。")

with right:
    st.subheader("历史记录")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history).rename(columns=RECORD_COLUMN_MAP)
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("暂无历史数据。")
