from __future__ import annotations

import os
import random
import re
from difflib import SequenceMatcher
from datetime import date

import altair as alt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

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
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_ENV_KEY = "DEEPSEEK_API_KEY"
SLEEP_EXPERT_KNOWLEDGE = [
    "CBT-I核心：固定起床时间优先于强迫早睡；白天困也不补过长午睡。",
    "刺激控制：床只用于睡眠；躺床20分钟无困意就离床，困了再回床。",
    "睡眠限制：先根据平均睡眠时长收缩卧床时间，稳定后逐步延长。",
    "睡眠卫生：睡前8小时减少咖啡因，睡前1小时降低屏幕与强光刺激。",
    "夜间觉醒应避免看时间，避免在床上反复焦虑或高认知负荷活动。",
    "卧室环境建议：温度18-22摄氏度、低噪音、低光照。",
    "规律中等强度运动有助睡眠，但高强度训练应在睡前3小时之前完成。",
    "长期打鼾伴白天嗜睡需筛查睡眠呼吸暂停风险。",
    "如果失眠超过3个月且影响功能，建议寻求睡眠门诊或精神心理专科评估。",
    "焦虑型失眠可使用呼吸训练、渐进性肌肉放松、担忧记录法。",
    "短期助眠策略可用放松音频、热水泡脚、固定睡前仪式。",
    "改善睡眠的执行顺序：固定起床时间 > 减少晚间刺激 > 环境优化 > 认知放松。",
]
SLEEP_KEYWORDS = [
    "入睡",
    "失眠",
    "夜醒",
    "早醒",
    "打鼾",
    "呼吸暂停",
    "咖啡",
    "奶茶",
    "咖啡因",
    "屏幕",
    "手机",
    "蓝光",
    "焦虑",
    "压力",
    "作息",
    "规律",
    "运动",
    "午睡",
    "困倦",
    "起床",
    "睡眠质量",
]
USER_NOTE_PREFIX = "[USER]"
KB_NOTE_PREFIX = "[KB]"
QA_NOTE_PREFIX = "[QA]"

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
    /* 右侧悬浮球 */
    .sleep-fab {
        position: fixed;
        right: 24px;
        bottom: 90px;
        width: 62px;
        height: 62px;
        border-radius: 50%;
        background: linear-gradient(135deg, #4f8dfd, #7b5cff);
        color: #fff !important;
        font-size: 12px;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        text-decoration: none !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        z-index: 99999;
    }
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
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {
            "role": "assistant",
            "content": "你好，我是你的私人睡眠管家。你可以咨询关于睡眠问题，例如失眠、作息、午睡、咖啡因、打鼾和睡前习惯。",
        }
    ]
if "chat_open" not in st.session_state:
    st.session_state.chat_open = False
if "last_seen_assistant_count" not in st.session_state:
    st.session_state.last_seen_assistant_count = 0
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "latest_importance" not in st.session_state:
    st.session_state.latest_importance = {}
if "sleep_feed_notes" not in st.session_state:
    st.session_state.sleep_feed_notes = []
if "qa_training_samples" not in st.session_state:
    st.session_state.qa_training_samples = []
if "expert_knowledge_loaded" not in st.session_state:
    st.session_state.expert_knowledge_loaded = False
if "adjust_round" not in st.session_state:
    st.session_state.adjust_round = 0
if "deepseek_api_key" not in st.session_state:
    st.session_state.deepseek_api_key = ""

qp_value_raw = st.query_params.get("ai_chat", "0")
if isinstance(qp_value_raw, list):
    qp_value_raw = qp_value_raw[0] if qp_value_raw else "0"
qp_chat_open = str(qp_value_raw).strip().lower() in {"1", "true", "yes", "on"}
if qp_chat_open != st.session_state.chat_open:
    st.session_state.chat_open = qp_chat_open


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def get_deepseek_api_key() -> str:
    key = st.session_state.get("deepseek_api_key", "").strip()
    if key:
        return key
    key = os.getenv(DEEPSEEK_ENV_KEY, "").strip()
    if key:
        return key
    try:
        key = str(st.secrets.get(DEEPSEEK_ENV_KEY, "")).strip()
    except Exception:
        key = ""
    return key


def get_sleep_context() -> str:
    history = st.session_state.history
    scores = [item["score"] for item in st.session_state.score_history if item.get("score") is not None]
    if not history:
        return "用户目前还没有睡眠历史记录。"

    df = pd.DataFrame(history)
    avg_sleep_duration = (df["wake_hour"] - df["sleep_start_hour"]).apply(
        lambda x: x + 24 if x < 0 else x
    ).mean()
    avg_screen = float(df["screen_time_min"].mean())
    avg_caffeine = float(df["caffeine_cups"].mean())
    avg_exercise = float(df["exercise_min"].mean())
    avg_noise = float(df["noise_level"].mean())
    avg_light = float(df["light_level"].mean())
    avg_satisfaction = float(df["satisfaction"].mean())

    score_text = "暂无评分数据"
    if scores:
        score_text = (
            f"最近评分均值 {sum(scores)/len(scores):.1f}，"
            f"最近一次评分 {scores[-1]:.1f}，最低 {min(scores):.1f}，最高 {max(scores):.1f}"
        )

    prediction_text = "暂无最近预测结果。"
    last_prediction = st.session_state.last_prediction
    if last_prediction:
        suggestion_text = "；".join(last_prediction["suggestions"]) if last_prediction["suggestions"] else "暂无"
        prediction_text = (
            f"最近一次预测评分 {last_prediction['score']:.1f}（{last_prediction['label']}），"
            f"解释：{last_prediction['explanation']}，建议：{suggestion_text}。"
        )

    return (
        f"用户历史记录共 {len(history)} 条；平均睡眠时长 {avg_sleep_duration:.2f} 小时；"
        f"平均睡前刷手机 {avg_screen:.1f} 分钟；平均咖啡/奶茶 {avg_caffeine:.1f} 杯；"
        f"平均运动 {avg_exercise:.1f} 分钟；平均噪音 {avg_noise:.1f}；平均光照 {avg_light:.1f}；"
        f"平均主观满意度 {avg_satisfaction:.1f}。{score_text}。{prediction_text}"
    )


def get_chart_context() -> str:
    importance = st.session_state.latest_importance or {}
    scores = [item["score"] for item in st.session_state.score_history if item.get("score") is not None]

    importance_text = "暂无特征影响柱状图数据。"
    if importance:
        sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        top_items = sorted_items[:3]
        top_text = "；".join(
            f"{FEATURE_NAME_MAP.get(k, k)}({v:.3f})" for k, v in top_items
        )
        importance_text = f"柱状图Top影响因素：{top_text}。"

    trend_text = "暂无评分趋势图数据。"
    if len(scores) >= 2:
        recent = scores[-3:] if len(scores) >= 3 else scores
        delta = recent[-1] - recent[0]
        trend = "上升" if delta > 1 else ("下降" if delta < -1 else "基本持平")
        trend_text = (
            f"最近{len(recent)}次评分从 {recent[0]:.1f} 到 {recent[-1]:.1f}，整体{trend}"
            f"（变化 {delta:+.1f}）。"
        )
    elif len(scores) == 1:
        trend_text = f"当前仅有1次评分，分数 {scores[-1]:.1f}。"

    return f"{importance_text} {trend_text}"


def get_feed_context() -> str:
    notes = st.session_state.sleep_feed_notes
    if not notes:
        return "用户尚未投喂额外资料。"
    user_notes = [n for n in notes if n.startswith(USER_NOTE_PREFIX)]
    kb_notes = [n for n in notes if n.startswith(KB_NOTE_PREFIX)]
    merged_user = "；".join(note.replace(USER_NOTE_PREFIX, "", 1).strip() for note in user_notes[-6:])
    kb_count = len(kb_notes)
    if not merged_user:
        merged_user = "暂无用户手动投喂资料。"
    return f"用户投喂的补充资料：{merged_user}（内置知识条数：{kb_count}）"


def _extract_keywords(text: str) -> set[str]:
    return {kw for kw in SLEEP_KEYWORDS if kw in text}


def _tokenize_for_match(text: str) -> set[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return set()
    cjk_blocks = re.findall(r"[\u4e00-\u9fff]{2,}", normalized)
    latin_blocks = re.findall(r"[a-z0-9]{2,}", normalized)
    tokens = set(cjk_blocks + latin_blocks)
    for idx in range(len(normalized) - 1):
        tokens.add(normalized[idx : idx + 2])
    return tokens


def _parse_qa_pairs(raw_text: str) -> list[tuple[str, str]]:
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    chunks = [c.strip() for c in re.split(r"\n{2,}|---+", text) if c.strip()]
    for chunk in chunks:
        q_match = re.search(r"(?:问题|Q|q)\s*[:：]\s*(.+)", chunk)
        a_match = re.search(r"(?:答案|A|a)\s*[:：]\s*(.+)", chunk)
        if q_match and a_match:
            q = q_match.group(1).strip()
            a = a_match.group(1).strip()
            if q and a:
                pairs.append((q, a))
    return pairs


def _add_qa_training_samples(pairs: list[tuple[str, str]]) -> int:
    if not pairs:
        return 0
    existing_keys = {
        _normalize_text(item["question"]) for item in st.session_state.qa_training_samples
    }
    added = 0
    for question, answer in pairs:
        key = _normalize_text(question)
        if not key or key in existing_keys:
            continue
        st.session_state.qa_training_samples.append(
            {
                "question": question[:300],
                "answer": answer[:900],
                "q_tokens": _tokenize_for_match(question),
            }
        )
        existing_keys.add(key)
        added += 1
    return added


def get_trained_qa_answer(question: str) -> str | None:
    samples = st.session_state.qa_training_samples
    if not samples:
        return None
    q_tokens = _tokenize_for_match(question)
    if not q_tokens:
        return None
    best_score = 0.0
    best_answer: str | None = None
    for sample in samples:
        s_tokens = sample.get("q_tokens") or set()
        if not s_tokens:
            continue
        overlap = len(q_tokens & s_tokens)
        if overlap == 0:
            continue
        coverage = overlap / max(len(q_tokens), 1)
        recall = overlap / max(len(s_tokens), 1)
        score = coverage * 0.7 + recall * 0.3
        if score > best_score:
            best_score = score
            best_answer = str(sample["answer"])
    if best_score >= 0.22 and best_answer:
        return best_answer
    return None


def get_trained_qa_context(top_k: int = 3) -> str:
    samples = st.session_state.qa_training_samples
    if not samples:
        return "暂无问答训练样本。"
    clipped = samples[-top_k:]
    context_lines = [
        f"Q: {item['question']} | A: {item['answer'][:120]}" for item in clipped
    ]
    return " || ".join(context_lines)


def get_retrieved_feed_evidence(question: str, top_k: int = 3) -> str:
    notes = st.session_state.sleep_feed_notes
    if not notes:
        return "暂无可检索的投喂资料。"
    q_keywords = _extract_keywords(question)
    scored: list[tuple[int, str]] = []
    for note in notes[-30:]:
        raw_note = note
        if raw_note.startswith(USER_NOTE_PREFIX):
            note_type_bonus = 5
            note = raw_note.replace(USER_NOTE_PREFIX, "", 1).strip()
        elif raw_note.startswith(KB_NOTE_PREFIX):
            note_type_bonus = 1
            note = raw_note.replace(KB_NOTE_PREFIX, "", 1).strip()
        else:
            note_type_bonus = 3
        score = 0
        for kw in q_keywords:
            if kw in note:
                score += 2
        score += note_type_bonus
        score += 1 if len(note) < 120 else 0
        scored.append((score, note))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [item for score, item in scored[:top_k] if score > 0]
    if not selected:
        selected = notes[-top_k:]
    clipped = [item[:240] for item in selected]
    return " | ".join(clipped)


def get_personalized_findings() -> list[str]:
    history = st.session_state.history
    if not history:
        return ["暂无历史记录，建议先连续记录3-7天再做个性化优化。"]
    df = pd.DataFrame(history)
    findings: list[str] = []
    avg_sleep_duration = (df["wake_hour"] - df["sleep_start_hour"]).apply(
        lambda x: x + 24 if x < 0 else x
    ).mean()
    if avg_sleep_duration < 6.5:
        findings.append("你的平均睡眠时长偏短，优先把总睡眠时长提高到7小时以上。")
    if float(df["screen_time_min"].mean()) > 90:
        findings.append("你睡前屏幕使用偏高，先把睡前1小时屏幕时间压缩到30分钟内。")
    if float(df["caffeine_cups"].mean()) >= 2:
        findings.append("你咖啡因摄入偏高，建议中午后改为无咖啡因饮品。")
    if float(df["noise_level"].mean()) >= 6 or float(df["light_level"].mean()) >= 6:
        findings.append("你夜间环境干扰偏高，可先优化降噪和遮光。")
    if float(df["exercise_min"].mean()) < 15:
        findings.append("你运动量偏低，建议每周至少5天进行20-30分钟中等强度活动。")
    if not findings:
        findings.append("你的基础指标较均衡，可重点优化压力管理与作息一致性。")
    return findings[:4]


def get_user_feed_profile() -> str:
    notes = [
        n.replace(USER_NOTE_PREFIX, "", 1).strip()
        for n in st.session_state.sleep_feed_notes
        if n.startswith(USER_NOTE_PREFIX)
    ]
    if not notes:
        return "暂无用户画像补充信息。"
    merged = "；".join(notes[-5:])
    hints = []
    if re.search(r"(压力大|焦虑|紧张|烦躁)", merged):
        hints.append("近期压力偏高")
    if re.search(r"(夜班|倒班|轮班)", merged):
        hints.append("存在倒班/夜班作息")
    if re.search(r"(入睡慢|入睡困难|很难入睡|睡不着)", merged):
        hints.append("主诉为入睡困难")
    if re.search(r"(夜醒|易醒|总醒)", merged):
        hints.append("存在夜间觉醒问题")
    if re.search(r"(打鼾|憋醒|呼吸暂停)", merged):
        hints.append("疑似睡眠呼吸相关风险")
    if not hints:
        hints.append("用户补充信息已记录，待结合提问细化")
    return f"用户画像线索：{'；'.join(hints)}。原始补充：{merged[:260]}"


def get_last_user_question() -> str:
    for msg in reversed(st.session_state.chat_messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def contextualize_question(question: str) -> str:
    q = question.strip()
    if len(q) >= 8:
        return q
    short_followups = ["然后呢", "接下来", "那怎么办", "还是不行", "继续", "具体点", "细一点"]
    if any(k in q for k in short_followups):
        last_q = get_last_user_question()
        if last_q and last_q != q:
            return f"基于我上一条问题“{last_q}”，继续回答：{q}"
    return q


def answer_from_known_data(question: str) -> str | None:
    q = _normalize_text(question)
    history = st.session_state.history
    notes = [
        n.replace(USER_NOTE_PREFIX, "", 1).strip()
        for n in st.session_state.sleep_feed_notes
        if n.startswith(USER_NOTE_PREFIX)
    ]

    if not history and not notes:
        return None

    if history:
        df = pd.DataFrame(history)
        avg_sleep_start = float(df["sleep_start_hour"].mean())
        avg_wake = float(df["wake_hour"].mean())
        avg_screen = float(df["screen_time_min"].mean())
        avg_caffeine = float(df["caffeine_cups"].mean())
        avg_exercise = float(df["exercise_min"].mean())
    else:
        avg_sleep_start = avg_wake = avg_screen = avg_caffeine = avg_exercise = 0.0

    merged_notes = "；".join(notes[-6:])
    importance = st.session_state.latest_importance or {}

    if any(k in q for k in ["几点睡", "入睡时间", "几点入睡"]):
        if history:
            return f"按你已记录的数据，你平均大约在 {avg_sleep_start:.1f} 点入睡。建议目标是逐步提前到更稳定的固定时点。"
    if any(k in q for k in ["几点起", "起床时间", "几点醒"]):
        if history:
            return f"按你已记录的数据，你平均大约在 {avg_wake:.1f} 点起床。建议继续固定这个起床时间，先稳节律。"
    if any(k in q for k in ["刷手机", "屏幕", "玩手机"]):
        if history:
            return f"你记录里睡前屏幕使用平均约 {avg_screen:.0f} 分钟。建议先降到 30-45 分钟以内，连续执行一周。"
    if any(k in q for k in ["咖啡", "奶茶", "咖啡因"]):
        if history:
            return f"你记录里咖啡因饮品平均约 {avg_caffeine:.1f} 杯/天。若入睡困难，建议中午后尽量不再摄入。"
    if any(k in q for k in ["运动", "锻炼"]):
        if history:
            return f"你记录里运动时长平均约 {avg_exercise:.0f} 分钟/天。建议保持或提升到 20-30 分钟中等强度。"
    if any(k in q for k in ["夜里醒几次", "夜醒几次", "醒几次"]):
        match = re.search(r"(夜里|夜间|夜里会|夜里醒)?\D*(\d+)次", merged_notes)
        if match:
            return f"根据你补充的信息，你夜里大约会醒 {match.group(2)} 次。优先做降噪遮光和夜醒后不看手机的策略。"
        return "你当前记录里没有结构化的“夜醒次数”字段。你可连续3天补充夜醒次数，我就能给你更精确建议。"
    if any(k in q for k in ["柱状图", "影响最大", "主要因素", "最影响", "关键因素"]):
        if importance:
            top_k, top_v = sorted(importance.items(), key=lambda x: x[1], reverse=True)[0]
            top_name = FEATURE_NAME_MAP.get(top_k, top_k)
            return (
                f"从你的柱状图看，当前影响最大的因素是“{top_name}”（权重约 {top_v:.3f}）。"
                f"建议先优先围绕这个因素做调整，通常见效最快。"
            )
        return "当前还没有柱状图特征影响数据。先点击“记录并预测”一次后，我就能按图给你针对性建议。"
    return None


def _is_retry_question(q: str) -> bool:
    retry_markers = [
        "还是不行",
        "还不行",
        "没效果",
        "没有效果",
        "怎么办",
        "然后呢",
        "下一步",
        "继续",
        "依然",
        "仍然",
    ]
    return any(marker in q for marker in retry_markers)


def _plain_steps(title: str, steps: list[str], reason: str) -> str:
    lines = [f"先说结论：{title}", ""]
    for idx, step in enumerate(steps, start=1):
        lines.append(f"{idx}. {step}")
    lines.append("")
    lines.append(f"为什么这样做：{reason}")
    lines.append("你先执行2-3天，再告诉我变化，我会继续按结果微调。")
    return "\n".join(lines)


def sanitize_response_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = cleaned.replace("。。", "。").replace("..", ".")
    cleaned = re.sub(r"([。！？；,.])\1+", r"\1", cleaned)
    cleaned = re.sub(r"\|\s*", "；", cleaned)
    cleaned = cleaned.replace("暂无用户画像补充信息。", "")
    cleaned = cleaned.replace("暂无可检索的投喂资料。", "")
    cleaned = cleaned.replace("你可以继续告诉我入睡耗时、夜醒次数和白天困倦，我会给你分阶段调整计划。", "")
    cleaned = re.sub(r"；{2,}", "；", cleaned).strip("； ")
    return cleaned


def get_progressive_adjustment_plan(question: str) -> str:
    q = _normalize_text(question)
    findings = get_personalized_findings()
    profile = get_user_feed_profile()
    st.session_state.adjust_round += 1
    round_no = st.session_state.adjust_round

    if any(k in q for k in ["夜醒", "总醒", "易醒", "半夜醒"]):
        symptom_plan = _plain_steps(
            "你现在重点先处理“夜里总醒”",
            [
                "卧室先做两件事：更暗、更安静（遮光+耳塞/白噪音）。",
                "晚饭后不喝酒，睡前2小时不吃太饱。",
                "夜里醒来别看时间，不刷手机，做慢呼吸2-3分钟。",
            ],
            f"你的记录显示：{findings[0]}；{profile}",
        )
    elif any(k in q for k in ["入睡", "睡不着", "失眠"]):
        symptom_plan = _plain_steps(
            "你现在重点先处理“入睡慢”",
            [
                "固定起床时间（哪怕昨晚睡得差，也按时起）。",
                "睡前60分钟关闭高刺激内容（短视频/工作消息）。",
                "上床20分钟还清醒就先离床，困了再回去。",
            ],
            f"你的记录显示：{findings[0]}；{profile}",
        )
    else:
        symptom_plan = _plain_steps(
            "先按这个通用优化顺序做",
            [
                "先固定起床时间，再考虑提前入睡。",
                "中午后停咖啡因，睡前减少屏幕。",
                "白天增加20-30分钟活动，晚上做放松呼吸。",
            ],
            f"你的记录显示：{findings[0]}；{profile}",
        )

    if round_no <= 1 and not _is_retry_question(q):
        return symptom_plan
    if round_no == 2:
        return (
            symptom_plan
            + "\n\n第二轮强化：今晚就加上“睡前10分钟写担忧清单”，把脑子里的事先倒出来再睡。"
        )
    if round_no == 3:
        return (
            symptom_plan
            + "\n\n第三轮调整：开始做3天小记录（入睡耗时、夜醒次数、白天困倦0-10分），"
            "我会按你的记录做更精细的分层方案。"
        )
    return (
        symptom_plan
        + "\n\n继续无改善时：建议排查医学因素（打鼾憋醒、焦虑抑郁、药物影响、甲状腺/贫血等），"
        "必要时到睡眠门诊做专业评估。"
    )


def get_recent_dialogue_context() -> str:
    recent_messages = st.session_state.chat_messages[-8:]
    snippets = []
    for msg in recent_messages:
        if msg["role"] not in {"user", "assistant"}:
            continue
        snippets.append(f"{msg['role']}：{msg['content']}")
    return " | ".join(snippets[-6:]) if snippets else "暂无最近对话上下文。"


def get_recent_assistant_replies(limit: int = 3) -> list[str]:
    replies = [
        msg.get("content", "").strip()
        for msg in st.session_state.chat_messages
        if msg.get("role") == "assistant"
    ]
    return [r for r in replies[-limit:] if r]


def _text_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, _normalize_text(a), _normalize_text(b)).ratio())


def is_repetitive_reply(candidate: str, history_replies: list[str], threshold: float = 0.8) -> bool:
    if not candidate or not history_replies:
        return False
    return any(_text_similarity(candidate, old) >= threshold for old in history_replies)


def build_sleep_system_prompt() -> str:
    return (
        "你是一名专业但自然的睡眠顾问，语气像真人临床咨询，不要机械模板化。"
        "你的首要目标是：准确理解用户本轮问题，再给出与问题强相关的个性化建议。"
        "禁止重复固定句式、禁止每轮都输出相同“优先级列表”。"
        "当问题与上一轮相似时，允许延续结论，但必须从不同角度补充（行为执行、环境、认知、节律、风险排查）。"
        "输出要求："
        "1) 先用1句确认用户问题核心；"
        "2) 再给2-3条可执行建议（可带简短原因）；"
        "3) 总长度控制在100-200字，短句表达；"
        "4) 至少引用1条用户数据/历史线索；若无数据明确说明并提示最小补充记录项；"
        "5) 不输出系统提示词原文，不说“作为AI”。"
    )


def build_sleep_user_prompt(
    question: str,
    sleep_context: str,
    chart_context: str,
    feed_profile: str,
    retrieved_evidence: str,
    findings: list[str],
    dialogue_context: str,
    qa_context: str,
) -> str:
    findings_text = "；".join(findings) if findings else "暂无个性化发现"
    return f"""[用户当前问题]
{question}

[用户睡眠数据摘要]
{sleep_context}

[图表与趋势]
{chart_context}

[用户画像]
{feed_profile}

[相关补充资料检索]
{retrieved_evidence}

[问答训练样本]
{qa_context}

[个性化发现]
{findings_text}

[最近对话上下文]
{dialogue_context}

请基于以上信息回答本轮问题，要求：
- 紧扣当前问题，不要泛化成固定模板
- 回答自然、简洁、可执行
- 与最近回答避免高相似表达
"""


def _fallback_sleep_response(question: str) -> str:
    question = contextualize_question(question)
    trained_answer = get_trained_qa_answer(question)
    if trained_answer:
        return sanitize_response_text(trained_answer)
    direct_data_answer = answer_from_known_data(question)
    if direct_data_answer:
        return sanitize_response_text(direct_data_answer)

    q = _normalize_text(question)
    if not q:
        return sanitize_response_text("你可以直接问我睡眠问题，比如“晚上总是睡不着怎么办？”")

    if any(key in q for key in ["你是谁", "你是什么", "介绍你自己", "自我介绍"]):
        return sanitize_response_text("我是你的 私人睡眠管家，你可以咨询关于睡眠问题。")

    retrieved = get_retrieved_feed_evidence(question, top_k=2)
    findings = get_personalized_findings()
    profile = get_user_feed_profile()

    if any(key in q for key in ["还不行", "还是不行", "没效果", "没用", "为什么还", "怎么办", "然后呢", "下一步"]):
        return sanitize_response_text(get_progressive_adjustment_plan(question))

    if any(key in q for key in ["失眠", "睡不着", "入睡困难"]):
        return sanitize_response_text(get_progressive_adjustment_plan(question))
    if any(key in q for key in ["快速入睡", "怎么入睡", "如何入睡", "很难入睡"]):
        return sanitize_response_text(
            (
            "想更快入睡，可以先做一个20分钟睡前流程："
            "停止刷手机 -> 温水洗漱/泡脚 -> 4-7-8呼吸3轮 -> 放松躯体扫描。"
            "如果20分钟还没睡意，起身到昏暗环境做低刺激活动，困了再回床。"
        )
        )
    if any(key in q for key in ["总醒", "易醒", "夜醒", "半夜醒"]):
        return sanitize_response_text(get_progressive_adjustment_plan(question))
    if "早醒" in q:
        return sanitize_response_text("持续早醒建议固定节律、增加白天活动并管理压力，若持续两周且伴情绪问题建议就医。")
    if any(key in q for key in ["打鼾", "呼吸暂停"]):
        return sanitize_response_text("若长期明显打鼾并白天嗜睡，建议筛查睡眠呼吸暂停；可先尝试侧卧、控制体重、避免酒精。")
    if "午睡" in q:
        return sanitize_response_text("午睡建议20-30分钟，不晚于15:00，过长或过晚会影响夜间睡眠驱动力。")
    if any(key in q for key in ["咖啡", "奶茶", "咖啡因", "浓茶"]):
        return sanitize_response_text("建议睡前8小时避免咖啡因饮品，尤其在入睡困难或夜醒频繁阶段。")
    if any(key in q for key in ["规律", "作息", "熬夜"]):
        return sanitize_response_text("规律作息核心是固定起床时间，建议每天波动控制在1小时以内。")
    if any(key in q for key in ["手机", "蓝光", "屏幕"]):
        return sanitize_response_text("睡前60分钟减少手机和电脑使用，必要时开启暖色模式并降低亮度。")
    if any(key in q for key in ["运动", "锻炼"]):
        return sanitize_response_text("中等强度规律运动有助睡眠，高强度运动尽量安排在睡前3小时以前。")
    if any(key in q for key in ["睡眠质量", "改善睡眠", "怎么睡好"]):
        return sanitize_response_text("提升睡眠质量的优先级：固定起床时间 > 降低晚间刺激（屏幕/咖啡因）> 白天规律运动 > 保持卧室安静昏暗凉爽。")
    if any(key in q for key in ["焦虑", "压力大", "脑子停不下来"]):
        return sanitize_response_text("压力型失眠建议把“想法”提前写在纸上，睡前做5-10分钟呼吸放松；白天安排固定的担忧时间，减少上床后反刍。")

    return sanitize_response_text(
        (
        f"先给你最有用的结论：{findings[0]}。"
        f"与你问题最相关的已知信息：{retrieved}。"
        f"{profile}。"
        )
    )


def generate_sleep_response(question: str) -> str:
    question = contextualize_question(question)
    trained_answer = get_trained_qa_answer(question)
    if trained_answer:
        return sanitize_response_text(trained_answer)
    direct_data_answer = answer_from_known_data(question)
    if direct_data_answer:
        return direct_data_answer

    normalized_q = _normalize_text(question)
    if any(key in normalized_q for key in ["你是谁", "你是什么", "介绍你自己", "自我介绍"]):
        return "我是你的 私人睡眠管家，你可以咨询关于睡眠问题。"

    api_key = get_deepseek_api_key()
    if not api_key:
        return _fallback_sleep_response(question)

    sleep_context = get_sleep_context()
    chart_context = get_chart_context()
    feed_context = get_feed_context()
    qa_context = get_trained_qa_context(top_k=3)
    dialogue_context = get_recent_dialogue_context()
    retrieved_evidence = get_retrieved_feed_evidence(question, top_k=3)
    findings = get_personalized_findings()
    feed_profile = get_user_feed_profile()
    system_prompt = build_sleep_system_prompt()
    user_prompt = build_sleep_user_prompt(
        question=question,
        sleep_context=sleep_context,
        chart_context=chart_context,
        feed_profile=feed_profile,
        retrieved_evidence=retrieved_evidence,
        findings=findings,
        dialogue_context=dialogue_context,
        qa_context=qa_context,
    )
    recent_assistant_replies = get_recent_assistant_replies(limit=3)

    memory = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.chat_messages[-10:]
        if m["role"] in {"user", "assistant"}
    ]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": f"补充资料总览：{feed_context}"},
        *memory,
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = requests.post(
            f"{DEEPSEEK_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": DEEPSEEK_MODEL, "messages": messages, "temperature": 0.4},
            timeout=25,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
        if not content:
            return _fallback_sleep_response(question)
        simplified = sanitize_response_text(content.replace("##", "").replace("**", "").strip())

        if is_repetitive_reply(simplified, recent_assistant_replies, threshold=0.8):
            anti_repeat_messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "system",
                    "content": (
                        "你上一版回答与近期回复过于相似。请改写为新的表达结构："
                        "1句问题理解 + 2-3条不同角度建议；"
                        "避免重复短语、避免复用同一句开头。"
                    ),
                },
                *memory,
                {"role": "user", "content": user_prompt},
            ]
            retry_response = requests.post(
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": DEEPSEEK_MODEL, "messages": anti_repeat_messages, "temperature": 0.75},
                timeout=25,
            )
            retry_response.raise_for_status()
            retry_data = retry_response.json()
            retry_content = retry_data["choices"][0]["message"]["content"].strip()
            if retry_content:
                simplified = sanitize_response_text(
                    retry_content.replace("##", "").replace("**", "").strip()
                )

        return simplified
    except requests.RequestException:
        return sanitize_response_text(_fallback_sleep_response(question))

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
        st.session_state.last_prediction = {
            "score": float(result["score"]),
            "label": LABEL_MAP.get(result["label"], result["label"]),
            "explanation": result.get("explanation", ""),
            "suggestions": result.get("suggestions", []),
        }
        st.session_state.latest_importance = result.get("importance", {})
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
            st.altair_chart(feature_chart, width="stretch")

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
    st.session_state.last_prediction = None
    st.session_state.latest_importance = {}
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
            st.altair_chart(trend_chart, width="stretch")
        else:
            st.info("暂无可绘制的评分数据。")
    else:
        st.info("先提交至少一条记录。")

with right:
    st.subheader("历史记录")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history).rename(columns=RECORD_COLUMN_MAP)
        st.dataframe(history_df, width="stretch")
    else:
        st.info("暂无历史数据。")


assistant_count = sum(
    1 for msg in st.session_state.chat_messages if msg.get("role") == "assistant"
)
if st.session_state.chat_open:
    st.session_state.last_seen_assistant_count = assistant_count
unread_count = max(0, assistant_count - st.session_state.last_seen_assistant_count)

components.html(
    f"""
<div id="sleepai-fab-root"></div>
<script>
(function() {{
  const doc = window.parent.document;
  const win = window.parent;
  const FAB_ID = "sleepai-draggable-fab";
  const STYLE_ID = "sleepai-draggable-fab-style";
  const POS_KEY = "sleepai_fab_pos_v1";
  const chatOpen = {"true" if st.session_state.chat_open else "false"};
  const unreadCount = {int(unread_count if not st.session_state.chat_open else 0)};
  const fabSize = 62;
  const margin = 18;
  const clickThreshold = 5;
  const snapDurationMs = 180;

  if (!doc.getElementById(STYLE_ID)) {{
    const style = doc.createElement("style");
    style.id = STYLE_ID;
    style.innerHTML = `
      #${{FAB_ID}} {{
        position: fixed;
        width: 62px;
        height: 62px;
        border-radius: 50%;
        background: linear-gradient(135deg, #4f8dfd, #7b5cff);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        font-weight: 700;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42);
        cursor: grab;
        user-select: none;
        z-index: 9999;
        transition: transform 0.18s ease, box-shadow 0.2s ease, border-radius 0.2s ease, width 0.2s ease;
        overflow: visible;
        touch-action: none;
        pointer-events: auto;
      }}
      #${{FAB_ID}}:hover {{
        transform: scale(1.08);
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.5);
      }}
      #${{FAB_ID}}.dragging {{
        cursor: grabbing;
        transform: scale(1.03);
        transition: none;
      }}
      #${{FAB_ID}} .sleepai-fab-icon {{
        pointer-events: none;
      }}
      #${{FAB_ID}} .sleepai-fab-badge {{
        position: absolute;
        top: -4px;
        right: -4px;
        min-width: 20px;
        height: 20px;
        border-radius: 999px;
        padding: 0 5px;
        background: #ff4d4f;
        color: #fff;
        font-size: 11px;
        line-height: 20px;
        text-align: center;
        border: 2px solid #0b1020;
        box-sizing: border-box;
        display: none;
      }}
      #${{FAB_ID}}.has-unread .sleepai-fab-badge {{
        display: block;
      }}
      #${{FAB_ID}}.expanding {{
        width: 300px;
        border-radius: 18px;
        transform: scale(1.0);
      }}
      #${{FAB_ID}}.clicked {{
        transform: scale(0.95);
      }}
      #${{FAB_ID}}::after {{
        content: "";
        position: absolute;
        inset: 0;
        border-radius: 50%;
        background: rgba(255,255,255,0.16);
        transform: scale(0);
        opacity: 0;
        pointer-events: none;
      }}
      #${{FAB_ID}}.ripple::after {{
        animation: sleepaiRipple 320ms ease-out;
      }}
      @keyframes sleepaiRipple {{
        0% {{ transform: scale(0.2); opacity: 0.5; }}
        100% {{ transform: scale(1.5); opacity: 0; }}
      }}
    `;
    doc.head.appendChild(style);
  }}

  let fab = doc.getElementById(FAB_ID);
  if (!fab) {{
    fab = doc.createElement("div");
    fab.id = FAB_ID;
    fab.innerHTML = `<span class="sleepai-fab-icon">🤖 AI</span><span class="sleepai-fab-badge" id="sleepai-fab-badge"></span>`;
    doc.body.appendChild(fab);
  }}

  const badge = doc.getElementById("sleepai-fab-badge");
  if (unreadCount > 0) {{
    fab.classList.add("has-unread");
    badge.textContent = unreadCount > 99 ? "99+" : String(unreadCount);
  }} else {{
    fab.classList.remove("has-unread");
    badge.textContent = "";
  }}

  function clamp(v, min, max) {{
    return Math.max(min, Math.min(max, v));
  }}

  function getViewport() {{
    return {{
      w: win.innerWidth || doc.documentElement.clientWidth,
      h: win.innerHeight || doc.documentElement.clientHeight
    }};
  }}

  function applyPosition(x, y) {{
    const vp = getViewport();
    const maxX = vp.w - fabSize - margin;
    const maxY = vp.h - fabSize - margin;
    const nx = clamp(x, margin, maxX);
    const ny = clamp(y, margin, maxY);
    fab.style.left = nx + "px";
    fab.style.top = ny + "px";
    fab.style.right = "auto";
    fab.style.bottom = "auto";
  }}

  function savePosition() {{
    try {{
      const left = parseFloat(fab.style.left || "0");
      const top = parseFloat(fab.style.top || "0");
      win.localStorage.setItem(POS_KEY, JSON.stringify({{ left, top }}));
    }} catch (e) {{}}
  }}

  function loadPosition() {{
    try {{
      const raw = win.localStorage.getItem(POS_KEY);
      if (!raw) return null;
      const pos = JSON.parse(raw);
      if (typeof pos.left !== "number" || typeof pos.top !== "number") return null;
      return pos;
    }} catch (e) {{
      return null;
    }}
  }}

  const initial = loadPosition();
  if (initial) {{
    applyPosition(initial.left, initial.top);
  }} else {{
    const vp = getViewport();
    applyPosition(vp.w - fabSize - margin, vp.h - fabSize - 90);
  }}

  let dragging = false;
  let didDrag = false;
  let startX = 0;
  let startY = 0;
  let originLeft = 0;
  let originTop = 0;

  function getPoint(ev) {{
    if (ev.touches && ev.touches[0]) {{
      return {{ x: ev.touches[0].clientX, y: ev.touches[0].clientY }};
    }}
    return {{ x: ev.clientX, y: ev.clientY }};
  }}

  function onStart(ev) {{
    const p = getPoint(ev);
    dragging = true;
    didDrag = false;
    startX = p.x;
    startY = p.y;
    originLeft = parseFloat(fab.style.left || "0");
    originTop = parseFloat(fab.style.top || "0");
    fab.classList.add("dragging");
  }}

  function onMove(ev) {{
    if (!dragging) return;
    const p = getPoint(ev);
    const dx = p.x - startX;
    const dy = p.y - startY;
    const movedDistance = Math.hypot(dx, dy);
    if (movedDistance >= clickThreshold) {{
      didDrag = true;
      applyPosition(originLeft + dx, originTop + dy);
      ev.preventDefault();
    }}
  }}

  function snapToEdge() {{
    const vp = getViewport();
    const left = parseFloat(fab.style.left || "0");
    const top = parseFloat(fab.style.top || "0");
    const centerX = left + fabSize / 2;
    const snapLeft = centerX < vp.w / 2 ? margin : (vp.w - fabSize - margin);
    fab.style.transition = `left ${{snapDurationMs}}ms ease, top ${{snapDurationMs}}ms ease, transform 0.18s ease, box-shadow 0.2s ease`;
    applyPosition(snapLeft, top);
    savePosition();
    win.setTimeout(() => {{
      fab.style.transition = "transform 0.18s ease, box-shadow 0.2s ease, border-radius 0.2s ease, width 0.2s ease";
    }}, snapDurationMs + 30);
  }}

  function toggleChat() {{
    const url = new URL(win.location.href);
    const targetOpen = !chatOpen;
    fab.classList.add("clicked");
    fab.classList.add("ripple");
    fab.classList.add("expanding");
    win.setTimeout(() => {{
      url.searchParams.set("ai_chat", targetOpen ? "1" : "0");
      win.location.search = url.search;
    }}, 180);
  }}

  function onEnd(ev) {{
    if (!dragging) return;
    dragging = false;
    fab.classList.remove("dragging");
    if (didDrag) {{
      snapToEdge();
    }} else {{
      toggleChat();
    }}
    win.setTimeout(() => {{
      fab.classList.remove("clicked");
      fab.classList.remove("ripple");
    }}, 360);
  }}

  fab.onmousedown = onStart;
  doc.addEventListener("mousemove", onMove, true);
  doc.addEventListener("mouseup", onEnd, true);

  fab.addEventListener("touchstart", onStart, {{ passive: false }});
  doc.addEventListener("touchmove", onMove, {{ passive: false, capture: true }});
  doc.addEventListener("touchend", onEnd, {{ passive: false, capture: true }});

  win.addEventListener("resize", () => {{
    const left = parseFloat(fab.style.left || "0");
    const top = parseFloat(fab.style.top || "0");
    applyPosition(left, top);
    savePosition();
  }});
}})();
</script>
""",
    height=0,
)

if st.session_state.chat_open:
    st.markdown(
        """
        <style>
        div[data-testid="stVerticalBlock"]:has(#sleepai-chat-popup-anchor) {
            position: fixed;
            right: 22px;
            bottom: 96px;
            width: min(420px, calc(100vw - 28px));
            max-height: min(78vh, 760px);
            overflow-y: auto;
            padding: 10px 12px 12px 12px;
            border-radius: 16px;
            background: rgba(11, 16, 32, 0.97);
            border: 1px solid rgba(123, 92, 255, 0.35);
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.5);
            z-index: 2147483645;
            animation: sleepaiChatOpen 220ms ease-out;
        }
        div[data-testid="stVerticalBlock"]:has(#sleepai-chat-popup-anchor) [data-testid="stChatMessage"] {
            border-radius: 10px;
            padding: 6px 8px;
        }
        @keyframes sleepaiChatOpen {
            from { opacity: 0; transform: scale(0.86) translateY(16px); transform-origin: bottom right; }
            to { opacity: 1; transform: scale(1) translateY(0); transform-origin: bottom right; }
        }
        @media (max-width: 768px) {
            div[data-testid="stVerticalBlock"]:has(#sleepai-chat-popup-anchor) {
                right: 10px;
                left: 10px;
                bottom: 84px;
                width: auto;
                max-height: 74vh;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container():
        st.markdown('<div id="sleepai-chat-popup-anchor"></div>', unsafe_allow_html=True)
        head_col1, head_col2, head_col3 = st.columns([6, 1, 1])
        with head_col1:
            st.subheader("SleepAI 问答助手")
        with head_col2:
            if st.button("清空聊天记录", use_container_width=True):
                st.session_state.chat_messages = [
                    {
                        "role": "assistant",
                        "content": "你好，我是你的私人睡眠管家。你可以咨询关于睡眠问题，例如失眠、作息、午睡、咖啡因、打鼾和睡前习惯。",
                    }
                ]
                st.session_state.sleep_feed_notes = []
                st.session_state.adjust_round = 0
                st.rerun()
        with head_col3:
            if st.button("关闭", use_container_width=True):
                st.session_state.chat_open = False
                st.query_params["ai_chat"] = "0"
                st.rerun()

        st.caption("输入你的睡眠问题，我会给出专业建议。")
        with st.expander("投喂更多数据（提升回答准确度）", expanded=False):
            feed_text = st.text_area(
                "可粘贴你的补充信息（例如：作息习惯、近期压力、既往问题、医生建议）",
                key="feed_text_input",
                height=100,
            )
            uploaded_files = st.file_uploader(
                "或上传 txt/md/csv 资料（可多选）",
                type=["txt", "md", "csv"],
                accept_multiple_files=True,
            )
            add_col1, add_col2 = st.columns([1, 1])
            with add_col1:
                if st.button("添加到AI记忆", use_container_width=True):
                    if feed_text and feed_text.strip():
                        text_raw = feed_text.strip()
                        st.session_state.sleep_feed_notes.append(f"{USER_NOTE_PREFIX} {text_raw}")
                        qa_added = _add_qa_training_samples(_parse_qa_pairs(text_raw))
                        if qa_added:
                            st.session_state.sleep_feed_notes.append(
                                f"{QA_NOTE_PREFIX} 新增问答样本 {qa_added} 条"
                            )
                            st.success(f"已添加文本资料，并提取问答样本 {qa_added} 条。")
                        else:
                            st.success("已添加文本资料。")
                    if uploaded_files:
                        added_count = 0
                        qa_total_added = 0
                        for file in uploaded_files:
                            content = file.read().decode("utf-8", errors="ignore").strip()
                            if content:
                                st.session_state.sleep_feed_notes.append(
                                    f"{USER_NOTE_PREFIX} {file.name}: {content[:1200]}"
                                )
                                qa_added = _add_qa_training_samples(_parse_qa_pairs(content))
                                qa_total_added += qa_added
                                added_count += 1
                        if added_count:
                            if qa_total_added:
                                st.session_state.sleep_feed_notes.append(
                                    f"{QA_NOTE_PREFIX} 文件新增问答样本 {qa_total_added} 条"
                                )
                                st.success(
                                    f"已添加 {added_count} 份文件资料，并提取问答样本 {qa_total_added} 条。"
                                )
                            else:
                                st.success(f"已添加 {added_count} 份文件资料。")
                    if (not feed_text or not feed_text.strip()) and not uploaded_files:
                        st.info("请先输入文本或上传文件。")
            with add_col2:
                if st.button("清空投喂资料", use_container_width=True):
                    st.session_state.sleep_feed_notes = []
                    st.session_state.qa_training_samples = []
                    st.session_state.expert_knowledge_loaded = False
                    st.success("已清空投喂资料。")

            if st.button("一键注入睡眠知识库", use_container_width=True):
                if not st.session_state.expert_knowledge_loaded:
                    st.session_state.sleep_feed_notes.extend(
                        [f"{KB_NOTE_PREFIX} {item}" for item in SLEEP_EXPERT_KNOWLEDGE]
                    )
                    st.session_state.expert_knowledge_loaded = True
                    st.success("已注入内置睡眠知识库，可直接继续提问。")
                else:
                    st.info("睡眠知识库已注入，无需重复添加。")

            if st.session_state.sleep_feed_notes:
                st.caption(
                    f"当前已投喂 {len(st.session_state.sleep_feed_notes)} 条资料；"
                    f"问答训练样本 {len(st.session_state.qa_training_samples)} 条。"
                )

        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        user_question = st.chat_input("例如：最近总是凌晨2点才睡着怎么办？")
        if user_question:
            st.session_state.chat_messages.append({"role": "user", "content": user_question})
            assistant_reply = generate_sleep_response(user_question)
            st.session_state.chat_messages.append(
                {"role": "assistant", "content": assistant_reply}
            )
            st.rerun()
else:
    open_col1, open_col2, open_col3 = st.columns([7, 2, 1.5])
    with open_col3:
        if st.button("打开AI助手", key="open_ai_assistant_fallback", use_container_width=True):
            st.session_state.chat_open = True
            st.query_params["ai_chat"] = "1"
            st.rerun()
