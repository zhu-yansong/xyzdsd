# SleepAI

AI-driven sleep quality analysis and personalized intervention system.

## 1. Project定位

核心目标不是“记账式记录睡眠”，而是形成闭环：

- 为什么你最近睡不好（可解释分析）
- 怎么优化你的行为（个性化建议）

## 2. 架构设计（四层）

- 数据层：作息、行为、环境、主观满意度
- 特征层：睡眠时长、入睡偏移、规律性、睡前刺激指数等
- 模型层：基础可用随机森林回归（输出0-100评分）
- 输出层：评分 + 趋势可视化 + 特征影响 + 干预建议

## 3. 技术栈

- 后端：FastAPI + scikit-learn
- 前端：Streamlit
- 数据处理：pandas + numpy

## 4. 快速启动

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

启动后端：

```bash
uvicorn backend.app:app --reload
```

启动前端（新终端）：

```bash
streamlit run frontend/app.py
```

## 5. API说明

- `GET /health`：服务健康检查
- `POST /predict`：给定当前数据 + 历史数据，输出评分/解释/建议
- `POST /train`：用历史记录训练随机森林模型（建议至少8条）
- 训练逻辑包含 `Sleep-Critical` 加权：严重睡眠不足样本权重更高

## 6. 可拓展方向

- 个性化建模：用户级模型参数或分群模型
- 风险预测：连续低分失眠风险预警
- Sleep-Critical Loss：对严重睡眠不足样本加权
- SHAP解释：替代基础特征重要性

## 7. 前端使用建议（演示更稳定）

- 先点击“一键生成20条示例数据”
- 再点击“用当前历史训练模型”
- 最后修改单条输入并点击“记录并预测”
