# RLVR 后训练全景调研合集 (2025–2026 H2)

> **Unified Monograph Portal (GitHub Pages)**: [https://stein-wang0226.github.io/rlvr-survey/](https://stein-wang0226.github.io/rlvr-survey/)

本仓库合并收录了关于 **大模型可验证奖励强化学习（RLVR）与 Agentic Post-Training** 的上下两部完整技术调研专著，共用一套全量本地化的 KaTeX 公式字体与 Highlight.js 静态资源（零外部 CDN 依赖，离线与国内网络秒开）：

## 合集目录与在线直达

1. **[合集总门户 (`index.html`)](https://stein-wang0226.github.io/rlvr-survey/)**
   - 端到端 RLVR 研发实施六步 SOP 泳道图与 40 项代表性算法/旗舰模型跨卷检索索引。
2. **[上篇：弱模型解难题中的 Hint 引导方式、轨迹污染问题与去偏移方法调研 (`exploration.html`)](https://stein-wang0226.github.io/rlvr-survey/exploration.html)**
   - **核心焦点**：弱模型解难题时 **Hint 的五种主流注入方式与工业界常用边界**、**Hint 污染后续 CoT 引发分布偏移的四大病症（KV 注意力泄漏与无动机 Oracle 跳步）**，以及**采样物理截断、$\Delta_t$ 惊喜度局部搭桥改写、重要性采样静音与五步交互式去污染 SOP**（`R3 / BREAD / LUFFY / ROSD / CoTrek / OPD`）；
   - **客观全局坐标**：无 Critic 组相对优化（GRPO）中的 **零方差梯度死锁** 与 **`Pass@1` vs `Pass@k` 倒挂机制**，以及无需外部 Hint 的四大原生破冰路线（`DAPO / GSPO / CISPO / ProRL`、`AdaRFT / DARS`、`NSR / RL-ZVP / PKPO`、`VinePPO / TreeRPO / SRaR`）。
3. **[下篇：RLVR 奖励设计与在线蒸馏归因 (`reward-design.html`)](https://stein-wang0226.github.io/rlvr-survey/reward-design.html)**（附 Markdown 原稿 `rlvr-reward-design-2026h2-report.md`）
   - **`0/1` vs 悬崖部分分（Cliff Bonus）vs 在线分布蒸馏**：Harbor 生信沙箱四轨迹交互式配对算例，揭示线性通过率诱发空壳刷分与 GRPO 极小标准差百倍放大机制；
   - **四大主流奖励选型决策路由 SOP** 与肿瘤临床开放域原子二值清单（`RaR / SRaR`）正反案例；
   - **2026 H2 六大旗舰分轨蒸馏架构**：**DeepSeek-V4 / V4.1**（同体自演进 GRM + 全词表多教师 OPD + 动态深思剪枝）、**Kimi K3 / K3.1 Pro**（1M 持久化沙箱同步 + 多档思考预算 + 评测感知攻防）、**MiniMax-M4**（Forge V2 28 专家轨并行 RL + *Mill* 捷径审计 + MOPD）、**Seed-2.0**（事后技能自蒸馏）、**GLM-5/5.2**（异步切片下 Critic 回归）、**Qwen GSPO**；
   - **Harbor / Terminal-Bench 五阶段防越狱验收交互式 SOP** 与 `VALVE` / `ADRS` 回报门控事后特权自蒸馏 PyTorch 实现。

## 本地预览

```bash
python3 -m http.server 8000
# 浏览器访问 http://localhost:8000
```
