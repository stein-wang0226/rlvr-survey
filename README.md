# RLVR 后训练全景调研合集 (2025–2026 H2)

> **Unified Monograph Portal (GitHub Pages)**: [https://stein-wang0226.github.io/rlvr-survey/](https://stein-wang0226.github.io/rlvr-survey/)

本仓库合并收录了关于 **大模型可验证奖励强化学习（RLVR）与 Agentic Post-Training** 的上下两部完整技术调研专著，共用一套全量本地化的 KaTeX 公式字体与 Highlight.js 静态资源（零外部 CDN 依赖，离线与国内网络秒开）：

## 合集目录与在线直达

1. **[合集总门户 (`index.html`)](https://stein-wang0226.github.io/rlvr-survey/)**
   - 上下篇全生命周期逻辑衔接架构图与 30+ 代表性算法/旗舰模型跨篇检索索引。
2. **[上篇：RLVR 探索瓶颈、零方差陷阱与跨能力断层轨迹合成全景调研 (`exploration.html`)](https://stein-wang0226.github.io/rlvr-survey/exploration.html)**
   - 无 Critic 组相对优化（GRPO）中的 **零方差梯度死锁** 与 **`Pass@1` vs `Pass@k` 倒挂机制**；
   - 五大主流破冰路线：优化器控熵（`DAPO` / `GSPO` / `CISPO` / `ProRL`）、动态前沿课程（`AdaRFT` / `DARS`）、全错负样本挖掘（`NSR` / `RL-ZVP` / `PKPO`）、树状过程信度（`VinePPO` / `TreeRPO` / `SRaR`）；
   - 弱模型解难题时 **外部 Hint 的两层因果污染机制**、物理 KV 截断、局部轨迹修复（Trajectory Repair）与同策略蒸馏（`LUFFY` / `ROSD` / `CoTrek`）。
3. **[下篇：2026 下半年最新 RLVR 奖励设计与后训练范式深度调研报告 (`reward-design.html`)](https://stein-wang0226.github.io/rlvr-survey/reward-design.html)**（附 Markdown 原稿 `rlvr-reward-design-2026h2-report.md`）
   - **2026 H2 六大旗舰拆解**：**DeepSeek-V4 / V4.1**（Actor-Judge 同体自演进 GRM + 全词表多教师 OPD + 动态深思剪枝）、**Kimi K3 / K3.1 Pro**（1M 持久化沙箱同步 + 多档思考预算 + 评测感知攻防）、**MiniMax-M4**（Forge V2 28 专家轨并行 RL + *Mill* 捷径审计 + MOPD）、**Seed-2.0**（事后技能自蒸馏）、**GLM-5/5.2**（异步切片下 Critic 回归）、**Qwen GSPO**；
   - **年末自蒸馏归因与沙箱安全**：`VALVE` / `ADRS` / `AgentOPSD` 回报门控事后特权自蒸馏 PyTorch 实现，以及 Harbor / Terminal-Bench 防“评测感知（Evaluation Awareness）”加固脚本。

## 本地预览

```bash
python3 -m http.server 8000
# 浏览器访问 http://localhost:8000
```
