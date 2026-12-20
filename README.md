# RLVR 探索瓶颈、零方差陷阱与弱模型轨迹合成全景调研 (2025–2026)

> **Panorama Survey & Technical Report**: *Overcoming the RLVR Exploration Bottleneck, Zero-Variance Trap, and Hint-Induced Distribution Shift in Reasoning LLMs*

一份自包含、零外部 CDN 依赖的学术调研与方法论报告（内置本地化 KaTeX 数学公式渲染、矢量架构图与算法对比矩阵）。

## 核心议题

1. **底层物理瓶颈解剖**：无 Critic 组相对策略优化（GRPO）中的 **零方差梯度死锁（Zero-Variance Null-Gradient）** 与 **早期熵坍缩 / `Pass@k` 倒挂悖论（Sharpening vs. Expanding）**。
2. **客观全局五大主流技术路线（2025–2026）**：
   - **路线 1（优化器几何与精准控熵）**：`DAPO (Clip-Higher)`、`GSPO (Qwen3)`、`CISPO (MiniMax-M1)`、`Clip-Cov / KL-Cov`、`High-Entropy Minority Tokens`、`ProRL`
   - **路线 2（动态采样与自适应前沿课程）**：`Dynamic Sampling`、`AdaRFT`、`DARS`
   - **路线 3（零方差负样本挖掘与 `Pass@k` 直接优化）**：`NSR`、`NGRPO`、`RL-ZVP (ICLR 2026)`、`PKPO`
   - **路线 4（奖励稠密化与无 PRM 树状信度分配）**：`VinePPO (ICML 2025)`、`TreeRPO`、`RaR / SRaR (NeurIPS 2026)`
   - **路线 5（跨能力断层破冰：前缀引导、混合策略与同策略局部蒸馏）**：`R3`、`BREAD`、`Prefix-RFT`、`Scaf-GRPO`、`HINT / HATCH`、`LUFFY`、`Qwen3 OPD / SDFT`、`ROSD`、`CoTrek (NeurIPS 2026)`
3. **专题深潜**：弱模型解难题时 **Hint 对后续轨迹的两层因果污染机制**，以及结构物理截断、局部错误边界修复改写（Trajectory Repair）、高困惑度跳步搭桥与概率比门控（$\Delta_t$ Gate）。

## 本地预览

直接用浏览器打开 `index.html`，或启动任意本地静态服务：

```bash
python3 -m http.server 8000
# 访问 http://localhost:8000
```
