# 실행 한 번으로 포트폴리오용 고해상도(220 DPI) 그래프 4장 생성 -> ./assets/
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("assets", exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_GRAY   = "#94A3B8"
C_RED    = "#EF4444"
C_BLUE   = "#3B82F6"
C_INDIGO = "#6366F1"
C_GREEN  = "#10B981"
C_AMBER  = "#F59E0B"
C_DARK   = "#334155"

# ------------------------------------------------------------------
# [0] 메인 리드미 상단 배너: 1·2·3탄 한눈에 요약 (fig0_series_overview.png)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
fig.patch.set_facecolor("white")

# Panel 1: Part 1 (vs 7B Avg %)
ax = axes[0]
labels = ["3.66B\n(Depth+Width)", "5.15B\nSoup-AWQ", "5.15B\nGRPO (BF16)", "Qwen2.5-7B\n(Teacher)"]
vals   = [28.5, 84.5, 87.6, 100.0]
colors = [C_RED, C_BLUE, C_GREEN, C_DARK]
bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor="white", linewidth=1)
ax.set_ylim(0, 118)
ax.set_ylabel("vs 7B Avg (%)")
ax.set_title("Part 1: Pruning & GRPO Quality")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax.annotate("Ko-Judge 86.0%\n(> 7B 82.5%)", xy=(2, 87.6), xytext=(1.05, 103),
            ha="center", fontsize=8.5, color="#047857", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2))

# Panel 2: Part 2 (L4 Speedup)
ax = axes[1]
groups = ["AWQ (B=1)", "AWQ (B=4)", "GRPO (B=1)", "GRPO (B=4)"]
x = np.arange(len(groups))
w = 0.27
b_base = ax.bar(x - w, [1.00, 1.00, 1.00, 1.00], width=w, label="Baseline", color=C_GRAY)
b_r1   = ax.bar(x,     [1.98, 2.02, 2.76, 2.81], width=w, label="Route 1 (8L/12L)", color=C_BLUE)
b_r2   = ax.bar(x + w, [2.18, 2.26, 3.09, 3.22], width=w, label="Route 2 (EAGLE-3)", color=C_INDIGO)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylim(0, 3.85)
ax.set_ylabel("Speedup (x) on L4")
ax.set_title("Part 2: Lossless Speculative Decoding")
ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
for bars_grp in (b_r1, b_r2):
    for b in bars_grp:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.06, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

# Panel 3: Part 3 (Agentic RAG Overall %)
ax = axes[2]
p3_lbl = ["Base\nNoTool", "1-Turn\nRAG", "V2 SFT\n(k=2)", "V3 GRPO\n(k=2)"]
p3_val = [13.0, 61.0, 68.0, 69.9]
p3_col = [C_GRAY, C_AMBER, C_BLUE, C_GREEN]
bars = ax.bar(p3_lbl, p3_val, color=p3_col, width=0.58, edgecolor="white", linewidth=1)
ax.set_ylim(0, 86)
ax.set_ylabel("Overall Accuracy (%)")
ax.set_title("Part 3: MCP Agentic RAG (269 eval)")
for b, v in zip(bars, p3_val):
    ax.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax.annotate("+56.9%p vs Base", xy=(3, 69.9), xytext=(1.5, 79),
            ha="center", fontsize=8.8, color="#047857", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2))

fig.suptitle("End-to-End Korean On-Premise LLM Optimization Series (5.15B + EAGLE-3 + MCP Agentic RAG)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("assets/fig0_series_overview.png", dpi=220, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# [1] 1탄 상세: 경량화 보존율 & Ko-Judge 7B 추월 (fig1_part1_quality.png)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# Panel A: vs 7B Avg horizontal bar
models_p1 = [
    "3.66B-kd-AWQ",
    "M-Prometheus-3B",
    "5.15B-grpo-AWQ",
    "Qwen2.5-3B-Inst",
    "5.15B-soup-AWQ (8GB)",
    "5.15B-grpo (BF16)",
    "Qwen3-4B-Inst",
    "Qwen2.5-7B-Inst",
]
scores_p1 = [28.5, 81.2, 83.2, 83.3, 84.5, 87.6, 96.2, 100.0]
cols_p1   = [C_RED, C_GRAY, C_BLUE, C_GRAY, C_INDIGO, C_GREEN, C_GRAY, C_DARK]
ax = axes[0]
bars = ax.barh(models_p1, scores_p1, color=cols_p1, height=0.64)
ax.set_xlim(0, 114)
ax.set_xlabel("vs Qwen2.5-7B Average (%)")
ax.set_title("Part 1-A: Quality Preservation (850 eval)")
for b, v in zip(bars, scores_p1):
    ax.text(v + 1.5, b.get_y() + b.get_height()/2, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

# Panel B: Ko-Judge
j_models = ["Qwen2.5-3B", "Qwen3-4B", "Qwen2.5-7B", "5.15B-soup\n(AWQ)", "5.15B-grpo\n(AWQ)", "5.15B-grpo\n(BF16)"]
j_scores = [69.5, 82.0, 82.5, 82.5, 85.5, 86.0]
j_cols   = [C_GRAY, C_GRAY, C_DARK, C_INDIGO, C_BLUE, C_GREEN]
ax = axes[1]
bars = ax.bar(j_models, j_scores, color=j_cols, width=0.58)
ax.axhline(82.5, color=C_RED, linestyle="--", linewidth=1.3, label="Original 7B (82.5%)")
ax.set_ylim(55, 94)
ax.set_ylabel("Ko-Judge Accuracy (%)")
ax.set_title("Part 1-B: Ko-Judge Unseen 200 (Beats 7B!)")
ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)
for b, v in zip(bars, j_scores):
    ax.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/fig1_part1_quality.png", dpi=220, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# [2] 2탄 상세: L4 무손실 가속 & 16-bit > 4-bit 역전 & G4 범용성 (fig2_part2_speedup.png)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

# Panel A: L4 Absolute TPS (16-bit GRPO + EAGLE-3 beats 4-bit AWQ Base!)
ax = axes[0]
tps_labels = ["AWQ Base\n(4-bit)", "GRPO + EAGLE-3\n(16-bit BF16)", "AWQ + EAGLE-3\n(4-bit)"]
x = np.arange(len(tps_labels))
w = 0.34
b1_vals = [72.0, 83.6, 156.8]
b4_vals = [197.8, 248.3, 446.4]
bar1 = ax.bar(x - w/2, b1_vals, width=w, label="Batch=1 TPS", color=C_BLUE)
bar4 = ax.bar(x + w/2, b4_vals, width=w, label="Batch=4 TPS", color=C_INDIGO)
ax.set_xticks(x); ax.set_xticklabels(tps_labels)
ax.set_ylim(0, 520)
ax.set_ylabel("Tokens / sec (L4 GPU, 850 eval)")
ax.set_title("Part 2-A: 16-bit GRPO + EAGLE-3 Beats 4-bit Base")
ax.legend(loc="upper left", frameon=True, facecolor="white")
for bars_g in (bar1, bar4):
    for b in bars_g:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 7, f"{h:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.annotate("16-bit faster\nthan 4-bit Base!", xy=(1 + w/2, 248.3), xytext=(0.55, 340),
            ha="center", fontsize=8.8, color="#4338CA", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#4338CA", lw=1.2))

# Panel B: G4 20-prompt Route 1 Cross-Model Speedup
ax = axes[1]
g4_lbls = ["AWQ\n(orig 24L K=5)", "AWQ\n(8L+FP8 K=3)", "GRPO\n(orig 24L K=5)", "GRPO\n(12L K=5)", "Qwen2.5-7B\n(12L K=5)"]
g4_sp   = [1.03, 1.63, 1.68, 2.14, 1.98]
g4_cols = [C_GRAY, C_BLUE, C_GRAY, C_GREEN, C_AMBER]
bars = ax.bar(g4_lbls, g4_sp, color=g4_cols, width=0.58)
ax.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.2, label="Baseline (1.00x)")
ax.set_ylim(0, 2.55)
ax.set_ylabel("Batch=1 Speedup (x) on G4")
ax.set_title("Part 2-B: Route 1 Generality & Pruning Gain (G4)")
ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
for b, v in zip(bars, g4_sp):
    ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/fig2_part2_speedup.png", dpi=220, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# [3] 3탄 상세: Agentic RAG 단계별 진화 & 태스크별 비교 (fig3_part3_agentic_rag.png)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9))

# Panel A: Overall evolution including top_k=4 -> 2 discovery
ax = axes[0]
evo_lbl = ["Base\nNoTool", "1-Turn\nRAG", "V1 SFT\n(k=4)", "V1 SFT\n(k=2)", "V1 GRPO\n(k=2)*", "V2 SFT\n(k=2)", "V3 GRPO\n(k=2)"]
evo_val = [13.0, 61.0, 66.5, 67.7, 68.4, 68.0, 69.9]
evo_col = [C_GRAY, C_AMBER, "#93C5FD", C_BLUE, "#A78BFA", C_INDIGO, C_GREEN]
bars = ax.bar(evo_lbl, evo_val, color=evo_col, width=0.62)
ax.set_ylim(0, 82)
ax.set_ylabel("Overall Accuracy (%)")
ax.set_title("Part 3-A: Iterative Evolution (269 Zero-Leakage)")
for b, v in zip(bars, evo_val):
    ax.text(b.get_x() + b.get_width()/2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax.text(0.02, 0.02, "*V1 GRPO lacked web_search & suffered multi-hop collapse (33.3%)", transform=ax.transAxes, fontsize=7.8, color="#475569")

# Panel B: Task-level breakdown (1-Turn RAG vs V2 SFT vs V3 GRPO)
ax = axes[1]
tasks = ["single_hop", "multi_hop", "search_calc", "pure_calc", "abstain", "no_tool"]
x = np.arange(len(tasks))
w = 0.27
t_rag = [90.0, 49.3, 46.7, 33.3, 85.0, 0.0]
t_sft = [88.6, 46.4, 48.3, 73.3, 85.0, 100.0]
t_v3  = [88.6, 47.8, 55.0, 73.3, 85.0, 100.0]
b1 = ax.bar(x - w, t_rag, width=w, label="1-Turn RAG", color=C_AMBER)
b2 = ax.bar(x,     t_sft, width=w, label="V2 SFT (k=2)", color=C_INDIGO)
b3 = ax.bar(x + w, t_v3,  width=w, label="V3 GRPO (k=2)", color=C_GREEN)
ax.set_xticks(x); ax.set_xticklabels(tasks, rotation=15, ha="right")
ax.set_ylim(0, 118)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Part 3-B: Task-Level Breakdown (All-Green Gain)")
ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)
for b in b3:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46")

plt.tight_layout()
plt.savefig("assets/fig3_part3_agentic_rag.png", dpi=220, bbox_inches="tight")
plt.close()

print("✅ 그래프 4장 생성 완료:", sorted(os.listdir("assets")))