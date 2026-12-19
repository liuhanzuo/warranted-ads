# Warranted Ads: Credible Communication for Market-Based Multi-Agent Credit Assignment

担保广告：市场化多智能体信用分配中的可信通信。

- 完整研究文档（中文）：[docs/research_report.md](docs/research_report.md)
- 论文（NeurIPS 2025 格式，匿名）：[paper/main.pdf](paper/main.pdf)，源文件 [paper/main.tex](paper/main.tex)
- 代码与复现说明：[marl/README.md](marl/README.md)

Agents that coordinate on a plan before acting can advertise their private competence. Under self-interested training the
ads become cheap talk; under team rewards the gradient reaching each message vanishes exponentially in the number of
agents. Warranted ads settle every claim with a centered proper scoring rule, on the agent's real outcome or on a
counterfactual audit. In a route-coordination benchmark with 3 to 48 learning agents (more than 9,000 training runs),
audited warranted ads capture 96–101% of the oracle's coordination value up to 24 agents, while team-reward and
difference-reward training capture none from 24 agents on. With LoRA ad heads on Qwen2.5-0.5B-Instruct, audited
warranties raise the share of optimal plans from 56% to 97%; cheap ads reach 71–73%.

| Directory | Contents |
|---|---|
| `paper/` | LaTeX sources, generated tables and figures, compiled PDF |
| `marl/` | Environment, trainer, sweeps, LLM ad heads, analysis scripts, all run logs (`results/`) |
| `p0_sim/` | Preliminary toy simulations (E1–E4) |
| `proposals/` | Research proposals, ideation summary, P0 report |
| `insightpro_runs/` | Final outputs of the 10 ideation runs |
| `docs/` | Full research report (Chinese) |
