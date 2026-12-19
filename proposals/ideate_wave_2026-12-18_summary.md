# 营销策略 × MPT 出价：InsightPro ideate 10 个运行汇总

> 日期：2026-12-18
> 方法：InsightPro 插件的 `ideate` 协议（单 agent 版），10 个 claude-opus-5-5 agent 并行，每个 agent 聚焦一个营销概念，各产出一个经过查新的 idea。
> 原始交付：`insightpro_runs/2026-12-18-<主题>/`，每个文件夹含 `IDEAS.json`、`IDEA.md`、`SEARCH_LOG.md`。10 个运行都通过了 `check_deliverables.py`，我逐个复核过。
> 本文的分组、排序和建议是我的判断，不是运行本身的结论。

---

## 1. 十个 idea 一览

| # | 主题 | 标题（简称） | 核心问题（InsightPro） | 一句话机制 | 库外最接近的工作 | 运行自评 |
|---|---|---|---|---|---|---|
| 1 | [warranty-bond](../insightpro_runs/2026-12-18-warranty-bond/IDEA.md) | **Warranty-Backed Bids（WBB）** | learning-auctions-pricing-P0123 | 赢家按出价比例托管保证金，k 回合内没有可核验进展就没收；出价因此随能力单调，并且出价训练可以不用反事实分支 | MPT 本身；Economy of Minds（2606.02859）；Gemp et al.（2610.22201） | 有条件正面 |
| 2 | [info-design](../insightpro_runs/2026-12-18-info-design/IDEA.md) | **Know Your Value, Not Your Rival（LBD）** | learning-auctions-pricing-P0127 | 结算不变，只改信息：出价时只给账本认证的自身价值，不给对手出价，广告移到行动阶段；用探针审计对手信息泄漏 | Gemp et al.（2610.22201）；2611.07667（LLM 经济中的信息设计） | 有条件 |
| 3 | [reviews-prediction](../insightpro_runs/2026-12-18-reviews-prediction/IDEA.md) | **Bets, Not Branches** | learning-auctions-pricing-P0127 | 出价附带私有条件预测，平台按公开概率抽查，用逆倾向加权 Brier 分结算；校准后的预测直接生成出价偏好标签，替代反事实回滚 | APSM（2610.33728） | 有条件（取决于同状态下预测的区分度） |
| 4 | [segmentation](../insightpro_runs/2026-12-18-segmentation/IDEA.md) | **Karma-Paced Contestable Markets（KPCM）** | coop-marl-P0058 | 去掉人工角色；只对"被竞争的胜出"收 karma，平台用公开价格水平调速；分配从绝对优势变成比较优势，从而自发分工 | Gemp et al.（2610.22201） | 有条件，中高 |
| 5 | [budget-pacing](../insightpro_runs/2026-12-18-budget-pacing/IDEA.md) | **Paced Brigades** | multi-agent-coordination-P0146、cooperation-norms-P0033 | 分成比例取保留价与次高价中较大者；episode 预算防霸占；对偶影子价给剩余预算定价 | Gemp et al.（2610.22201） | 有条件，中到高 |
| 6 | [quality-score](../insightpro_runs/2026-12-18-quality-score/IDEA.md) | **Audited Ad Rank（AAR）** | learning-auctions-pricing-P0123 | 排序用"分成出价 × 质量分^α"，质量分只来自平台随机抽取的匿名反事实审计；质量加权二价结算；提出激励一致率指标 IAI | Gemp et al.（2610.22201）；2612.12337（12 月 8 日，LLM 广告的质量加权临界价 + 审计） | 有条件，中；新颖性窗口窄 |
| 7 | [brand-reputation](../insightpro_runs/2026-12-18-brand-reputation/IDEA.md) | **Brand Ledgers** | coop-marl-P0058 | 把反事实分支改成"对决"来估计声誉；按 b·exp(λ(μ−kσ)) 保守分配；分出一部分分支预算按 Thompson 抽样给挑战者"免费试用" | AgentLance（2608.23867） | 有条件（取决于 MPT 是否真有锁定） |
| 8 | [bundling](../insightpro_runs/2026-12-18-bundling/IDEA.md) | **Bundle-and-Test** | multi-agent-coordination-P0037 | 联署最多 4 步、可跨 agent 的计划包竞价；与"拆包孪生"分支对比结算，包内成员只拿协同增益 | MPT；AgentLance（2608.23867）；Chang 2020 | 有条件 |
| 9 | [ads-disclosure](../insightpro_runs/2026-12-18-ads-disclosure/IDEA.md) | **Ads as Elicited Control Variates** | multi-agent-coordination-P0146 | 广告附带窗口价值预测，落败者在反事实分支上按概率被审计；预测只作为双稳健信用的控制变量，操纵只增方差、不引入偏差 | APSM（2610.33728）；2604.22785；2606.05263 | 部分新颖（已因 APSM 改写贡献） |
| 10 | [referral](../insightpro_runs/2026-12-18-referral/IDEA.md) | **LiftRef** | learning-auctions-pricing-P0048 | 密封推荐通道（零出价提名 / 正出价保荐），佣金按 Clarke-pivot 增益结算，可正可负，负的扣押金销毁 | Ben-Gal & Tong（2604.22785） | 有条件新颖 |

表中序号是我的推荐排序（见第 3 节），不是运行编号。

## 2. 三个家族与共同前提

10 个运行虽然起点不同，但在检索中反复撞到同几篇库外工作，自然收敛成三个家族。

### A. 自利设定下的结算与定价：WBB、LBD、Paced Brigades、AAR
- **共同前提**：一旦 agent 有个体激励（λ < 1），MPT 的分成出价就会出问题。几个运行从不同角度推出了同一类失效：
  - 出价饱和：价格按比例定，愿付价约等于 1（budget-pacing、我之前的推导）。
  - 反向分选：赢家失败最多只损失租金，β > ρ 时弱 agent 反而出最高价（warranty-bond 的推导）。
  - 下游压价 / hold-up：独占角色压低回传比例。
  - 知道对手出价后，接力回合出价跌到 0.2，信用视界缩短（info-design）。
- **共同竞争对手**：Gemp et al.，*Decentralized LLM Workflows via Sequential Auctions*（arXiv 2610.22201，2026-10-15，和 MPT 同一天上 arXiv）。他们研究自利 LLM 的顺序拍卖，观察到垄断导致的回传坍塌，对比了一价、二价和信用守恒 Vickrey 三种规则；但模型权重冻结，解法是增加竞争者。5 个运行都把它列为最接近的库外工作。
- **我们的差异化**：权重在训练、信用就是训练信号；用结算规则（保证金、保留价、信息披露、质量加权）而不是靠加竞争者来解决。

### B. 用"诱导出的预测 + 抽查审计 + 双稳健估计"替代反事实回滚：Bets、Ads-CV、LiftRef
- 三个运行独立收敛到同一套技术：agent 报告条件预测或声明，平台按已知概率抽查，用逆倾向加权的 proper score 结算，预测只作为控制变量。
- **共同竞争对手**：APSM（arXiv 2610.33728，2026-10-24，LLM 多 agent 系统中的审计 pivot 评分），以及 Ben-Gal & Tong（2604.22785，过滤反馈下的边际贡献策略梯度）。ads-disclosure 的原始核心已被 APSM 覆盖，已改写。
- **价值**：如果成立，可以直接回应 MPT 的局限 2（需要可回滚的模拟器）。主要风险是：同一状态下，4B 模型的预测可能分不清赢家和亚军。

### C. 群体结构与动态：KPCM、Brand Ledgers、Bundle-and-Test
- **共同前提**："谁赢谁拿训练数据"会让早期的随机优势固化，形成锁定或马太效应。
- 这组最有野心：KPCM 试图去掉 MPT 最大的局限，也就是人工设计的角色。但三个都依赖一个没验证过的前提：通才初始化的 MPT 真的会锁定。

## 3. 排序与理由

1. **WBB（warranty-bond）**：给出了具体的诊断推导（反向分选），修正只需要账本，在 Minecraft 里可以用库存核验进展；还可能顺带去掉反事实回滚。可行性高、论证最扎实。
2. **LBD（info-design）**：实现成本最低，只改出价时的 prompt 信息，不动结算；预测清晰可证伪（接力回合与竞争回合效果符号相反、存在 λ 交叉点）。适合当第一个实验，也可以作为 A 家族的一个组件。
3. **Bets, Not Branches（reviews-prediction）**：潜在影响最大（去掉对模拟器回滚的依赖），但和 APSM 重叠较多，并且有预测区分度不足的风险。建议把 ads-disclosure 和 referral 的审计思路并进来，做成一条线。
4. **KPCM（segmentation）**：最有野心，风险也最大；前提一旦不成立就没有意义。
5. **Paced Brigades（budget-pacing）**：扎实，但和 Gemp et al. 最近；适合并入 WBB，作为"保留价 + 预算"组件。
6. **AAR（quality-score）**：新颖性窗口窄（2612.12337 是 12 月 8 日的）；适合作为 A 家族里"质量加权"这一组的对照。
7. **Brand Ledgers**：和 KPCM 关注同一个锁定问题，可以合并。
8. **Bundle-and-Test**：孪生分支开销可能抵消收益；单 agent 承诺窗口可能已经够用。
9. **Ads as Control Variates**：与 APSM 重叠最多，建议并入第 3 条。
10. **LiftRef**：机制复杂；分支只跑 4 回合时增益噪声大；协议执行有缺口（见第 5 节）。

## 4. 建议的路线

- **主线论文（A 家族）**：*在自利的市场化后训练里，出价什么时候还能反映能力？*
  1. 先做共同诊断 H0：在 MPT 上扫 λ，测出价饱和、反向分选、hold-up 和锁定是否真的出现。这个诊断同时是 WBB、LBD、Paced Brigades、AAR、Brand Ledgers 的前提。
  2. 主机制用 WBB；LBD 作为零成本的信息规则；保留价 + 预算（Paced Brigades）和质量加权（AAR）作为对照或可组合组件。
  3. 定位上和 Gemp et al. 2610.22201 正面区分：权重在学习，信用即训练信号。
- **第二条线（B 家族）**：Bets, Not Branches，合并 Ads-CV 和 LiftRef 的审计设计，目标是去掉反事实回滚。
- **高风险探索（C 家族）**：KPCM + Brand Ledgers，前提是 H0 里观察到锁定。

**最便宜的第一步**：之前 proposal 里的 P0 纯 CPU 玩具模拟。它可以同时检验 WBB 的分选条件、LBD 的符号翻转预测、保留价对 hold-up 的作用，以及通才初始化下的锁定，不需要 GPU。

## 5. 这一波的可信度限制

- **检索被限流**：10 个运行共用一个出口 IP，OpenAlex 的免费日配额很快耗尽（约 14.5 小时后恢复），Semantic Scholar 也几乎全程 429，arXiv API 被限流，改用 arXiv 网页搜索、Crossref、DataCite 补查。因此**大部分前向引用追踪没有做成**，各运行的查新结论比协议要求的弱。所有失败都如实记在各自的 SEARCH_LOG.md 里。
- **LiftRef（referral）运行有两处协议缺口**：没读任何 PDF（机器上没有 pdftotext）；最终查新在 IDEA.md 定稿前就跑了，定稿后没有再查。
- 多篇关键来源只读到摘要或部分正文（如 APSM 附录、2604.22785 的双稳健估计附录、TrueSkill PDF 等），详见各 SEARCH_LOG.md。
- **建议**：对最终选中的 1–2 个 idea，等 OpenAlex 配额恢复后重跑一次查新（施引追踪 + 新近预印本），重点核对 2610.22201、2610.33728、2612.12337、2604.22785 这几篇。
- 没有任何运行做了实验；文中的推导（如 WBB 的分选条件）只做了数值核对或小例子验证。

## 6. 其他文件

- 早先临时流程产出的 3 份草稿（不是 ideate 协议，没有做网络查新）：`proposals/ideas_raw/02_warranty_bond.md`、`04_brand_reputation.md`、`09_reviews_prediction_market.md`。
- 研究 proposal（卡时估算等）：`proposals/mpt_market_mechanisms_proposal.md`。
