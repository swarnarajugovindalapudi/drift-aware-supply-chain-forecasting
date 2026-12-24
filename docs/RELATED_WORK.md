# Related Work and Citation Verification

*Compiled from web searches confirming titles, authors, venues, years, and summaries. None of the full papers were opened and read in this session; every entry below is therefore labelled **metadata confirmed via search result (paper not opened)** rather than fully verified. No claim of being "first" is made.*

## 1. Citation check for `README.md`

| Citation in `README.md` | Status | Confirmed metadata & link |
|---|---|---|
| **Salamai & Zogaan (2026)** — *SG-Net: A Spatiotemporal Graph Neural Network for Next-Step Supply-Chain Risk Monitoring via Demand Forecasting, Anomaly Detection, and Product-Relation Classification* | metadata confirmed via search result (paper not opened) | *Electronics* (MDPI), Vol. 15, Issue 19, Article 4572, published October 8, 2026. Evaluates on SupplyGraph across daily sales-order forecasting, production forecasting, anomaly detection, and product-relation classification using a relation-aware spatial encoder, memory-augmented temporal encoder, and attention fusion. Link: [MDPI Electronics](https://www.mdpi.com/2079-9292/15/19/4572) |
| **Zhou & Lu (2025)** — *Continuous Graph Learning-Based Self-Adaptation for Multi-Stream Concept Drift* | metadata confirmed via search result (paper not opened) | *IEEE Transactions on Cybernetics*, Vol. 55, No. 8, pp. 3760–3773, 2025. Proposes CGLM (Adaptive Graph Generator + Scenario-Dependent Continuous Graph Learning + Adaptive Diffusion Graph Attention Module) for multi-stream concept drift. Exact IEEE Xplore DOI unverified from search snippet. |
| **Chen et al. (2026)** — *Test-Time Adaptation for Graph Learning: A Systematic Survey* | metadata confirmed via search result (paper not opened) | Jiayi Chen, Xin Zheng, Bo Li, Zeyu Wang, Yanqing Guo, and Feng Xia. *IJCAI 2026* (35th International Joint Conference on Artificial Intelligence), pp. 7798–7806. Taxonomy of model-centric, data-centric, and hybrid graph TTA methods. Companion repository: [GitHub](https://github.com/jiayichen1121/Test-Time-Adaptation-for-Graph-Learning) |
| **Gravina & Bacciu (2024)** — *Deep Learning for Dynamic Graphs: Models and Benchmarks* | metadata confirmed via search result (paper not opened) | *IEEE Transactions on Neural Networks and Learning Systems (TNNLS)*, Vol. 35, No. 9, pp. 11788–11801, September 2024. Surveys and benchmarks dynamic graph networks with standardized splits and evaluation protocols. Repository: [GitHub](https://github.com/gravins/dynamic_graph_benchmark) |
| **Wasi, Islam & Akib (2024)** — *SupplyGraph: A Benchmark Dataset for Supply Chain Planning using Graph Neural Networks* | metadata confirmed via search result (paper not opened) | arXiv:2401.15299 (accepted at AAAI-24 GCLR Workshop). Real-world FMCG dataset from Bangladesh: 40 products, 221 daily time points (Jan–Aug 2023), covering storage, production, sales orders, deliveries, and factory issues. Links: [arXiv](https://arxiv.org/abs/2401.15299), [GitHub](https://github.com/CIOL-SUST/SupplyGraph) |

*Note:* The `README.md` also cited `https://github.com/ciol-researchlab/SupplyGraph`; search results show the repository under `https://github.com/CIOL-SUST/SupplyGraph`. We will check which URL resolves during Task 5 (real-data inspection).

---

## 2. Closely related research areas

### 2.1 Online time-series forecasting & concept-drift adaptation
- **FSNet** — Pham, Q., et al. (2023). *Learning Fast and Slow for Online Time Series Forecasting.* ICLR 2023. Uses per-layer fast adapters and an associative memory inspired by Complementary Learning Systems to adapt to sudden shifts while recalling recurring patterns. Code: [github.com/salesforce/fsnet](https://github.com/salesforce/fsnet). *(Exact full author list beyond first author not re-verified in snippet — mark full author list unverified.)*
- **OneNet** — Zhang, Y., et al. (2023). *OneNet: Enhancing Time Series Forecasting Models under Concept Drift by Online Ensembling.* NeurIPS 2023. Maintains a dual-model ensemble (cross-time and cross-variate branches) weighted dynamically via online convex programming plus reinforcement learning to recover faster from concept drift. Code: [github.com/yfzhang114/OneNet](https://github.com/yfzhang114/OneNet). *(Exact full author list beyond first author unverified from snippet.)*

### 2.2 Test-time adaptation (TTA) & continuous learning for graphs
- **CGLM** (Zhou & Lu, 2025) differentiates non-drift (lightweight subgraph adjustment) from drift states (rebuilding correlation graphs via AGG and re-weighting with ADGAT). Our prototype isolates a much simpler question: instead of modifying graph topology or neural weights, what can a 48-parameter per-node affine calibrator achieve when gated by a residual drift detector?
- **Graph TTA Survey** (Chen et al., IJCAI 2026) classifies methods into model-centric, data-centric, and hybrid. Our node-wise affine head sits on the lightweight **model-centric** end (output-level calibration without modifying the base encoder).

### 2.3 Dynamic graph forecasting & benchmarking discipline
- **Gravina & Bacciu (2024)** emphasize standardized, leak-free evaluation protocols across dynamic graph benchmarks. This motivates our chronological train/validation/test splits, train-only standardization, fixed seed sets, paired comparisons, and explicit reporting of negative results.

### 2.4 Concept-drift detection surveys & sequential change-point tests
- **Gama, Žliobaitė, Bifet, Pechenizkiy & Bouchachia (2014).** *A Survey on Concept Drift Adaptation.* *ACM Computing Surveys*, Vol. 46, Issue 4, Article 44, pp. 1–37. DOI: [10.1145/2523813](https://doi.org/10.1145/2523813). Status: **metadata confirmed via search result (paper not opened)**. Foundational taxonomy of real vs. virtual drift, active (detector-triggered) vs. passive (always-updating) adaptation, and prequential evaluation.
- **Page, E. S. (1954).** *Continuous Inspection Schemes.* *Biometrika*, 41(1/2), 100–115. Status: **metadata confirmed via search result (paper not opened)**. Introduced the CUSUM cumulative-sum control chart for detecting small, persistent mean shifts.
- **Hinkley, D. V. (1971).** *Inference about the change-point from cumulative sum tests.* *Biometrika*, 58(3), 509–523. Status: **metadata confirmed via search result (paper not opened)**. Formalized change-point inference from cumulative sum statistics, underpinning the Page-Hinkley drift detector.

---

## 3. How this prototype fits & cautious novelty statement

**Cautious novelty statement:**
> This prototype does **not** propose a new general theory of concept drift detection or graph test-time adaptation, and it does **not** claim to be the first work in those areas. It conducts a controlled, leakage-audited empirical study of **residual-triggered, parameter-light (per-node affine) online calibration** for next-step graph-temporal demand forecasting under abrupt, gradual, noise, and correlation shifts—explicitly measuring the accuracy vs. update-count trade-off, detector delay, no-shift false-alarm rate, and failure modes.

**Honest gap vs. strong prior work:**
- Compared to FSNet/OneNet (ICLR/NeurIPS 2023) and CGLM (IEEE TCyb 2025), our model is far simpler (4,001-parameter shared GRU + 48-parameter affine head) and currently evaluated **only on synthetic data**.
- A future publishable contribution would require (a) evaluation on real supply-chain or multi-stream demand benchmarks (e.g., SupplyGraph if target/edge semantics fit cleanly), (b) comparison against stronger online baselines such as FSNet/OneNet or last-layer fine-tuning, and (c) handling variance/noise shifts without triggering unhelpful updates.
