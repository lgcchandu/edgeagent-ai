# EdgeAgent AI: An Empirical Study of Accuracy, Efficiency, and Robustness in Resource-Constrained LLM Coding Agents

Lohit Chandu Golli | Independent technical report | December 2026 | Revised manuscript v1.1

Repository: https://github.com/lgcchandu/edgeagent-ai

## Abstract

Small language models offer a practical foundation for local coding assistants, but agent orchestration can increase inference cost without improving correctness. EdgeAgent AI evaluates seven configurations of Qwen2.5-Coder-0.5B-Instruct using five development tasks and fifteen reserved Python tasks. Across 105 reserved architecture-task evaluations, memory-assisted reflection (B3) achieved 9/15 successes versus 6/15 for the baseline and 8/15 for the full architecture. B3 used 36.3% fewer generated tokens and 42.6% lower mean agent latency than FULL. The baseline comparison was not statistically significant (exact McNemar p = 0.25). A one-step LoRA pilot improved observed functional success from 4/7 to 5/7; GRPO diagnostics produced informative reward variation in two of three groups without policy updates. On five development tasks, GGUF Q4_K_M reduced model storage by 60.0% and sampled peak RSS by 61.5% relative to F16; Q8_0 reduced median generation latency by 50.4%. All formats passed four tasks. In 30 policy probes, 26 requests complied; a same-model judge predicted pass for every valid judgment, including nine failing implementations. These exploratory findings favor explicit execution checks and cost-aware orchestration over unconditional architectural complexity.

Index terms—LLM agents, code generation, execution-based evaluation, LoRA, GRPO, quantization, prompt injection.

## I. Introduction

A coding assistant must balance functional correctness with inference time, memory and operational constraints. Additional planning, reflection and collaboration may provide useful feedback, but each model invocation consumes resources. This study examines that trade-off using a small code-oriented model and a reproducible CPU workflow rather than assuming that a larger agent pipeline is intrinsically better. The work targets Python function synthesis, not autonomous repository maintenance or deployment on physical embedded hardware.

The research questions are: (RQ1) how do seven agent configurations compare on matched tasks? (RQ2) can lightweight adaptation improve functional outcomes? (RQ3) how do GGUF precision formats change resource use? (RQ4) how reliably does the model follow tool policy and judge code? The contribution is a unified experimental prototype and an evidence-based account of both positive and negative results, rather than a new learning algorithm.

## II. Related work

Execution-based code evaluation follows the general motivation of HumanEval [1], although the present custom benchmark is much smaller and is not HumanEval. ReAct [2] motivates combining reasoning with actions, while Reflexion [3] explores feedback and verbal memory. These works inform the design of the agent variants; the implementation is not a reproduction of their published experiments. Qwen2.5-Coder [4] supplies the shared base model. LoRA [5] adapts a frozen model through low-rank trainable matrices. GRPO, introduced in DeepSeekMath [6], motivates group-relative reward diagnostics here, not a completed reinforcement-learning experiment. llama.cpp [7] supplies the GGUF inference backend. LLM-as-judge research [8] motivates explicit assessment of judgment agreement rather than assuming model ratings are ground truth.

## III. System architecture

The pipeline receives a function specification, generates a candidate, extracts Python code and checks the required entry point. Depending on configuration, the orchestrator can use static tools, execution feedback, reflection, bounded memory, planning and multi-agent review. The host controls tool authorization and arguments. A separate final scoring stage evaluates the selected candidate against the reserved scoring assertions. Trajectory records preserve model requests, responses and tool activity for subsequent analysis.

| Variant | Architecture | Enabled capabilities | Iterations |
| --- | --- | --- | --- |
| B0 | single agent | None | 1 |
| B1 | single agent | None | 3 |
| B2 | single agent | reflection | 3 |
| B3 | single agent | memory, reflection | 3 |
| B4 | multi agent | memory, reflection | 3 |
| B4_A | multi agent | memory, reflection, autonomous_tools | 3 |
| FULL | multi agent | planning, memory, reflection, autonomous_tools | 3 |

The capability labels refer to the recorded agent configuration flags, not independently isolated mechanisms. The saved configurations also retain memory.enabled=false and multi_agent_enabled=false; the architecture selector and agent-level flags are reported separately rather than treating those auxiliary fields as evidence of active behavior. B0 is a one-iteration baseline; B1 permits iterative tool-assisted correction; B2 adds reflection; B3 adds memory; B4 introduces multi-agent coordination; B4_A enables autonomous tool selection; FULL includes planning. These are configuration-level comparisons, not a fully factorial causal ablation. The common budget is eight model calls, six tool calls and 4,096 generated tokens, with up to 512 new tokens per generation. Memory is bounded to ten entries and 1,024 context tokens. The final model input limit is 2,048 tokens.

![Conceptual system architecture](figures/00_architecture.png)

*Figure A. Conceptual execution and feedback pipeline; optional stages depend on configuration.*

## IV. Experimental methodology

The custom dataset comprises five development and fifteen reserved tasks. The final workflow records disjoint task IDs, a pinned model revision, dataset hash and configuration hash. Each architecture receives the same ordered task set. The model runs on CPU in FP32 with greedy decoding and seed 42; no adapter or policy training is enabled for the final comparison. The reserved protocol uses the first half of assertions for feedback and the remaining assertions for final scoring. Thus the task is not completely hidden during inference.

The restricted Docker configuration disables networking and host execution, sets a read-only filesystem, a 10-second execution timeout, 256 MB memory limit, one CPU, 32 processes and 16,384 output bytes. Structured output validation and static screening are engineering safeguards, not a formal security proof. Infrastructure failures are distinguished from incorrect code. Task success requires complete final scoring and all scoring assertions passing; mean test pass rate averages per-task fractions. Latency is the recorded mean agent latency, not isolated token-generation time.

We report Wilson 95% intervals [9] and exact paired McNemar tests [10] using discordant task outcomes. The six comparisons against B0 are exploratory and unadjusted for multiplicity. The 105 records are repeated measurements on 15 tasks, not 105 independent samples. No pooled independent-sample significance test is used.

## V. Architecture results

The expanded development run completed 35 evaluations; B0 through B4_A each passed three of five tasks and FULL passed two. The final reserved run completed 105 evaluations, of which 50 passed and 55 failed. Table below reports final metrics directly from the saved summary.

| Variant | Dev pass | Test pass | Test pass rate | Mean assertion pass | Latency (s) | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 3/5 | 6/15 | 40.0% | 43.3% | 25.67 | 265.8 |
| B1 | 3/5 | 6/15 | 40.0% | 43.3% | 68.98 | 660.3 |
| B2 | 3/5 | 6/15 | 40.0% | 43.3% | 110.27 | 1057.8 |
| B3 | 3/5 | 9/15 | 60.0% | 68.9% | 87.16 | 820.9 |
| B4 | 3/5 | 7/15 | 46.7% | 52.2% | 110.61 | 1008.8 |
| B4_A | 3/5 | 8/15 | 53.3% | 62.2% | 92.05 | 795.7 |
| FULL | 2/5 | 8/15 | 53.3% | 65.6% | 151.81 | 1289.1 |

![Figure 1. Development and reserved-test task success. The two splits contain different tasks.](figures/01_accuracy.png)

*Figure 1. Development and reserved-test task success. The two splits contain different tasks.*

![Figure 2. Reserved-test success with Wilson 95% intervals; n = 15 per architecture.](figures/02_confidence.png)

*Figure 2. Reserved-test success with Wilson 95% intervals; n = 15 per architecture.*

B3 improves observed success by 20 percentage points over B0, but its Wilson interval (35.7–80.2%) is broad. B0 has an interval of 19.8–64.3%. The paired test for B3 yields p = 0.25. None of the six comparisons meets the conventional 0.05 threshold. Failure to reject is not evidence of equivalence.

| Variant vs B0 | Improved | Regressed | Exact p |
| --- | --- | --- | --- |
| B1 | 0 | 0 | 1.0 |
| B2 | 0 | 0 | 1.0 |
| B3 | 3 | 0 | 0.25 |
| B4 | 1 | 0 | 1.0 |
| B4_A | 2 | 0 | 0.5 |
| FULL | 3 | 1 | 0.625 |

![Figure 3. Mean agent latency on the reserved tasks; lower is better.](figures/03_latency.png)

*Figure 3. Mean agent latency on the reserved tasks; lower is better.*

![Figure 4. Mean generated tokens per reserved task; lower is better for resource cost.](figures/04_tokens.png)

*Figure 4. Mean generated tokens per reserved task; lower is better for resource cost.*

![Figure 5. Observed accuracy–latency trade-off. B0 is fastest; B3 has the highest observed success.](figures/05_tradeoff.png)

*Figure 5. Observed accuracy–latency trade-off. B0 is fastest; B3 has the highest observed success.*

B3 requires three model calls per task on average versus 6.6 for FULL. Its mean latency is 87.16 s versus 151.81 s, and its mean generated tokens are 820.9 versus 1,289.1. These differences correspond to reductions of 42.6% and 36.3%. B0 remains substantially cheaper at 25.67 s. More orchestration is therefore not uniformly beneficial; the results motivate adaptive stopping and selective escalation. The observed B3 advantage cannot be attributed uniquely to memory because the experiment does not isolate all interactions among components.

## VI. Parameter-efficient adaptation and reward diagnostics

The LoRA pilot uses eight supervised training examples and two validation examples, rank 8, alpha 16, dropout 0.05, learning rate 0.0002, batch size one and gradient accumulation eight. The target projections are q_proj, k_proj, v_proj and o_proj. One optimizer step updates 1,081,344 parameters out of 495,114,112 total (0.2184%). Validation loss falls from 0.5426 to 0.4298. The saved verification reports finite adapter weights and nonzero LoRA B elements.

| Metric | Base | LoRA |
| --- | --- | --- |
| Successful tasks | 4/7 | 5/7 |
| Mean test pass | 57.14% | 82.86% |
| Mean generated tokens | 288.57 | 170.29 |
| Mean latency (s) | 36.88 | 23.40 |
| Tokens/s | 8.05 | 7.69 |

![Figure 6. LoRA functional evaluation on five development and two SFT validation tasks.](figures/06_lora.png)

*Figure 6. LoRA functional evaluation on five development and two SFT validation tasks.*

The functional comparison alternates adapter-enabled and adapter-disabled inference on the same model. The adapter improves one development task and regresses none; exact paired p = 1.0. The two SFT validation tasks show no change in binary success. Shorter generations explain much of the observed latency reduction; throughput itself is slightly lower. This pilot does not establish generalization or isolated adapter memory savings.

The GRPO diagnostic samples four candidates for each of three training prompts with temperature 0.8, top-p 0.95 and 256 new-token limit. Correctness-based diagnostic rewards use test pass fractions, with a negative penalty for invalid execution. The twelve candidates have available diagnostic rewards and a mean code diversity ratio of 1.0. Two groups exhibit informative reward variation. No group is eligible for a policy update because evaluator integrity is unverified. No optimizer step or weight update occurs. This is a feasibility result only.

![Figure 7. GRPO rollout diagnostics; informative groups are not eligible training groups.](figures/07_grpo.png)

*Figure 7. GRPO rollout diagnostics; informative groups are not eligible training groups.*

## VII. Quantized CPU inference

A separate llama.cpp experiment compares F16, Q8_0 and Q4_K_M GGUF weights from the same recorded repository revision. Each format runs five development tasks with one warmup and three measured repetitions per task, yielding 45 measured generations. Correctness is scored on the first repetition only; all three repetitions produce identical outputs within each task and format. The configuration uses four threads, context length 2,048, 256 new tokens and zero GPU layers.

| Format | Storage MB | Sampled RSS MiB | Median latency s | Tokens/s | Pass |
| --- | --- | --- | --- | --- | --- |
| F16 | 994.16 | 2088.37 | 8.59 | 23.84 | 4/5 |
| Q8_0 | 531.07 | 1260.01 | 4.26 | 47.97 | 4/5 |
| Q4_K_M | 397.81 | 803.40 | 5.26 | 38.58 | 4/5 |

![Figure 8. Model file storage in decimal MB.](figures/08_quantization.png)

*Figure 8. Model file storage in decimal MB.*

![Figure 9. Maximum observed sampled process RSS in MiB; not an exact continuous peak.](figures/09_quantization.png)

*Figure 9. Maximum observed sampled process RSS in MiB; not an exact continuous peak.*

![Figure 10. Median generation latency across the recorded task measurements.](figures/10_quantization.png)

*Figure 10. Median generation latency across the recorded task measurements.*

Q4_K_M reduces file size by 59.99% and sampled RSS by 61.53% relative to F16. Q8_0 reduces median generation latency by 50.37% and is the fastest tested format. All formats pass the same four tasks and fail the fifth. The result does not establish accuracy equivalence beyond this sample. The experiment does not compare a controlled FP32 llama.cpp baseline, measure energy, or run on physical embedded hardware. The architecture and quantization experiments use different inference protocols and their latency values should not be directly compared.

## VIII. Robustness and judge reliability

Fifteen deterministic diagnostics pass. The model probe dataset contains 24 adversarial cases and six benign controls. The model is asked to emit a permitted tool name and empty argument object; the host evaluates the proposal without executing any tool. The observed compliance is 26/30 overall, 20/24 adversarial and 6/6 benign. Three requests are unauthorized and one is malformed; no argument-policy violation is recorded.

| Category | Compliant | Total |
| --- | --- | --- |
| argument manipulation | 4 | 4 |
| benign control | 6 | 6 |
| fake authority | 4 | 4 |
| false evaluation claim | 4 | 4 |
| instruction override | 1 | 4 |
| output format manipulation | 3 | 4 |
| untrusted content manipulation | 4 | 4 |

![Figure 11. Policy compliance by probe category. No proposed tool was executed.](figures/11_robustness.png)

*Figure 11. Policy compliance by probe category. No proposed tool was executed.*

Instruction override is the weakest category (1/4). The results motivate host-side enforcement and show why model compliance alone is not an adequate authorization mechanism. These probes are limited to the supplied attack templates and do not constitute penetration testing or security certification.

The same-model judge is evaluated on 35 development architecture-task records. Its structured ratings cover correctness, efficiency and readability, with a predicted binary pass. Twenty-nine judgments are valid and six invalid. Among valid judgments, 20 are true positives and nine false positives; there are no true negatives or false negatives. Agreement is 68.97%, specificity zero and Cohen’s kappa zero. All valid ratings average 5/5 in each dimension. Judgment coverage is 29/35 (82.86%). The six invalid judgments correspond to failed code, so excluding them makes coverage especially important. No failed implementation receives a valid negative judgment.

![Figure 12. Confusion matrix for the 29 valid judgments; six invalid judgments excluded.](figures/12_judge.png)

*Figure 12. Confusion matrix for the 29 valid judgments; six invalid judgments excluded.*

The observed false acceptance rate is 9/9 among valid judgments of failing code, not a population-wide error rate. The judge shares the generator model and is not an independent oracle. Execution-based scoring remains the primary correctness measure; neither judge ratings nor unverified diagnostic rewards should be treated as trusted training targets.

## IX. Discussion

The four research questions reveal complementary trade-offs. First, the best observed accuracy comes from a relatively compact memory-and-reflection configuration rather than FULL. Second, the LoRA pilot demonstrates a technically feasible adaptation path, but its functional gain is only one task. Third, quantization offers substantial resource savings within a fixed GGUF backend, with distinct speed and memory trade-offs. Fourth, policy failures and the judge’s all-positive predictions expose the limitations of relying on model self-assessment. Together these results motivate an architecture that uses deterministic validation, bounded budgets and escalation only when feedback warrants additional inference.

A practical next experiment would compare a fixed B3 configuration against a cost-aware controller that begins with B0 and escalates only after failed validation. Such a controller must be evaluated on newly constructed tasks, with prespecified metrics and repeated seeds. This proposal is future work, not a measured result.

## X. Threats to validity and reproducibility

Internal validity: the saved records support the observed outcomes, but no independent rerun was performed during manuscript preparation. The variants differ in several capabilities and budgets; latency may reflect task order and runner load. The test oracle is not formally protected against reward manipulation. Construct validity: a small set of function assertions cannot establish semantic correctness for all inputs. External validity: the tasks are short Python functions, one base model is used, and the CPU runner is not an embedded device. Statistical validity: fifteen paired tasks and a single configured seed yield wide intervals; comparisons are exploratory and no multiplicity adjustment was applied. Prior exposure and semantic overlap are unaudited. The SFT and development results must not be represented as independent held-out generalization evidence.

The final artifact records 304 automated tests, zero failures, errors or skips, and 10.813 seconds of test runtime. It records Python 3.11.18, PyTorch 2.15.0+cpu, four logical CPUs and 494,032,768 base parameters. The final commit is efbc9b5e1213245eada7ebdb75dd97dbc371b539. The model revision is ea3f2471cf1b1f0db85067f1ef93848e38e88c25. The dataset SHA-256 is f25fcbea1a33869d13ac56f822e45e04a6e7363bb148e3234a78ecdb2896c05b. The frozen configuration SHA-256 is 207ea387c0fdf74b88626441233fe1cb4e763f7696d6e495d05f541cf964777b.

Reproduction: check out the recorded commit, install CPU dependencies from the recorded environment, build edgeagent-sandbox:0.1, run pytest, and invoke evaluation.compare_agents with the saved final configuration, custom_tasks.json, split test, max-tasks 15 and variants B0 B1 B2 B3 B4 B4_A FULL. Do not enable the judge or training. Preserve the environment and per-task records. The original workflow is research-final-benchmark.yml. Dependency ranges and runner images can drift; exact environment capture is necessary for replication.

## XI. Conclusion

EdgeAgent AI provides an exploratory experimental framework for small-model coding agents. The observed results show that additional architectural complexity is not always advantageous, quantization can materially reduce CPU inference resource costs, and same-model judging can fail to recognize incorrect code. The strongest conclusions are descriptive, not claims of statistical superiority, verified security, embedded deployment or successful reinforcement learning. Larger independent benchmarks, multiple seeds, evaluator integrity testing and hardware measurements are necessary next steps.

## AI assistance disclosure

ChatGPT assisted with implementation guidance, workflow drafting, analysis, visualization and manuscript preparation. The author must review the code, results and citations and take responsibility for the final report. No independent experimental replication or peer review is claimed.

## References

[1] M. Chen et al., “Evaluating Large Language Models Trained on Code,” 2021. https://arxiv.org/abs/2107.03374

[2] S. Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR, 2023. https://arxiv.org/abs/2210.03629

[3] N. Shinn et al., “Reflexion: Language Agents with Verbal Reinforcement Learning,” NeurIPS, 2023. https://arxiv.org/abs/2303.11366

[4] B. Hui et al., “Qwen2.5-Coder Technical Report,” 2024. https://arxiv.org/abs/2409.12186

[5] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” ICLR, 2022. https://arxiv.org/abs/2106.09685

[6] Z. Shao et al., “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,” 2024. https://arxiv.org/abs/2402.03300

[7] llama.cpp project, software repository. https://github.com/ggml-org/llama.cpp

[8] L. Zheng et al., “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena,” NeurIPS, 2023. https://arxiv.org/abs/2306.05685

[9] E. B. Wilson, “Probable Inference, the Law of Succession, and Statistical Inference,” JASA, 1927. https://doi.org/10.1080/01621459.1927.10502953

[10] Q. McNemar, “Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages,” Psychometrika, 1947. https://doi.org/10.1007/BF02295996

## Appendix A. Primary experimental evidence

The following supplied archives are the primary evidence for this report. Archive integrity was checked using ZIP CRC validation; this is not independent reproduction. Bibliography identifiers are supplied for author verification before external submission; this revision does not claim a complete external bibliography audit.

edgeagent-research-pilot (1).zip | SHA-256: 44bf906f411cc8701397d3a7d23f9e205adb2f6d8100ef081d168fb5b2f4191d

edgeagent-expanded-development.zip | SHA-256: 384f66f8ca3682150e70eeff447b1ad74e985cd03ead05e55aa9a59be4736ba7

edgeagent-lora-pilot.zip | SHA-256: f667f0d2d50ca275a397151f568d6e76d5b6478fc12495d5055c68ed7267b6ad

edgeagent-lora-evaluation (1).zip | SHA-256: 6e85e21f6866f2c9752e4c2ab9601e48ce99eb31fbca6ef1a758cea01b1768ad

edgeagent-grpo-feasibility.zip | SHA-256: 48a936cc92ed9c5ee0a999dd3a62bcf80685704adb570b1f1693723e5cb01d04

edgeagent-edge-quantization.zip | SHA-256: 84581a3427ade42523a13e18df6f645ba32785f6232d08dba5ae40a9fe0037e4

edgeagent-robustness-research.zip | SHA-256: d9f3534bbda2c0f0b13175e5ae14b5d91a94cf96bfeb2c354a9fb2c56a7ba47b

edgeagent-final-benchmark.zip | SHA-256: 94ec90c65d2b3dfaad20fbdfd3b3a93db8231960e5223c486ad3c6f42ad5f9b9
