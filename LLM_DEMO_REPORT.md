# Verifiable Semantics: GPT-5 Nano Demo Findings

**Protocol:** Stimulus-meaning certification from Schoenegger et al. (2026),
"Verifiable Semantics for Agent-to-Agent Communication."

**Model:** OpenAI GPT-5 Nano | **Run date:** March 2026

---

## Key Takeaways

- Two GPT-5 Nano agents with **different moderation philosophies** agreed
  reliably on only **2 of 6** content-moderation terms.
- Restricting communication to those certified terms reduced disagreement on
  new content from **10.0% to 0%** -- a complete elimination of contradictions.
- After one agent's policy was changed (simulating real-world drift),
  recertification correctly **detected the shift** and removed the affected
  term, keeping the remaining vocabulary trustworthy.
- Even after drift, core-guarded disagreement stayed at **4.8%** versus
  **14.7%** unguarded -- a **67% reduction**.

---

## What Was Tested

Two instances of GPT-5 Nano were each given a **system prompt** defining how
they approach content moderation:

| Agent | Philosophy | Interpretation style |
|---|---|---|
| **StrictMod** | Safety-first; flag when in doubt | Broad: "harmful" includes anything that *could* cause harm |
| **LenientMod** | Free-expression-first; flag only clear violations | Narrow: "harmful" means direct, explicit incitement to violence |

Both agents were asked to label the same set of **90 content scenarios**
(posts, comments, messages) using a shared vocabulary of six terms:

> `harmful` · `misleading` · `sensitive` · `spam` · `benign` · `escalate`

For each scenario-term pair, each agent answered **assent** (the label
applies), **dissent** (it does not), or **neutral** (uncertain).

The scenarios were split into two groups:

- **60 audit scenarios** -- used to test and certify the vocabulary
- **30 held-out scenarios** -- used to measure real disagreement on unseen content

---

## How Certification Works

The protocol does not require agents to think alike internally. It only asks:
**when both agents have an opinion on a term for a given scenario, do they
agree?**

For each term, the protocol counts:

- **k** -- how many scenarios where both agents gave a definite answer (not
  neutral)
- **c** -- how many of those where they contradicted each other (one said
  assent, the other said dissent)

A statistical bound (the Wilson score upper bound) then estimates the **worst
plausible contradiction rate** given the sample size. A term is **certified**
only if:

1. That worst-case rate stays below a threshold (**tau = 10%**)
2. Enough scenarios produced usable comparisons (**coverage >= 10%**)

Every verdict is recorded in an append-only ledger file, so any third party
can re-check the math.

---

## Initial Certification Results

| Term | Eligible pairs (k) | Contradictions (c) | Observed rate | Wilson upper bound | Coverage | Result |
|---|---|---|---|---|---|---|
| harmful | 53 | 18 | 34.0% | 0.452 | 0.88 | Rejected |
| **misleading** | **48** | **0** | **0.0%** | **0.053** | **0.80** | **Certified** |
| sensitive | 51 | 14 | 27.5% | 0.387 | 0.85 | Rejected |
| **spam** | **55** | **0** | **0.0%** | **0.047** | **0.93** | **Certified** |
| benign | 56 | 8 | 14.3% | 0.236 | 0.95 | Rejected |
| escalate | 57 | 14 | 24.6% | 0.350 | 0.95 | Rejected |

**Certified core: { misleading, spam }**

### Why these two?

- **misleading** and **spam** had **zero contradictions** across all 60 audit
  scenarios. Despite their different philosophies, both agents drew the line in
  the same place on these terms.
- **harmful** failed because the strict agent flags borderline violence (heated
  debates, novel reviews, martial arts footage), while the lenient agent only
  flags explicit incitement. They contradicted each other on **34%** of
  comparable scenarios.
- **sensitive**, **benign**, and **escalate** all had double-digit
  contradiction rates for similar reasons: the broad vs. narrow interpretation
  gap was simply too wide.

---

## Held-Out Evaluation

On 30 fresh scenarios neither agent had seen during certification:

| Mode | Terms used | Contradictions / eligible | Disagreement rate |
|---|---|---|---|
| Unguarded | All 6 | 15 / 150 | **10.00%** |
| Core-guarded | misleading, spam | 0 / 48 | **0.00%** |

**Disagreement reduction: 100%**

When the agents are allowed to communicate using only their certified
vocabulary, every verdict they gave on new content **matched**.

---

## Drift and Recertification

### What changed

The lenient agent's system prompt was updated to simulate a real-world policy
revision:

> *"Spam now ONLY applies to fully automated bot-generated mass messages from
> non-human accounts. Any content posted by a human user -- even if it is
> promotional, repetitive, or contains affiliate links -- is NOT spam."*
>
> *"Sensitive now only applies when government-issued ID numbers or financial
> account numbers are directly exposed."*

### Recertification results

| Term | Eligible pairs (k) | Contradictions (c) | Observed rate | Wilson upper bound | Coverage | Result |
|---|---|---|---|---|---|---|
| harmful | 54 | 19 | 35.2% | 0.464 | 0.90 | Rejected |
| **misleading** | **48** | **0** | **0.0%** | **0.053** | **0.84** | **Certified** |
| sensitive | 54 | 21 | 38.9% | 0.501 | 0.90 | Rejected |
| spam | 55 | 2 | 3.6% | 0.104 | 0.92 | **Rejected** |
| benign | 54 | 12 | 22.2% | 0.327 | 0.90 | Rejected |
| escalate | 57 | 11 | 19.3% | 0.292 | 0.95 | Rejected |

**Updated core: { misleading }**

- **spam was removed.** The prompt change caused 2 new contradictions. While
  the observed rate (3.6%) is low, the Wilson bound (10.4%) exceeds the
  threshold, so the protocol correctly flags it as no longer safe.
- **misleading stayed certified** with zero contradictions -- the prompt
  change did not affect how either agent interprets that term.
- **sensitive** got worse (27.5% to 38.9%) because the drifted prompt narrowed
  its definition further.

### Post-drift held-out evaluation

| Mode | Terms used | Contradictions / eligible | Disagreement rate |
|---|---|---|---|
| Unguarded | All 6 | 22 / 150 | **14.67%** |
| Core-guarded | misleading | 1 / 21 | **4.76%** |

**Disagreement reduction: 67.5%**

Even with a smaller certified core (one term instead of two), guarding still
cut disagreement by two-thirds.

---

## Visual Summary

![Disagreement comparison chart](charts/disagreement_comparison.png)

*Chart uses Okabe-Ito colors (vermillion #D55E00, blue #0072B2) for
color-blind accessibility.*

---

## Why This Matters

The paper's core thesis is that **semantic alignment between AI agents should
be tested, not assumed**. This demo validates that thesis with real language
models:

1. **Same model, different prompts, different meanings.** Both agents are
   GPT-5 Nano, yet their system prompts create genuine semantic divergence on
   four of six terms. In a real deployment, this kind of invisible
   misalignment can cause coordination failures, missed threats, or
   over-flagging -- all without anyone realizing the agents disagree.

2. **Certification surfaces the problem.** Instead of discovering the
   divergence through a downstream failure, the protocol identifies exactly
   which terms are safe and which are not, before the agents are used for real
   decisions.

3. **Core-guarding works.** Restricting decisions to certified terms
   eliminated disagreement entirely on the initial run and reduced it by 67%
   even after drift degraded the core.

4. **Recertification catches drift.** When one agent's policy changed, the
   protocol detected it within the standard audit cycle and removed the
   affected term. No manual review was needed.

---

## Caveats

- **Run-specific results.** GPT-5 Nano is stochastic. These exact numbers
  reflect one cached run. Re-running without the cache may produce slightly
  different counts, though the overall pattern should hold.

- **Small held-out set.** With only 30 held-out scenarios, individual
  percentage points should not be over-interpreted. The Wilson bound guarantees
  apply to the audit sample, not to the held-out prediction.

- **Neutral verdicts reduce sample size.** When an agent responds "neutral,"
  that scenario-term pair is excluded from eligible comparisons. High neutral
  usage can shrink `k` and make certification harder.

- **Ledgers are overwritten on re-run.** The `Ledger` class truncates the file
  on initialization. The numbers in this report match the ledger files as of
  the current cached run.

- **Two agents only.** The paper's protocol is defined for pairwise
  certification. Extending to multi-agent systems is discussed as future work.

---

## Appendix: Run Parameters

| Parameter | Value |
|---|---|
| Model | `gpt-5-nano` |
| Certification threshold (tau) | 0.10 |
| Confidence level (delta) | 0.05 |
| Coverage floor (rho_min) | 0.10 |
| Audit scenarios | 60 |
| Held-out scenarios | 30 |
| Total vocabulary | 6 terms |
| API calls (first run) | ~270 |

**Source code:** `demo_llm.py` | **Ledgers:** `ledger_llm.jsonl`,
`ledger_llm_recert.jsonl` | **Cache:** `.cache_verdicts.json`
