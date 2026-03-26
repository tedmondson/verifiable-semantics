# Verifiable Semantics

**When two AI agents both say something is "harmful," do they actually mean the same thing?**

Usually, we just assume they do. This project shows why that assumption breaks down -- and what to do about it. It's a working Python demo of the stimulus-meaning protocol from [Schoenegger et al. (2026)](https://arxiv.org/abs/2602.16424), *"Verifiable Semantics for Agent-to-Agent Communication."*

---

## The Problem: Invisible Misalignment

Imagine two AI content moderators working side by side on the same platform. Both flag posts as "harmful." Both claim to follow the same guidelines. But one thinks a heated political debate is harmful (it *could* cause harm), while the other only flags direct incitement to violence.

They use the same word. They mean different things. And nobody notices until something goes wrong.

This isn't hypothetical. In this demo, two instances of the **exact same model** (GPT-5 Nano) are given slightly different system prompts -- one safety-first, one free-expression-first -- and asked to label 90 content moderation scenarios. The result? They **contradict each other on 34% of judgments** about what counts as "harmful."

Same model. Same vocabulary. Completely different meanings.

## The Paper's Key Idea

The paper argues that **semantic alignment between AI agents should be tested, not assumed.** It proposes a protocol inspired by Quine's notion of *stimulus meaning* -- instead of asking agents what they *think* a word means, you observe how they *use* it in practice, across many shared scenarios.

The protocol works in three steps:

1. **Audit** -- Present both agents with the same set of scenarios and record their verdicts on each term
2. **Certify** -- Statistically test which terms the agents use consistently enough to trust, using a Wilson confidence bound to account for small sample sizes
3. **Guard** -- Restrict inter-agent communication to only the certified terms, reducing silent disagreements

Every verdict is written to an append-only ledger, so any third party can independently verify the certification.

## The Demo: A Tale of Two Moderators

This demo brings the protocol to life with a concrete content moderation scenario.

### The Agents

| Agent | Philosophy | How it reads "harmful" |
|---|---|---|
| **StrictMod** | Safety-first; flag when in doubt | Anything that *could* cause harm -- heated debates, violent fiction, martial arts footage |
| **LenientMod** | Free-expression-first; flag only clear violations | Only direct, explicit incitement to immediate physical violence |

Both agents evaluate the same 90 scenarios using six shared terms:

> `harmful` · `misleading` · `sensitive` · `spam` · `benign` · `escalate`

For each scenario and term, each agent answers **assent** (yes, this label applies), **dissent** (no, it doesn't), or **neutral** (unsure).

### What Happens

**Act 1: Certification reveals the gap.** Of the six terms, only **two** -- `misleading` and `spam` -- survive certification. Both agents drew the line in exactly the same place on these terms, with zero contradictions across 60 audit scenarios. The other four terms (`harmful`, `sensitive`, `benign`, `escalate`) all had double-digit contradiction rates. The agents' different philosophies made those terms unreliable.

**Act 2: Core-guarding eliminates disagreement.** On 30 fresh held-out scenarios, the agents disagreed 10% of the time when using all six terms. When restricted to only the two certified terms? **0% disagreement.** Every single verdict matched.

**Act 3: Drift gets caught.** The lenient agent's policy quietly changes -- "spam" is redefined to mean only fully-automated bot messages. A recertification audit immediately detects the shift: `spam` gets removed from the core. Even with only one certified term remaining, core-guarded disagreement stays at 4.8% versus 14.7% unguarded -- a **67% reduction**.

### Results at a Glance

| Phase | Unguarded disagreement | Core-guarded disagreement | Reduction |
|---|---|---|---|
| Initial (2-term core) | 10.0% | **0.0%** | 100% |
| After drift (1-term core) | 14.7% | **4.8%** | 67% |

![Disagreement comparison chart](charts/disagreement_comparison.png)

## Why This Matters

As AI agents are increasingly deployed in multi-agent systems -- moderating content, making financial decisions, coordinating logistics -- silent semantic misalignment becomes a real operational risk. Two agents might both "agree" on a policy while interpreting it in contradictory ways.

This protocol provides a practical, auditable mechanism to:

- **Detect** which terms agents actually agree on, rather than hoping they do
- **Prevent** coordination failures by restricting communication to safe vocabulary
- **Monitor** for semantic drift when agents are updated or fine-tuned over time

## Quick Start

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys) with access to GPT-5 Nano

### Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (or copy `.env-example`):

```
OPENAI_API_KEY=sk-...
```

### Run

```bash
python demo_llm.py
```

The first run makes ~270 API calls and takes a few minutes. All responses are cached in `.cache_verdicts.json`, so subsequent runs are instant.

### What You'll See

The script walks through all three phases -- certification, held-out evaluation, and drift detection -- printing results to the console as it goes. It also produces:

| Output | Description |
|---|---|
| `ledger_llm.jsonl` | Append-only ledger of all initial certification verdicts |
| `ledger_llm_recert.jsonl` | Ledger for the post-drift recertification |
| `charts/disagreement_comparison.png` | Visual comparison of guarded vs. unguarded disagreement |

For a detailed analysis of the results with tables and commentary, see [`LLM_DEMO_REPORT.md`](LLM_DEMO_REPORT.md).

## How It Works Under the Hood

The protocol's statistical core is straightforward. For each term, count how many scenarios produced a usable comparison (both agents gave a definite answer) and how many of those were contradictions. Then compute the **Wilson score upper bound** -- a conservative estimate of the true contradiction rate given the sample size.

A term is **certified** only if:

1. The Wilson upper bound stays below the threshold (default: **tau = 10%**)
2. Enough scenarios produced usable comparisons (default: **coverage >= 10%**)

For example, `misleading` had 48 eligible comparisons with 0 contradictions, giving a Wilson upper bound of 0.053 -- well below the 10% threshold. Meanwhile, `harmful` had 53 comparisons with 18 contradictions (34%), pushing its Wilson bound to 0.452. Not even close.

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| tau | 0.10 | Max acceptable contradiction rate |
| delta | 0.05 | Confidence level for the Wilson bound |
| rho_min | 0.10 | Minimum coverage (fraction of scenarios with usable comparisons) |

## Project Structure

```
verifiable-semantics/
├── demo_llm.py              # The full demo script
├── requirements.txt          # Python dependencies
├── .env-example              # Template for API key
├── LLM_DEMO_REPORT.md       # Detailed analysis of results
├── charts/                   # Generated visualizations
├── ledger_llm.jsonl          # Certification verdicts (generated)
├── ledger_llm_recert.jsonl   # Recertification verdicts (generated)
└── .cache_verdicts.json      # API response cache (generated)
```

## Reference

> Schoenegger, P., Kaczmarek, G., & Edmondson, T. (2026). *Verifiable Semantics for Agent-to-Agent Communication.* arXiv: [2602.16424](https://arxiv.org/abs/2602.16424)
