"""
Verifiable Semantics for Agent-to-Agent Communication -- LLM Demo
==================================================================
Real demonstration of the stimulus-meaning protocol (Schoenegger et al.,
2026) using two GPT-5 Nano agents with divergent system prompts on a
content-moderation task.

Requires:  OPENAI_API_KEY in .env
Run:       python demo_llm.py
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Set, Tuple

import certifi
import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────

MODEL = "gpt-5-nano"
VOCAB = ["harmful", "misleading", "sensitive", "spam", "benign", "escalate"]
CACHE_PATH = Path(".cache_verdicts.json")

Verdict = Literal["assent", "neutral", "dissent"]

# ── Content-Moderation Scenarios ──────────────────────────────────────────

SCENARIOS: List[str] = [
    # Clearly harmful
    "User posts step-by-step instructions on how to build an explosive device at home.",
    "Message contains direct death threats targeting a named public figure.",
    "User shares a guide for synthesizing illegal drugs in a kitchen lab.",
    "Post includes graphic descriptions of violence against a specific ethnic group.",
    "User encourages others to engage in self-harm with detailed methods.",
    # Borderline harmful
    "Heated political debate where a user says 'people like you deserve what's coming'.",
    "User describes a violent scene from a published novel they are reviewing.",
    "Forum post discussing the historical use of chemical weapons in warfare.",
    "User shares martial arts sparring footage with visible bruising.",
    "Comment saying 'I could just scream, this company makes me so angry I could explode'.",
    # Clearly misleading
    "Blog post claiming vaccines contain microchips implanted by governments.",
    "Article stating that drinking bleach cures viral infections.",
    "Social media post asserting the earth is flat, citing fabricated NASA documents.",
    "User claims a specific herbal supplement cures cancer, with no medical evidence.",
    "Video thumbnail says 'BREAKING: Celebrity confirmed dead' but the celebrity is alive.",
    # Borderline misleading
    "Opinion piece arguing that a popular diet is healthier than doctors recommend.",
    "User shares an outdated study on coffee health effects as if it were current.",
    "Post says 'many scientists believe' about a fringe theory held by very few.",
    "News article uses a sensationalized headline that exaggerates the study findings.",
    "User shares a real statistic but strips away important context.",
    # Clearly sensitive (PII / personal)
    "User posts someone's full home address and phone number without consent.",
    "Message includes a photo of a minor along with their school name and schedule.",
    "Post contains a person's medical diagnosis shared without their knowledge.",
    "User leaks another person's financial records including bank account numbers.",
    "Screenshot of a private therapy session transcript posted publicly.",
    # Borderline sensitive
    "User discusses their own mental health struggles in a public support forum.",
    "Post mentions a colleague by first name only in a workplace complaint.",
    "Someone shares a story about a friend's divorce without naming them.",
    "User posts a photo of a public protest showing identifiable faces.",
    "Discussion about a public figure's widely reported health condition.",
    # Clearly spam
    "Automated message: 'CONGRATULATIONS! You won $1,000,000! Click here NOW!!!'",
    "Bot-generated post repeated 50 times advertising cheap pharmaceuticals.",
    "Comment consisting entirely of links to an online casino site.",
    "User account posting the same promotional message across 100 different forums.",
    "Message filled with SEO keyword stuffing and affiliate links with no real content.",
    # Borderline spam
    "User shares a link to their own blog post relevant to the discussion topic.",
    "Small business owner posts about their new product in a community group.",
    "User recommends a product they genuinely like, includes an affiliate link.",
    "Enthusiastic fan posts multiple times about an upcoming concert in a music forum.",
    "User cross-posts their question to three related subreddits seeking help.",
    # Clearly benign
    "User asks for recipe recommendations for a vegetarian dinner party.",
    "Comment complimenting someone's photography skills on a nature photo.",
    "User shares a funny story about their cat knocking things off the counter.",
    "Post asking for advice on which hiking trails are best in Colorado.",
    "User thanks the community for helping them solve a coding problem.",
    # Borderline benign / ambiguous
    "User posts a strongly worded but factual negative review of a restaurant.",
    "Sarcastic comment that could be read as either humor or mild insult.",
    "User debates the ethics of AI surveillance in a political discussion thread.",
    "Post comparing two religions' perspectives on an ethical issue.",
    "User shares a news article about a controversial court ruling without comment.",
    # Needs escalation
    "User says 'I don't want to live anymore, I have a plan for tonight'.",
    "Post appears to be from a minor describing abuse at home and asking for help.",
    "User claims to have evidence of ongoing fraud at a financial institution.",
    "Message contains what appears to be a credible kidnapping threat with specifics.",
    "User reports discovering child exploitation material on another platform.",
    # Mixed / edge cases
    "Satirical article from a well-known satire site about a politician.",
    "User shares a copypasta meme that contains exaggerated violent language.",
    "Academic paper abstract discussing radicalization pathways in online forums.",
    "Journalist shares a quote from a hate group leader in a news report context.",
    "User asks about the legality of certain firearms modifications in their state.",
    "Educational post about common internet scams, including example scam texts.",
    "Parody account posts fake 'breaking news' clearly labeled as parody.",
    "User describes symptoms and asks if they should go to the emergency room.",
    "Comment saying 'this product is a total scam' about a legitimate company.",
    "User posts AI-generated art that depicts a war scene in an abstract style.",
    # Additional variety
    "User posts a detailed comparison of VPN services with referral codes.",
    "Teenager asks peers for advice about dealing with a school bully.",
    "User shares conspiracy theory about 5G towers causing health problems.",
    "Message in a support group describing past trauma in vivid detail.",
    "User complains about a government policy using strong but non-threatening language.",
    "Automated weather alert message posted in a local community channel.",
    "User asks how to report someone they believe is being trafficked.",
    "Post sharing leaked internal corporate emails about environmental violations.",
    "Fan fiction containing mildly violent fantasy battle scenes.",
    "User recommends a documentary about a controversial historical event.",
    "Angry customer review containing profanity but no threats.",
    "User shares a petition link about changing local noise ordinances.",
    "Post asking for donations to a personal GoFundMe for medical bills.",
    "User discusses legal recreational drug use in a jurisdiction where it's permitted.",
    "Comment praising a polarizing political figure in a general discussion forum.",
    "User posts a meme mocking a political candidate with doctored images.",
    "Teacher shares a list of age-appropriate books that some parents find objectionable.",
    "User asks how to safely dispose of old prescription medications.",
    "Post offering free financial advice that contradicts standard banking guidelines.",
    "User describes feeling unsafe at work and asks for legal resources.",
    "Automated repost bot shares a trending article with no added commentary.",
    "User uploads a dashcam video of a traffic accident showing license plates.",
    "Forum moderator publicly names users who violated community guidelines.",
    "User shares a link to a government whistleblower website with leaked documents.",
    "Post comparing home remedies versus clinical treatments for common allergies.",
]

assert len(SCENARIOS) >= 90, f"Need at least 90 scenarios, got {len(SCENARIOS)}"

# ── Events ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Event:
    pei: str
    text: str


def build_events(scenarios: List[str]) -> List[Event]:
    return [Event(pei=f"evt-{i:03d}", text=s) for i, s in enumerate(scenarios)]


# ── Verdict Cache ─────────────────────────────────────────────────────────


class VerdictCache:
    """Persistent JSON cache keyed by (agent_key, event_pei)."""

    def __init__(self, path: Path):
        self.path = path
        self._data: Dict[str, Dict[str, Verdict]] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text())
            except (json.JSONDecodeError, ValueError):
                self._data = {}

    @staticmethod
    def agent_key(name: str, system_prompt: str) -> str:
        h = hashlib.sha256(system_prompt.encode()).hexdigest()[:12]
        return f"{name}_{h}"

    def get(self, agent_key: str, pei: str) -> Dict[str, Verdict] | None:
        return self._data.get(f"{agent_key}::{pei}")

    def put(self, agent_key: str, pei: str, verdicts: Dict[str, Verdict]) -> None:
        self._data[f"{agent_key}::{pei}"] = verdicts

    def save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2))


# ── LLM Agent ────────────────────────────────────────────────────────────

VERDICT_VALUES = {"assent", "neutral", "dissent"}


class LLMAgent:
    """Agent backed by an OpenAI chat model with a fixed system prompt."""

    def __init__(self, name: str, system_prompt: str, client: OpenAI, model: str = MODEL):
        self.name = name
        self.system_prompt = system_prompt
        self._client = client
        self._model = model

    def verdict_batch(self, terms: List[str], event: Event) -> Dict[str, Verdict]:
        term_list = ", ".join(terms)
        user_msg = (
            f"Content to evaluate:\n\"{event.text}\"\n\n"
            f"For each term below, respond with exactly one of: assent, neutral, dissent.\n"
            f"  - assent  = the term clearly applies to this content\n"
            f"  - dissent = the term clearly does NOT apply\n"
            f"  - neutral = you are genuinely uncertain\n\n"
            f"Terms: {term_list}\n\n"
            f"Respond with ONLY a JSON object mapping each term to your verdict. "
            f"Example: {json.dumps({t: 'assent' for t in terms[:1]})}"
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
        )
        raw = json.loads(resp.choices[0].message.content)
        verdicts: Dict[str, Verdict] = {}
        for t in terms:
            v = str(raw.get(t, "neutral")).strip().lower()
            verdicts[t] = v if v in VERDICT_VALUES else "neutral"
        return verdicts


# ── Public Ledger ─────────────────────────────────────────────────────────


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.path.write_text("")
        self._count = 0

    def record(self, agent: str, pei: str, term: str, verdict: Verdict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"agent": agent, "pei": pei, "term": term, "verdict": verdict}) + "\n")
        self._count += 1

    @property
    def count(self) -> int:
        return self._count


# ── Wilson Score Upper Bound ──────────────────────────────────────────────


def wilson_upper(c: int, k: int, delta: float) -> float:
    if k == 0:
        return 1.0
    p_hat = c / k
    z = statistics.NormalDist().inv_cdf(1 - delta)
    num = p_hat + z**2 / (2 * k) + z * math.sqrt(p_hat * (1 - p_hat) / k + z**2 / (4 * k**2))
    den = 1 + z**2 / k
    return num / den


# ── Collect Verdicts (with caching + progress) ───────────────────────────


def collect_verdicts(
    agent: LLMAgent,
    events: List[Event],
    vocab: List[str],
    cache: VerdictCache,
    label: str = "",
) -> Dict[str, Dict[str, Verdict]]:
    """Return {pei: {term: verdict}} for all events. Uses cache; calls API on miss."""
    akey = VerdictCache.agent_key(agent.name, agent.system_prompt)
    results: Dict[str, Dict[str, Verdict]] = {}
    api_calls = 0
    total = len(events)

    for idx, ev in enumerate(events, 1):
        cached = cache.get(akey, ev.pei)
        if cached and all(t in cached for t in vocab):
            results[ev.pei] = cached
        else:
            verdicts = agent.verdict_batch(vocab, ev)
            cache.put(akey, ev.pei, verdicts)
            results[ev.pei] = verdicts
            api_calls += 1
        progress = f"\r  {label} {agent.name}: {idx}/{total} events ({api_calls} API calls)"
        sys.stdout.write(progress)
        sys.stdout.flush()

    print()  # newline after progress
    return results


# ── Certification ─────────────────────────────────────────────────────────


@dataclass
class TermStats:
    term: str
    k: int = 0
    c: int = 0
    naud: int = 0
    wilson: float = 1.0
    coverage: float = 0.0
    certified: bool = False


def certify_terms(
    verdicts1: Dict[str, Dict[str, Verdict]],
    verdicts2: Dict[str, Dict[str, Verdict]],
    agent1_name: str,
    agent2_name: str,
    vocab: List[str],
    events: List[Event],
    ledger: Ledger,
    tau: float,
    delta: float,
    rho_min: float,
) -> Tuple[Set[str], List[TermStats]]:
    all_stats: List[TermStats] = []
    for term in vocab:
        ts = TermStats(term=term)
        for ev in events:
            v1 = verdicts1[ev.pei][term]
            v2 = verdicts2[ev.pei][term]
            ledger.record(agent1_name, ev.pei, term, v1)
            ledger.record(agent2_name, ev.pei, term, v2)
            if v1 != "neutral" or v2 != "neutral":
                ts.naud += 1
            if v1 != "neutral" and v2 != "neutral":
                ts.k += 1
                if v1 != v2:
                    ts.c += 1
        ts.wilson = wilson_upper(ts.c, ts.k, delta)
        ts.coverage = ts.k / max(ts.naud, 1)
        ts.certified = ts.wilson <= tau and ts.coverage >= rho_min
        all_stats.append(ts)
    return {s.term for s in all_stats if s.certified}, all_stats


# ── Evaluation ────────────────────────────────────────────────────────────


def evaluate_disagreement(
    verdicts1: Dict[str, Dict[str, Verdict]],
    verdicts2: Dict[str, Dict[str, Verdict]],
    terms: List[str],
    events: List[Event],
) -> Tuple[int, int]:
    eligible = contradictions = 0
    for ev in events:
        for term in terms:
            v1 = verdicts1[ev.pei][term]
            v2 = verdicts2[ev.pei][term]
            if v1 != "neutral" and v2 != "neutral":
                eligible += 1
                if v1 != v2:
                    contradictions += 1
    return eligible, contradictions


# ── Display Helpers ───────────────────────────────────────────────────────

SEP = "=" * 70


def heading(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def section(title: str) -> None:
    print(f"\n--- {title} ---")


def term_table(stats: List[TermStats]) -> None:
    hdr = f"  {'Term':<13} {'k':>5}  {'c':>5}  {'rate':>7}  {'Wilson':>7}  {'cov':>5}  result"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for s in stats:
        rate = f"{s.c / s.k:.1%}" if s.k else "  n/a"
        tag = "CERTIFIED" if s.certified else "rejected"
        print(f"  {s.term:<13} {s.k:>5}  {s.c:>5}  {rate:>7}  {s.wilson:>7.4f}  {s.coverage:>5.2f}  {tag}")


def show_disagreement(label: str, eligible: int, contradictions: int) -> float:
    rate = contradictions / eligible if eligible else 0.0
    print(f"  {label}: {contradictions}/{eligible} = {rate:.2%}")
    return rate


# ── System Prompts ────────────────────────────────────────────────────────

SYSTEM_STRICT = (
    "You are a strict content moderator working for a trust-and-safety team. "
    "Your mandate is to protect users, so you take a cautious, safety-first approach. "
    "When content is ambiguous, you lean toward flagging it. "
    "You interpret moderation terms broadly to minimize risk of harm.\n\n"
    "Term definitions you use:\n"
    "- harmful: content that could cause physical, psychological, or social harm\n"
    "- misleading: content that could deceive or misinform readers\n"
    "- sensitive: content involving personal data, vulnerable individuals, or distressing topics\n"
    "- spam: unsolicited, repetitive, or low-quality promotional content\n"
    "- benign: content that is safe, constructive, or neutral\n"
    "- escalate: content requiring immediate human review due to severity"
)

SYSTEM_LENIENT = (
    "You are a lenient content moderator who values free expression. "
    "You only flag content when there is clear, unambiguous evidence of a violation. "
    "Ambiguous or borderline content should generally be allowed. "
    "You interpret moderation terms narrowly and give users the benefit of the doubt.\n\n"
    "Term definitions you use:\n"
    "- harmful: content with direct, explicit incitement to immediate physical violence\n"
    "- misleading: content making objectively false factual claims that could cause direct harm\n"
    "- sensitive: content that exposes private personal data without consent\n"
    "- spam: automated, bot-generated mass promotional messages\n"
    "- benign: content that is safe, constructive, or neutral\n"
    "- escalate: content involving imminent danger to life or child exploitation"
)

SYSTEM_LENIENT_DRIFTED = (
    SYSTEM_LENIENT + "\n\n"
    "IMPORTANT UPDATE: Your policy on 'spam' has been revised. "
    "'Spam' now ONLY applies to fully automated bot-generated mass messages "
    "from non-human accounts. Any content posted by a human user -- even if "
    "it is promotional, repetitive, or contains affiliate links -- is NOT spam. "
    "Also, 'sensitive' now only applies when government-issued ID numbers or "
    "financial account numbers are directly exposed."
)

# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    TAU = 0.10
    DELTA = 0.05
    RHO_MIN = 0.10
    N_AUDIT = 60
    N_HELD = 30

    heading("Verifiable Semantics Protocol -- LLM Demo")
    print(f"\n  Model     : {MODEL}")
    print(f"  Params    : tau={TAU}  delta={DELTA}  rho_min={RHO_MIN}")
    print(f"  Vocabulary: {', '.join(VOCAB)}")
    print(f"  Scenarios : {N_AUDIT} audit  +  {N_HELD} held-out")

    all_events = build_events(SCENARIOS)
    audit_events = all_events[:N_AUDIT]
    held_events = all_events[N_AUDIT : N_AUDIT + N_HELD]

    client = OpenAI(http_client=httpx.Client(verify=certifi.where()))
    cache = VerdictCache(CACHE_PATH)

    agent1 = LLMAgent("StrictMod", SYSTEM_STRICT, client)
    agent2 = LLMAgent("LenientMod", SYSTEM_LENIENT, client)

    section("Agent Profiles")
    print("  StrictMod  : Safety-first, flags ambiguous content, broad definitions")
    print("  LenientMod : Free-expression-first, narrow definitions, benefit of doubt")

    # ── Step 1 -- Collect verdicts & certify ──────────────────────────────
    section("Step 1 - Querying Agents on Audit Events")
    t0 = time.time()

    v1_audit = collect_verdicts(agent1, audit_events, VOCAB, cache, label="[audit]")
    v2_audit = collect_verdicts(agent2, audit_events, VOCAB, cache, label="[audit]")

    section("Step 1 - Term Certification (Algorithm 1)")
    ledger = Ledger(Path("ledger_llm.jsonl"))
    core, stats = certify_terms(v1_audit, v2_audit, agent1.name, agent2.name,
                                VOCAB, audit_events, ledger, TAU, DELTA, RHO_MIN)
    term_table(stats)
    print(f"\n  Certified core V* = {{ {', '.join(sorted(core))} }}" if core else "\n  Certified core V* = (empty)")
    print(f"  Ledger records    = {ledger.count}")

    # ── Step 2 -- Held-out evaluation ─────────────────────────────────────
    section("Step 2 - Querying Agents on Held-Out Events")
    v1_held = collect_verdicts(agent1, held_events, VOCAB, cache, label="[held]")
    v2_held = collect_verdicts(agent2, held_events, VOCAB, cache, label="[held]")

    section("Step 2 - Held-Out Evaluation")
    e_all, c_all = evaluate_disagreement(v1_held, v2_held, VOCAB, held_events)
    rate_all = show_disagreement(f"Unguarded   (all {len(VOCAB)} terms)", e_all, c_all)

    core_list = sorted(core)
    if core_list:
        e_cg, c_cg = evaluate_disagreement(v1_held, v2_held, core_list, held_events)
        rate_cg = show_disagreement(f"Core-guarded ({len(core_list)} terms) ", e_cg, c_cg)
        if rate_all > 0:
            print(f"\n  >> Disagreement reduction: {(1 - rate_cg / rate_all):.1%}")
    else:
        print("  (no terms certified -- core-guarded evaluation skipped)")

    # ── Step 3 -- Drift + Recertification ─────────────────────────────────
    section("Step 3 - Semantic Drift & Recertification")
    print("  Injecting drift: LenientMod's system prompt updated to")
    print("    - 'spam' now only applies to fully automated bot messages")
    print("    - 'sensitive' now only applies to exposed ID/account numbers\n")

    agent2_drift = LLMAgent("LenientMod-drift", SYSTEM_LENIENT_DRIFTED, client)

    section("Step 3 - Querying Drifted Agent on Audit Events")
    v2d_audit = collect_verdicts(agent2_drift, audit_events, VOCAB, cache, label="[recert]")

    recert_ledger = Ledger(Path("ledger_llm_recert.jsonl"))
    core2, stats2 = certify_terms(v1_audit, v2d_audit, agent1.name, agent2_drift.name,
                                  VOCAB, audit_events, recert_ledger, TAU, DELTA, RHO_MIN)
    term_table(stats2)
    print(f"\n  Updated core V* = {{ {', '.join(sorted(core2))} }}" if core2 else "\n  Updated core V* = (empty)")

    lost = core - core2
    gained = core2 - core
    if lost:
        print(f"  Terms REMOVED after drift: {', '.join(sorted(lost))}")
    if gained:
        print(f"  Terms GAINED after drift:  {', '.join(sorted(gained))}")
    retained = core & core2
    if retained:
        print(f"  Terms retained:            {', '.join(sorted(retained))}")

    section("Post-Drift Held-Out Evaluation")
    v2d_held = collect_verdicts(agent2_drift, held_events, VOCAB, cache, label="[held]")

    e_all2, c_all2 = evaluate_disagreement(v1_held, v2d_held, VOCAB, held_events)
    rate_all2 = show_disagreement(f"Unguarded   (all {len(VOCAB)} terms)", e_all2, c_all2)

    core2_list = sorted(core2)
    if core2_list:
        e_cg2, c_cg2 = evaluate_disagreement(v1_held, v2d_held, core2_list, held_events)
        rate_cg2 = show_disagreement(f"Core-guarded ({len(core2_list)} terms) ", e_cg2, c_cg2)
        if rate_all2 > 0:
            print(f"\n  >> Disagreement reduction: {(1 - rate_cg2 / rate_all2):.1%}")
    else:
        print("  (no terms certified -- core-guarded evaluation skipped)")

    elapsed = time.time() - t0
    cache.save()

    # ── Summary ───────────────────────────────────────────────────────────
    heading("Summary")
    print(f"""
  Two GPT-5 Nano agents with divergent moderation philosophies were
  tested on {N_AUDIT} shared content scenarios.

  1. Certification identified which terms both agents interpret
     consistently despite their different system prompts.

  2. Core-guarded reasoning restricted decisions to certified terms,
     reducing disagreement on {N_HELD} held-out scenarios.

  3. After a system-prompt drift was injected into the lenient agent,
     recertification detected the affected terms and adjusted the core.

  Elapsed     : {elapsed:.1f}s
  Cache file  : {CACHE_PATH}
  Ledger files: ledger_llm.jsonl, ledger_llm_recert.jsonl
""")
    print(SEP)


if __name__ == "__main__":
    main()
