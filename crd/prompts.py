"""Prompt templates.

REVIEW_* and JUDGE_* are copied from the paper appendix (App. A review prompt, App. B T-LCM judge
prompt). INITIAL_* (round k=0) and the CODE/LOGIC judge checklists are not given in the paper (ASSUMED).
"""
from __future__ import annotations

# Paper domains are MATH, CODE, LOGIC. SCP-116K (STEM) uses the MATH criteria (ASSUMED).
PROMPT_DOMAIN = {"math": "MATH", "stem": "MATH", "code": "CODE", "logic": "LOGIC"}

# ---------------------------------------------------------------- round k = 0 (ASSUMED)
INITIAL_SYSTEM = (
    "You are an expert problem solver in mathematics, programming and logical deduction. "
    "Solve the problem with clear, numbered reasoning steps."
)
INITIAL_USER = """[PROBLEM]
{problem}

[DOMAIN]
{domain}

[OUTPUT FORMAT]
<think>
[Your step-by-step reasoning. Separate steps with a blank line.]
</think>

<answer>
[{answer_hint}]
</answer>"""

ANSWER_HINT = {
    "MATH": "Final answer only, in \\boxed{}",
    "CODE": "A complete Python 3 program in one ```python code block that reads stdin and writes stdout, "
    "or the requested function",
    "LOGIC": "Final answer only",
}

# ---------------------------------------------------------------- App. A review prompt (PAPER)
REVIEW_SYSTEM = """You are an expert reasoning evaluator specializing in mathematical problem-solving, code generation, and logical deduction. Your task is to critically review a reasoning chain from another model and generate an improved solution.

Be rigorous and critical in your evaluation. Do not accept superficially correct answers--identify subtle logical gaps, unstated assumptions, and potential edge cases that the original solution may have overlooked."""

REVIEW_USER = """[PROBLEM]
{problem}

[DOMAIN]
{domain}

[PEER REASONING CHAIN]
The following is a reasoning chain from another teacher model. Your task is to review it critically and improve upon it.

{peer_blocks}

[REVIEW INSTRUCTIONS]
Analyze the peer chain thoroughly. Your review must cover both general reasoning quality and domain-specific criteria.

=== General Reasoning Criteria ===
1. Logical Flow:
   - reasoning:coherence - Are transitions between steps justified?
   - reasoning:completeness - Are all necessary steps present?
   - reasoning:assumptions - Are implicit assumptions stated and valid?

2. Error Detection:
   - reasoning:contradiction - Does any step contradict previous ones?
   - reasoning:circular - Is there circular reasoning?
   - reasoning:leap - Are there unjustified logical leaps?

3. Quality Assessment:
   - reasoning:clarity - Is the reasoning clear and followable?
   - reasoning:efficiency - Is the solution unnecessarily verbose?
   - reasoning:novelty - Does it offer creative insights?

=== Domain-Specific Criteria ===

{domain_criteria}

[TASK]
Based on your critical review:
1. Identify ALL errors, gaps, and weaknesses (be thorough, not lenient)
2. Note any strengths worth preserving
3. Generate an improved reasoning chain that fixes identified issues

[OUTPUT FORMAT]
<review>
[Critical analysis of the peer chain]
- Strengths: [What to preserve]
- Weaknesses: [Errors, gaps, issues found - be specific with tags]
- Verdict: [ACCEPT_WITH_MINOR_FIXES | NEEDS_MAJOR_REVISION | REJECT_AND_REDO]
</review>

<think>
[Your improved step-by-step reasoning that addresses all identified issues]
</think>

<answer>
[Final answer]
</answer>"""

PEER_BLOCK = "--- Other Teacher's Output ---\n{chain}"

# The appendix lists all three blocks under "[If MATH]/[If CODE]/[If LOGIC]"; only the matching block
# is inserted here (ASSUMED).
REVIEW_DOMAIN_CRITERIA = {
    "MATH": """[If MATH]:
   - math:algebraic_validity - Are algebraic manipulations correct?
   - math:arithmetic - Are calculations accurate?
   - math:constraint_satisfaction - Are problem constraints respected?
   - math:case_coverage - Are all cases (including edge cases) handled?
   - math:theorem_applicability - Are theorems applied with valid preconditions?
   - math:unit_consistency - Are units handled correctly (if applicable)?""",
    "CODE": """[If CODE]:
   - code:compilable - Does the code compile/run without syntax errors?
   - code:correctness - Does it produce correct output for given inputs?
   - code:edge_cases - Are boundary conditions handled?
   - code:efficiency - Is time/space complexity reasonable?
   - code:readability - Is the code well-structured and readable?
   - code:error_handling - Are potential runtime errors handled?""",
    "LOGIC": """[If LOGIC]:
   - logic:premise_validity - Are premises clearly stated and valid?
   - logic:inference_rules - Are deduction rules correctly applied?
   - logic:quantifier_scope - Are quantifiers (all, some, none) used correctly?
   - logic:negation - Are negations handled properly?
   - logic:counterexample - Has the solution considered counterexamples?
   - logic:soundness - Is the argument logically sound?""",
}

# ---------------------------------------------------------------- App. B judge prompt (PAPER)
JUDGE_SYSTEM = (
    "You are a Mathematics Olympiad Judge. Evaluate the given reasoning step using the T-LCM protocol."
)

JUDGE_USER = """[DOMAIN] {domain}

[RUBRIC]
- 10.0 (Rigorous): Flawless deduction, all constraints satisfied, all cases covered.
- 8.0-9.9 (Valid): Correct logic but contains redundancy or non-standard notation.
- 6.0-7.9 (Minor Slip): Execution errors (calculation, sign, transcription, off-by-one) with correct structure.
- 3.0-5.9 (Structural Flaw): Reasoning errors (constraint violation, theorem misuse, missing cases).
- 0.0-2.9 (Critical Failure): Hallucination, logical leap, circular reasoning, contradiction.

[DECISION BOUNDARIES]
- 8.0 vs 7.9: Does inefficiency obscure the argument? (Yes -> below 8.0)
- 6.0 vs 5.9: Can error be fixed by changing a single value? (Yes -> 6.0+)
- 3.0 vs 2.9: Is there any mathematical basis? (Yes -> 3.0+)

[DOMAIN-SPECIFIC CHECKLIST: {domain}]
{domain_checklist}

[INPUT]
Problem: {problem}
Previous Steps: {history}
Current Step: {current_step}

[OUTPUT FORMAT]
Score: [0.0-10.0]
Error Type: [None | Calculation | Sign | Transcription | Off-by-One | Constraint Violation | Theorem Misuse | Missing Case | Hallucination | Logical Leap | Circular | Contradiction | Irrelevance]
Rationale: [Brief explanation]"""

# App. B "Domain-Specific Checklists" (PAPER for the four math areas; code/logic ASSUMED from App. A).
JUDGE_CHECKLISTS = {
    "algebra": "Check sign consistency, factoring validity, inequality direction, and domain restrictions.",
    "geometry": "Verify diagram consistency, angle/length properties, and similarity/congruence conditions.",
    "number theory": "Validate modular arithmetic, divisibility claims, and integer constraints.",
    "combinatorics": "Examine counting methods, overcounting adjustments, and boundary conditions.",
    "code": "Check that the code compiles, produces correct output, handles edge cases and runtime errors.",
    "logic": "Check premise validity, inference rules, quantifier scope, negations and counterexamples.",
}

# Phase 1 of T-LCM: problem-level domain classification (keyword rule; ASSUMED).
_AREA_KEYWORDS = {
    "geometry": ("triangle", "circle", "angle", "polygon", "radius", "perimeter", "area of", "square"),
    "number theory": ("divisible", "prime", "remainder", "mod ", "modulo", "gcd", "lcm", "integer"),
    "combinatorics": ("how many ways", "probability", "choose", "arrangements", "permutation", "combination"),
}


def math_area(problem: str) -> str:
    text = problem.lower()
    best, hits = "algebra", 0
    for area, words in _AREA_KEYWORDS.items():
        n = sum(w in text for w in words)
        if n > hits:
            best, hits = area, n
    return best


# Student prompt for training and evaluation (ASSUMED; the standard R1-distill math instruction).
STUDENT_SUFFIX = {
    "MATH": "Please reason step by step, and put your final answer within \\boxed{}.",
    "CODE": "Please reason step by step, then give a complete Python 3 solution in a ```python code block.",
    "LOGIC": "Please reason step by step, and give the final answer in <answer></answer> tags.",
}


def student_prompt(problem: dict) -> str:
    return f"{problem['problem'].strip()}\n\n{STUDENT_SUFFIX[PROMPT_DOMAIN[problem['domain']]]}"


def initial_messages(problem: str, domain: str) -> list[dict]:
    d = PROMPT_DOMAIN[domain]
    user = INITIAL_USER.format(problem=problem, domain=d, answer_hint=ANSWER_HINT[d])
    return [{"role": "system", "content": INITIAL_SYSTEM}, {"role": "user", "content": user}]


def review_messages(problem: str, domain: str, peer_chains: list[str]) -> list[dict]:
    d = PROMPT_DOMAIN[domain]
    peers = "\n\n".join(PEER_BLOCK.format(chain=c) for c in peer_chains)
    user = REVIEW_USER.format(
        problem=problem, domain=d, peer_blocks=peers, domain_criteria=REVIEW_DOMAIN_CRITERIA[d]
    )
    return [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": user}]


def judge_messages(problem: str, domain: str, history: list[str], step: str) -> list[dict]:
    area = math_area(problem) if domain in ("math", "stem") else domain
    hist = "\n\n".join(f"[{i + 1}] {h}" for i, h in enumerate(history)) or "(none)"
    user = JUDGE_USER.format(
        domain=area,
        domain_checklist=JUDGE_CHECKLISTS[area],
        problem=problem,
        history=hist,
        current_step=step,
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
