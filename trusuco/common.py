"""Shared pieces: prompts, the summary state, model settings, answer grading and I/O.

The carried state is spliced into the solver's own assistant turn and decoding continues there (no new user turn):

    chat(question) + STATE + "\\n\\n" + last K raw tokens

where STATE is one or more summaries, each starting with VOICE_OPENER. Every string below is byte-identical to the
code that produced the paper's numbers.
"""
from __future__ import annotations

import gzip
import json
import os
import re

# --------------------------------------------------------------------------- #
#                                   solver                                     #
# --------------------------------------------------------------------------- #

# DeepSeek's own recommendation for R1-distill: no system prompt, the instruction in the user turn, T=0.6, top_p=0.95.
SOLVER_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SOLVER_T, SOLVER_TOP_P = 0.6, 0.95
SOLVER_PATH = os.environ.get("TRUSUCO_R1_PATH", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")

# What the solver sees when its thinking budget is gone. The same text for every method, so the forced answer is
# symmetric. ANSWER_TOKENS: the answer after </think>, outside the budget.
FORCE_CLOSE = ("\n\nI have run out of thinking budget, so I will stop here and "
               "give my final answer.\n</think>\n\n")
ANSWER_TOKENS = 1024

# Whole-prompt templates: "mt" is the Markovian Thinker's prompt (the instruction after a blank line), used for
# Delethink with the R1 solver under its authors' settings.
SOLVER_TEMPLATES = {"mt": "{question}\n\n{instr}"}


def solver_prompt(tok, question, variant=None):
    if variant in SOLVER_TEMPLATES:
        content = SOLVER_TEMPLATES[variant].format(question=question.strip(), instr=SOLVER_INSTRUCTION)
    else:
        assert variant is None, variant
        content = f"{question.strip()}\n{SOLVER_INSTRUCTION}"
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------- #
#                                 summariser                                   #
# --------------------------------------------------------------------------- #

# The summary is written as the solver's own, shorter thinking. Every summary is prefixed with VOICE_OPENER.
SUMMARY_PROMPT_VOICE = """Below is a maths problem and the beginning of my own reasoning about it. The reasoning was cut off partway, so it may stop mid-thought.

Rewrite my reasoning as a much shorter version of itself, in the same voice and style as the original: first person, thinking out loud ("So,", "Let me", "Hmm,", "Wait,"), plain sentences and short lines, and the same notation (LaTeX with \\( \\)). Keep every result, equation and quantity that has been established, in the order I found them, copied exactly. Drop false starts, repeated checks and explanations.{fold}

Do not add anything that is not in my reasoning, do not take the work further, and do not fix anything that looks wrong.

Do not describe the reasoning from the outside: no "the attempt", "the work stopped", "I have established", no notes, headings, bullet summaries or bold text. It must read as if I had simply thought more concisely from the start.

{ending} {length}

### PROBLEM
{problem}
{earlier}
### MY REASONING SO FAR
{latest}"""

# The rewrite must end on the reasoning's last line, given separately.
VOICE_ENDING_ANCHOR = ("End your rewrite with my last line, copied exactly as shown under "
                       "MY LAST LINE, even though it is cut off mid-way.")
VOICE_OPENER = "Okay, so let me recap where I am.\n\n"

# The paper's prompt ("recap") replaces the template's keep-every-result sentence with this one.
KEEP_ALL_SENTENCE = ("Keep every result, equation and quantity that has been established, in the order I found them, "
                     "copied exactly.")
RECAP_SENTENCE = ("Keep the results and quantities I will still need, copied exactly, each with a short account of how I "
                  "got it; what I have finished with can be shortened to a line.")
SUMMARY_WORDS = 250          # "Use at most 250 words."


def last_line(text, max_chars=300):
    """The reasoning's final line (after the last newline), at most max_chars."""
    line = text.rstrip("\n").split("\n")[-1]
    return line[-max_chars:]


def summary_prompt(problem, latest, words=SUMMARY_WORDS):
    """The summariser's user message for the part of the window before the retained tail (`latest`). Earlier
    summaries are never shown (append and sink layouts: each summary covers only its own window)."""
    body = SUMMARY_PROMPT_VOICE.format(
        fold="",
        ending=VOICE_ENDING_ANCHOR,
        length=f"Use at most {words} words.",
        problem=problem.strip(),
        earlier="",
        latest=latest.strip())
    body += f"\n\n### MY LAST LINE\n{last_line(latest)}"
    assert KEEP_ALL_SENTENCE in body
    return body.replace(" " + KEEP_ALL_SENTENCE, " " + RECAP_SENTENCE)


# Per-model chat handling and sampling of the summarisers. A trained checkpoint uses its base model's entry.
SUMMARISERS = {
    "qwen3-4b": dict(path=os.environ.get("TRUSUCO_QWEN3_4B_PATH", "Qwen/Qwen3-4B-Instruct-2507"),
                     template_kwargs={}, suffix="", T=0.7, top_p=0.8, top_k=20),
    "qwen3-1.7b": dict(path=os.environ.get("TRUSUCO_QWEN3_1P7B_PATH", "Qwen/Qwen3-1.7B"),
                       template_kwargs={"enable_thinking": False}, suffix="", T=0.7, top_p=0.8, top_k=20),
}


def summariser_prompt(tok, spec, content):
    return tok.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, **spec["template_kwargs"]) + spec["suffix"]


THINK_TAGS = re.compile(r"</?\s*think\s*>", re.I)
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.I | re.DOTALL)


def clean_notes(text):
    """A summary goes inside the solver's reasoning; a stray think tag would open or close it."""
    text = THINK_BLOCK.sub("", text or "")
    text = THINK_TAGS.sub("", text)
    return text.strip()


def finish_summary(text):
    """What the solver receives: the cleaned summary with the fixed opener (empty stays empty)."""
    text = clean_notes(text)
    return VOICE_OPENER + text if text else text


def ids(tok, text):
    return tok(text, add_special_tokens=False).input_ids


# --------------------------------------------------------------------------- #
#                                   grading                                    #
# --------------------------------------------------------------------------- #

def last_boxed(text):
    """Contents of the last \\boxed{...}, braces balanced; None if absent, or if that last box is cut off unclosed
    (a solver looping on \\boxed{X} until the answer-token cap), even if an earlier box is complete."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def extract_answer(final_text, thinking=True):
    """The answer is read from after </think> only. thinking=False (a non-thinking solver, e.g. Qwen3-4B-Instruct-2507,
    which never writes </think> unless forced): the last \\boxed{} of the text; the caller passes only the solver's own
    last generation, not the summaries before it."""
    if not thinking and "</think>" not in final_text:
        return last_boxed(final_text)
    after = final_text.split("</think>")[-1] if "</think>" in final_text else None
    return last_boxed(after) if after is not None else None


def normalise_int(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").replace("\\!", "").strip()
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    m = re.fullmatch(r"[+-]?\d+(?:\.0+)?", s)
    return int(re.sub(r"\.0+$", "", s)) if m else None


def is_correct(pred, gold):
    """Integer gold (AIME, BeyondAIME): compare as integers; an unparsable prediction is wrong. Any other gold: exact
    match after stripping whitespace (the paper's tables rescore HMMT with math-verify and Reasoning Gym with its
    verifier, see trusuco/score)."""
    g = normalise_int(str(gold))
    if g is None:
        return pred is not None and pred.strip() == str(gold).strip()
    p = normalise_int(pred)
    return p is not None and p == g


# --------------------------------------------------------------------------- #
#                                     I/O                                      #
# --------------------------------------------------------------------------- #

def read_jsonl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
