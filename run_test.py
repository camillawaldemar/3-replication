"""
Replication of the multi-document question answering test in
"Lost in the Middle: How Language Models Use Long Contexts" (Liu et al., 2024).

Each question is asked with 20 documents, where only one contains the answer. The
document with the answer is placed as number 1, 5, 10, 15 or 20. Each question is
also asked without documents, to see what the model already knows.

Data, prompts and the scoring rule are the paper's own (folder original_materials).
One thing is added: all models are told to answer in one short sentence. In a first
trial without it, 28 of 30 answers from Claude Haiku 5.5 were cut off at 100 tokens.
Answers are saved as they arrive. If the run stops, start it again and it continues.
"""
import csv
import gzip
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------- Settings
N_QUESTIONS = 500  # 5 = small trial run. Change to 500 for the full test.

MODELS = ["gpt-4o-mini-2024-07-18", "gpt-6-luna", "claude-haiku-5-5"]
POSITIONS = [1, 5, 10, 15, 20]  # place of the document with the answer
NO_DOCUMENTS = "no documents"
MAX_TOKENS = 100  # same limit as the paper
INSTRUCTION = "Answer in one short sentence."  # sent as system message to all models
SEED = 42  # makes the random draw of questions repeatable

FOLDER = Path(__file__).resolve().parent
MATERIALS = FOLDER / "original_materials"
RESULTS = FOLDER / "results"
ANSWERS_FILE = RESULTS / "answers.csv"
SUMMARY_FILE = RESULTS / "summary.csv"
COLUMNS = ["model", "position", "question_id", "question", "accepted_answers",
           "model_answer", "correct", "stop_reason"]

# ---------------------------------------------------------------- Packages
try:
    import anthropic, openai, pydantic, regex  # noqa: E401, F401
except ImportError:
    print("Installing the packages the test needs (only the first time) ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                           "openai", "anthropic", "pydantic", "regex"])
    import anthropic, openai  # noqa: E401

# The paper's own code
sys.path.insert(0, str(MATERIALS / "code"))
from lost_in_the_middle.metrics import best_subspan_em  # noqa: E402
from lost_in_the_middle.prompting import (  # noqa: E402
    Document, get_closedbook_qa_prompt, get_qa_prompt)


def load_keys():
    """Read the API keys from the file .env in this folder."""
    env_file = FOLDER / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                name, value = line.split("=", 1)
                if value.strip():
                    os.environ[name.strip()] = value.strip().strip("\"'")
    missing = [k for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY") if not os.environ.get(k)]
    if missing:
        sys.exit("Missing in the file .env: " + ", ".join(missing))


def load_questions():
    """Draw the questions and build all prompts with the paper's functions."""
    data = {}
    for position in POSITIONS:
        name = f"nq-open-20_total_documents_gold_at_{position - 1}.jsonl.gz"
        with gzip.open(MATERIALS / "data" / name, "rt", encoding="utf-8") as f:
            data[position] = [json.loads(line) for line in f]

    total = len(data[POSITIONS[0]])
    # Always draw 500 and use the first N, so the trial questions are part of the full test
    question_ids = random.Random(SEED).sample(range(total), 500)[:N_QUESTIONS]

    questions = []
    for qid in question_ids:
        first = data[POSITIONS[0]][qid]
        prompts = {NO_DOCUMENTS: get_closedbook_qa_prompt(first["question"])}
        for position in POSITIONS:
            row = data[position][qid]
            assert row["question"] == first["question"] and row["ctxs"][position - 1]["isgold"]
            documents = [Document.from_dict(d) for d in row["ctxs"]]
            prompts[str(position)] = get_qa_prompt(row["question"], documents, False, False)
        questions.append({"id": qid, "question": first["question"],
                          "answers": first["answers"], "prompts": prompts})
    return questions


def ask(clients, model, prompt):
    """Send one prompt. Returns the answer and the reason the model stopped."""
    messages = [{"role": "user", "content": prompt}]
    if model.startswith("claude"):
        # Claude Haiku 5.5 does not accept temperature 0, so its default is used
        reply = clients["anthropic"].messages.create(
            model=model, max_tokens=MAX_TOKENS, system=INSTRUCTION, messages=messages,
            thinking={"type": "disabled"})
        text = "".join(block.text for block in reply.content if block.type == "text")
        return text, reply.stop_reason

    messages.insert(0, {"role": "system", "content": INSTRUCTION})
    settings = {"temperature": 0, "max_completion_tokens": MAX_TOKENS}
    if model.startswith("gpt-6"):
        settings["reasoning_effort"] = "none"  # no reasoning, as in the paper
    reply = clients["openai"].chat.completions.create(model=model, messages=messages, **settings)
    return reply.choices[0].message.content or "", reply.choices[0].finish_reason


def is_correct(answer, accepted_answers):
    """The paper's rule: an accepted answer must appear in the first line of the reply."""
    return int(best_subspan_em(answer.strip().split("\n")[0].strip(), accepted_answers))


def read_answers():
    if not ANSWERS_FILE.exists():
        return []
    with open(ANSWERS_FILE, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run(questions):
    done = {(r["model"], r["position"], int(r["question_id"])) for r in read_answers()}
    jobs = [(m, p, q) for q in questions for p in q["prompts"] for m in MODELS
            if (m, p, q["id"]) not in done]
    print(f"{len(questions)} questions. {len(jobs)} calls to make.")
    if not jobs:
        return

    clients = {"openai": openai.OpenAI(max_retries=10, timeout=60),
               "anthropic": anthropic.Anthropic(max_retries=10, timeout=60)}
    pools = {m: ThreadPoolExecutor(max_workers=8) for m in MODELS}
    futures = {pools[m].submit(ask, clients, m, q["prompts"][p]): (m, p, q) for m, p, q in jobs}

    errors, start, is_new = {}, time.time(), not ANSWERS_FILE.exists()
    RESULTS.mkdir(exist_ok=True)
    with open(ANSWERS_FILE, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        if is_new:
            writer.writeheader()
        try:
            for count, future in enumerate(as_completed(futures), 1):
                model, position, q = futures[future]
                try:
                    answer, stop_reason = future.result()
                    writer.writerow({
                        "model": model, "position": position, "question_id": q["id"],
                        "question": q["question"],
                        "accepted_answers": json.dumps(q["answers"], ensure_ascii=False),
                        "model_answer": answer, "correct": is_correct(answer, q["answers"]),
                        "stop_reason": stop_reason})
                    f.flush()
                except Exception as error:
                    errors.setdefault(model, []).append(str(error))
                if count % 250 == 0 or count == len(jobs):
                    print(f"  {count} of {len(jobs)} done after {time.time() - start:.0f} seconds")
        except KeyboardInterrupt:
            print("\nStopped. Run the script again to continue.")
        finally:
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)

    for model, messages in errors.items():
        print(f"\n{model}: {len(messages)} calls failed. First error:\n  {messages[0][:400]}")
    if errors:
        print("\nRun the script again to retry only the failed calls.")


def summarise(questions):
    """Share of correct answers per model and position, for all questions and for
    the questions the model could not answer without documents."""
    ids = {q["id"] for q in questions}
    correct = {}
    for r in read_answers():
        if int(r["question_id"]) in ids:
            correct.setdefault((r["model"], r["position"]), {})[int(r["question_id"])] = int(r["correct"])

    def share(values):
        return f"{100 * sum(values) / len(values):.1f}" if values else ""

    rows = []
    for model in MODELS:
        without = correct.get((model, NO_DOCUMENTS), {})
        unknown = {qid for qid, value in without.items() if value == 0}
        for position in [NO_DOCUMENTS] + [str(p) for p in POSITIONS]:
            result = correct.get((model, position), {})
            subset = [v for qid, v in result.items() if qid in unknown]
            is_baseline = position == NO_DOCUMENTS
            rows.append({"model": model, "position": position,
                         "questions": len(result), "correct_pct": share(list(result.values())),
                         "unknown_questions": "" if is_baseline else len(subset),
                         "unknown_correct_pct": "" if is_baseline else share(subset)})

    with open(SUMMARY_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'':<24}{'':<14}{'All questions':>18}{'Not known already':>22}")
    print(f"{'Model':<24}{'Position':<14}{'n':>9}{'correct':>9}{'n':>13}{'correct':>9}")
    for r in rows:
        print(f"{r['model']:<24}{r['position']:<14}{r['questions']:>9}{r['correct_pct']:>9}"
              f"{r['unknown_questions']:>13}{r['unknown_correct_pct']:>9}")
    print("\nSaved in the folder results: answers.csv and summary.csv")


if __name__ == "__main__":
    load_keys()
    all_questions = load_questions()
    run(all_questions)
    if read_answers():
        summarise(all_questions)
