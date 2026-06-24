"""Generate multi-step integer-arithmetic word problems with exact answers.
Controllable depth k (number of operations), reproducible, no dataset
dependency or contamination. Output: tasks_reasoning.json."""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
random.seed(42)

SUBJECTS = ["A bakery", "A warehouse", "A library", "A community garden",
            "A factory", "A school", "A farm stand", "A bike shop",
            "A research lab", "A pottery studio", "A food bank", "A nursery"]
ITEMS = ["boxes", "books", "apples", "widgets", "chairs", "tickets",
         "bottles", "cards", "tiles", "seed packets", "jars", "crates"]


def gen_problem(k: int) -> dict:
    subj = random.choice(SUBJECTS)
    item = random.choice(ITEMS)
    val = random.randint(20, 99)
    parts = [f"{subj} starts the day with {val} {item}."]
    for _ in range(k):
        # bias toward add/sub; allow a small multiply only when value is small
        choices = ["add", "sub"]
        if val <= 40:
            choices += ["mul"]
        op = random.choice(choices)
        if op == "add":
            x = random.randint(5, 40)
            val += x
            parts.append(f"Then {x} more {item} arrive.")
        elif op == "sub":
            x = random.randint(1, min(val - 1, 30)) if val > 1 else 1
            val -= x
            parts.append(f"Then {x} {item} are removed.")
        else:  # mul
            x = random.randint(2, 4)
            val *= x
            parts.append(f"Then the number of {item} is multiplied by {x}.")
    question = " ".join(parts) + f" How many {item} are there at the end?"
    return {"question": question, "answer": int(val), "k": k}


def main():
    tasks = []
    idx = 0
    for k in (2, 3, 4, 5):
        for _ in range(15):
            p = gen_problem(k)
            p["id"] = idx
            idx += 1
            tasks.append(p)
    out = HERE / "tasks_reasoning.json"
    out.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    # sanity: answers positive integers, spread of difficulty
    ks = [t["k"] for t in tasks]
    ans = [t["answer"] for t in tasks]
    print(f"wrote {len(tasks)} tasks -> {out}")
    print(f"k distribution: {{2:{ks.count(2)},3:{ks.count(3)},4:{ks.count(4)},5:{ks.count(5)}}}")
    print(f"answers: min={min(ans)} max={max(ans)} all_positive={all(a>0 for a in ans)}")
    print("sample:", json.dumps(tasks[0], indent=1))
    print("sample (k=5):", json.dumps(next(t for t in tasks if t['k']==5), indent=1))


if __name__ == "__main__":
    main()
