import sys, json, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
from app.rag import answer

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
fails = 0
for c in cases:
    out = answer(c["question"])
    text = out["answer"].lower()
    if c.get("any_outcome"):
        ok = True
    elif c["should_answer"]:
        words = c.get("expected_any") or [c["expected_phrase"]]
        ok = out["grounded"] and any(w.lower() in text for w in words)
        ok = ok and all(w.lower() in text for w in c.get("expected_all", []))
        if ok and "expected_page" in c:
            ok = any(x["page_number"] == c["expected_page"] for x in out["citations"])
    else:
        ok = not out["grounded"]
    if any(w.lower() in text for w in c.get("must_not_contain", [])):
        ok = False
    fails += not ok
    print("PASS" if ok else "FAIL", "|", c["question"], "|", out["answer"][:100].replace("\n", " "))
    time.sleep(2)
print(f"{len(cases) - fails}/{len(cases)} passed")
sys.exit(1 if fails else 0)