import json
import sys
import time
from pathlib import Path

from app.rag import answer

sys.stdout.reconfigure(encoding="utf-8")

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
fails = 0
for c in cases:
    out = answer(c["question"])
    if c["should_answer"]:
        ok = out["grounded"] and c["expected_phrase"].lower() in out["answer"].lower()
        if ok and "expected_page" in c:
            ok = any(x["page_number"] == c["expected_page"] for x in out["citations"])
    else:
        ok = not out["grounded"]
    fails += not ok
    print("PASS" if ok else "FAIL", "|", c["question"], "|", out["answer"][:80].replace("\n", " "))
    time.sleep(2)
print(f"{len(cases) - fails}/{len(cases)} passed")
sys.exit(1 if fails else 0)