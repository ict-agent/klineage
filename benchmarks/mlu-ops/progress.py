import json
import sys
from pathlib import Path

root = Path("/mlu-env/opbench")
records = [json.loads(l) for l in (root / "records.jsonl").read_text().splitlines() if l.strip()]
done = {}
for r in records:
    done[r["name"]] = r  # last record wins
rows = list(done.values())
ok = [r for r in rows if r.get("correct")]
bad = [r for r in rows if not r.get("correct")]
print(f"records={len(rows)} correct={len(ok)} failed={len(bad)} started={(root / 'run.log').read_text().count('== ')}")
pat = sys.argv[1] if len(sys.argv) > 1 else ""
for r in sorted(rows, key=lambda r: (r["category"], r["name"])):
    if pat and pat not in r["name"]:
        continue
    print(f"{r['name']:30s} {r['dtype']:8s} ok={str(r.get('correct')):5s} bang={str(r.get('bang_ms')):10s} torch={str(r.get('torch_ms')):10s} x{r.get('speedup')}")
if bad:
    print("--- failures")
    for r in bad:
        print(f"{r['name']}: {(r.get('error') or r.get('diagnostics') or '')[:400]}")
