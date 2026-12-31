"""Validate published study paths and local documentation links without dependencies."""
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce import ALIASES, discover

if not __debug__:
    raise RuntimeError("Enable assertions")

index = (ROOT / "README.md").read_text(encoding="utf8")
names = discover()
assert set(ALIASES.values()) <= set(names)
assert sorted(p.name for p in (ROOT / "studies").iterdir() if p.is_dir()) == names
docs = [ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
for name in names:
    study = ROOT / "studies" / name
    assert name in index
    assert f"(studies/{quote(name)}/README.md)" in index
    assert (study / "reference").is_dir()
    docs.append(study / "README.md")
    guide = docs[-1].read_text(encoding="utf8")
    assert guide.splitlines()[0] == "# " + name
    assert f'--study "{name}"' in guide
    manifest = study / "figures.json"
    assert manifest.exists() != (study / "code/reproduce.py").exists()
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf8"))
        assert entries
        for script, (pdf, ref) in entries.items():
            assert (study / "code" / script).is_file()
            assert pdf.endswith(".pdf")
            assert script in guide and ref in guide
            json.loads((study / "reference" / ref).read_text(encoding="utf8"))
    print("Study OK", name)
for doc in docs:
    for url in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
        if not url.startswith(("https://", "#")):
            path = (doc.parent / unquote(url.split("#")[0])).resolve()
            assert ROOT in path.parents and path.exists(), (doc, url)
logs = ROOT / "studies/Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action/reference/crossing_logs"
assert len(list(logs.glob("*.log"))) == 13
print("Documentation and references OK")
