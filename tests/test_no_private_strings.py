"""Guard against leaking private paths, accounts, hosts or credentials into the public tree."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
TEXT_SUFFIX = {".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".patch", ".cfg", "", ".in"}

# built from pieces so that this file does not match itself
PATTERNS = {
    "windows user path": r"C:\\Users|c:/users",
    "leonardo path": r"/leonardo_(work|scratch)|userexternal",
    "slurm account": r"AIFAC" + r"_[A-Za-z0-9_]+",
    "e-mail address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}",
    "private forge / s3 host": r"git\." + r"nstern|your-object" + r"storage",
    "wandb entity url": r"wandb\.ai/[A-Za-z0-9_-]+/",
    "secret-looking token": r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,}|sk-[A-Za-z0-9]{20,}",
    "phone number": r"\+\d{2}[\s-]?\d{2,4}[\s-]?\d{5,}",
}


def iter_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and p.suffix in TEXT_SUFFIX:
            if p.name in {"tokenizer.json", Path(__file__).name}:
                continue
            yield p


def test_no_private_strings():
    bad = []
    for p in iter_files():
        try:
            text = p.read_text(encoding="utf8")
        except UnicodeDecodeError:
            continue
        for name, pat in PATTERNS.items():
            if name == "e-mail address" and p.suffix == ".patch":      # "+@torch.no_grad()" decorators in a diff
                continue
            for m in re.finditer(pat, text):
                bad.append("%s: %s: %r" % (p.relative_to(ROOT), name, m.group(0)))
    assert not bad, "\n".join(bad[:40])


def test_no_weights_or_artifacts_in_tree():
    banned = {".bin", ".safetensors", ".distcp", ".ckpt", ".pt", ".pth", ".log", ".err", ".pyc"}
    found = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
             if p.is_file() and not (set(p.relative_to(ROOT).parts) & {".git"}) and (p.suffix in banned or "wandb" in p.parts)]
    assert not found, found
