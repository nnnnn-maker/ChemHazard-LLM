"""Check tracked paths and scan public sources for accidental local artifacts."""
import re
import subprocess
from verify_reproduction_setup import BASE, FILES, check

SAFE = set(FILES) | {".gitattributes", ".gitignore", ".github/workflows/release-readiness.yml",
                     "LICENSE", "CITATION.cff", "check_public_release.py", "verify_reproduction_setup.py"}
PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|/home/featuri[z]e/|[A-Z]:\\Users\\|"
    r"(?:password|passwd|api_key|pwd)\s*=\s*['\"][^'\"]+", re.I)


if __name__ == "__main__":
    check()
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=BASE).decode().split("\0")
    for name in filter(None, names):
        path = BASE / name
        if name not in SAFE or path.is_symlink() or PATTERN.search(path.read_text(encoding="utf-8")):
            raise SystemExit(f"Review tracked path or sensitive content in {name}")
    print("Tracked-file and sensitive-content checks passed.")
