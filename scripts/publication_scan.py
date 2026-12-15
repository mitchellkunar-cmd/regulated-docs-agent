"""Scan the repository, and optionally its full Git history, for secrets and personal data before
publication.

    python scripts/publication_scan.py                # tracked and untracked (not ignored) files
    python scripts/publication_scan.py --history      # also every patch on every branch and tag
    python scripts/publication_scan.py --json out.json

Findings are printed masked: a secret shows its kind, its first four characters and its length, an
email address shows only its domain, and a home-directory path shows only that it names a user. The
scanner never prints a full match, so its own output is safe to keep in a public repository.

Exit status is 1 when a secret is found, or when a personal path or a non-allowlisted email address
appears outside the public source documents (corpus/). Email addresses and phone numbers inside
corpus/ come from public FDA warning letters and statutes, and an address that appears in corpus/ is
a public record wherever it is quoted (eval answers cite the letters); these are counted, not failed.

This is a pattern scan, not a guarantee: it finds known key formats and obvious personal data. It is
a complement to, not a substitute for, a dedicated scanner such as gitleaks in CI.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Known credential formats. Each must be specific enough not to fire on ordinary text.
SECRETS: dict[str, re.Pattern[str]] = {
    "anthropic_key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "openai_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    # key = "value" assignments with a long literal value
    "assigned_secret": re.compile(
        r"""(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd)\b"""
        r"""\s*[:=]\s*["']([^"'\s$<>{}]{12,})["']"""),
    "url_credentials": re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s:/@]{6,})@[^\s/]+"),
}

# Values that look like secrets but are documented local-development placeholders.
SECRET_ALLOW = (
    re.compile(r"rdagent:rdagent@"),  # docker-compose.yml's local-only database, documented in STORAGE.md
    re.compile(r"postgres(?:ql)?://[^:]+:\$\{"),  # a password read from the environment
    re.compile(r"user:pass@|user:password@|USER:PASSWORD@", re.IGNORECASE),  # documentation placeholders
)

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
EMAIL_ALLOW = re.compile(r"@(?:example\.(?:com|org|net)|anthropic\.com|users\.noreply\.github\.com)$", re.IGNORECASE)
HOME_PATH = re.compile(r"(?i)\b[A-Z]:[\\/]{1,2}Users[\\/]{1,2}(?!Public\b|Default\b|<)[A-Za-z0-9._ -]{2,40}"
                       r"|/(?:home|Users)/(?!runner\b|<|\$)[A-Za-z0-9._-]{2,40}")
PHONE = re.compile(r"\(?\b[2-9]\d{2}\)?[-. ]\d{3}[-. ]\d{4}\b")

PUBLIC_RECORD_PREFIXES = ("corpus/",)
SKIP_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".onnx", ".bin", ".pdf", ".zip", ".gz")
SELF = "scripts/publication_scan.py"


@dataclass
class Finding:
    source: str  # "tree" or a commit id
    path: str
    line: int
    kind: str
    masked: str
    severity: str  # "secret", "personal", "public_record"


def mask(kind: str, value: str) -> str:
    if kind == "email":
        return "***@" + value.split("@", 1)[1]
    if kind == "home_path":
        return re.sub(r"(Users|home)([\\/]{1,2}).*", r"\1\2<user>", value, flags=re.IGNORECASE)
    if kind == "phone":
        return "***-***-" + value[-4:]
    return f"{value[:4]}… ({len(value)} chars)"


def corpus_emails() -> set[str]:
    """Addresses printed in the public source documents. Quoting one elsewhere (an eval answer that
    cites a warning letter) is still a public record, not personal data."""
    found: set[str] = set()
    for p in (ROOT / "corpus").rglob("*"):
        if p.is_file() and p.suffix in (".jsonl", ".json", ".md", ".txt"):
            found |= {m.lower() for m in EMAIL.findall(p.read_text(encoding="utf-8", errors="replace"))}
    return found


PUBLIC_EMAILS: set[str] = set()


def scan_text(text: str, path: str, source: str) -> list[Finding]:
    out: list[Finding] = []
    public = path.startswith(PUBLIC_RECORD_PREFIXES)
    for n, line in enumerate(text.splitlines(), 1):
        for kind, pat in SECRETS.items():
            for m in pat.finditer(line):
                if any(a.search(line) for a in SECRET_ALLOW):
                    continue
                out.append(Finding(source, path, n, kind, mask(kind, m.group(0)), "secret"))
        for m in EMAIL.finditer(line):
            if EMAIL_ALLOW.search(m.group(0)):
                continue
            quoted = m.group(0).lower() in PUBLIC_EMAILS
            out.append(Finding(source, path, n, "email", mask("email", m.group(0)),
                               "public_record" if public or quoted else "personal"))
        for m in HOME_PATH.finditer(line):
            out.append(Finding(source, path, n, "home_path", mask("home_path", m.group(0)), "personal"))
        if public:
            for m in PHONE.finditer(line):
                out.append(Finding(source, path, n, "phone", mask("phone", m.group(0)), "public_record"))
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=True).stdout


def scan_tree() -> list[Finding]:
    files = git("ls-files").splitlines() + git("ls-files", "--others", "--exclude-standard").splitlines()
    out: list[Finding] = []
    for rel in sorted(set(files)):
        if rel == SELF or rel.lower().endswith(SKIP_SUFFIXES):
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        out += scan_text(text, rel, "tree")
    return out


def scan_history() -> list[Finding]:
    """Every added line in every commit reachable from any branch or tag."""
    log = git("log", "--all", "-p", "--no-color", "--unified=0", "--format=@@COMMIT %h")
    out: list[Finding] = []
    commit, path, added = "", "", []

    def flush() -> None:
        if path and path != SELF and not path.lower().endswith(SKIP_SUFFIXES) and added:
            out.extend(scan_text("\n".join(added), path, commit))

    for line in log.splitlines():
        if line.startswith("@@COMMIT "):
            flush()
            commit, path, added = line.split()[1], "", []
        elif line.startswith("+++ "):
            flush()
            path, added = (line[6:] if line.startswith("+++ b/") else ""), []
        elif line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    flush()
    # The same text surviving through many commits is one finding per (path, kind, masked value).
    seen, unique = set(), []
    for f in out:
        key = (f.path, f.kind, f.masked)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--history", action="store_true", help="also scan every patch on every branch and tag")
    ap.add_argument("--json", help="write the masked findings here")
    args = ap.parse_args(argv)
    PUBLIC_EMAILS.update(corpus_emails())

    findings = scan_tree() + (scan_history() if args.history else [])
    failing = [f for f in findings if f.severity in ("secret", "personal")]
    by = Counter((f.source == "tree" and "tree" or "history", f.severity, f.kind) for f in findings)
    for (where, sev, kind), n in sorted(by.items()):
        print(f"{where:8} {sev:14} {kind:18} {n}")
    for f in failing:
        print(f"FAIL {f.source} {f.path}:{f.line} {f.kind} {f.masked}")
    if args.json:
        Path(args.json).write_text(json.dumps({"findings": [asdict(f) for f in findings],
                                               "counts": {" ".join(k): v for k, v in sorted(by.items())}},
                                              indent=1), encoding="utf-8")
    print(f"{len(failing)} failing finding(s); {len(findings) - len(failing)} public-record finding(s)")
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
