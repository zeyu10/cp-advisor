#!/usr/bin/env python
"""Replace submission placeholders in README.md and report/main.tex.

Usage (from the repository root, with the project venv):
    .venv\\Scripts\\python scripts\\replace_placeholders.py ^
        --name "Your Full Name" --student-id "1234567890" ^
        --dockerhub-user "yourhub" --github-url "https://github.com/yourhub/SWE402-DM"

The script writes UTF-8 without BOM (safe for pdflatex) and prints
any placeholder that is still present afterwards.  It does NOT touch
docs/Cover Page.docx, .env, or the compiled PDF - do those manually as described
in TODO_AND_TUTORIAL.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [ROOT / "README.md", ROOT / "report" / "main.tex"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Student full name")
    parser.add_argument("--student-id", required=True, help="Student ID (used in the cover page file name)")
    parser.add_argument("--dockerhub-user", required=True, help="Docker Hub namespace (public repositories)")
    parser.add_argument("--github-url", default="<github-repo-url>", help="Public GitHub repository URL (optional)")
    args = parser.parse_args()

    mapping = {
        "<Student Name>": args.name,
        "<StudentID>": args.student_id,
        "<dockerhub-user>": args.dockerhub_user,
        "<github-repo-url>": args.github_url,
    }
    for path in TARGETS:
        if not path.exists():
            print(f"missing: {path}")
            continue
        text = path.read_text(encoding="utf-8")
        for old, new in mapping.items():
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8", newline="\n")
        left = [k for k in mapping if k in text]
        print(f"{path.relative_to(ROOT)}: updated; placeholders still present: {left or 'none'}")

    print("\nNext manual steps:")
    print("  1) Fill docs/Cover Page.docx and save as '<StudentID>_SWE402_Assignment.docx' (include the marking rubric).")
    print("  2) Copy .env.example to .env, set DOCKERHUB_USER and GEMINI_API_KEY (never commit .env).")
    print("  3) Rebuild the report PDF from report/main.tex (see TODO_AND_TUTORIAL.md, Tutorial 4).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
