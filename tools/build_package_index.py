#!/usr/bin/env python
"""Write a PEP 503 simple index for lftomo's GitHub Release artifacts.

Usage::

	gh api --paginate repos/den-sq/lftomo/releases --jq '.[]' > releases.jsonl
	python tools/build_package_index.py releases.jsonl <output>/simple

The input holds one GitHub release object per line. The index links each
published release's wheel and sdist at its download URL, with the asset's
``sha256`` digest as the URL fragment pip verifies. Draft releases are
skipped. Only ``index.html`` and ``lftomo/index.html`` are written; both are
regenerated from the full release list, so a removed release drops out.
"""

import html
import json
import sys
from pathlib import Path

PROJECT = "lftomo"
SUFFIXES = (".whl", ".tar.gz")


def release_files(lines):
	"""Return ``(filename, url, sha256)`` for every published artifact, sorted by name."""

	files = []
	for line in lines:
		if not line.strip():
			continue
		release = json.loads(line)
		if release.get("draft"):
			continue
		for asset in release.get("assets", ()):
			name = asset["name"]
			if not name.startswith(f"{PROJECT}-") or not name.endswith(SUFFIXES):
				continue
			algorithm, _, digest = (asset.get("digest") or "").partition(":")
			if algorithm != "sha256" or not digest:
				raise ValueError(f"{name} in {release['tag_name']} has no sha256 digest")
			files.append((name, asset["browser_download_url"], digest))
	return sorted(files)


def page(title, links):
	anchors = "\n".join(
		f'    <a href="{html.escape(href)}">{html.escape(text)}</a><br/>' for text, href in links
	)
	return (
		"<!DOCTYPE html>\n<html>\n  <head>\n"
		f"    <title>{html.escape(title)}</title>\n"
		"  </head>\n  <body>\n"
		f"{anchors}\n"
		"  </body>\n</html>\n"
	)


def write_index(files, root: Path) -> None:
	(root / PROJECT).mkdir(parents=True, exist_ok=True)
	(root / "index.html").write_text(page("Simple index", [(PROJECT, f"{PROJECT}/")]))
	(root / PROJECT / "index.html").write_text(page(
		f"Links for {PROJECT}",
		[(name, f"{url}#sha256={digest}") for name, url, digest in files],
	))


def main():
	source, root = Path(sys.argv[1]), Path(sys.argv[2])
	files = release_files(source.read_text().splitlines())
	if not files:
		raise SystemExit("no release artifacts found")
	write_index(files, root)
	print(f"{len(files)} files indexed in {root}")


if __name__ == "__main__":
	main()
