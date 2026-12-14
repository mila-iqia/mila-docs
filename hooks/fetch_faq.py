"""Pull the entries of https://github.com/mila-iqia/faq into the docs at build time.

The Markdown files of ``reusable_knowledge/`` are copied to
``docs/help/reusable_knowledge/`` before every ``properdocs build`` or
``properdocs serve``, together with a generated ``index.md``. The copied files
are not committed (see ``.gitignore``). Once the site is deployed, the Algolia
DocSearch crawler indexes these pages like any other page, so the Mila Docs MCP
server answers from them too.
"""

import io
import logging
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import PurePosixPath

import yaml

log = logging.getLogger("properdocs.hooks.fetch_faq")

FAQ_REPO = "https://github.com/mila-iqia/faq"
FAQ_BRANCH = "main"
FAQ_SUBDIR = "reusable_knowledge"
TARBALL_URL = f"{FAQ_REPO}/archive/refs/heads/{FAQ_BRANCH}.tar.gz"
DEST_URI = "help/reusable_knowledge"  # relative to docs_dir

INDEX_HEADER = """\
---
title: Reusable knowledge
section: faq
description: >-
  Answers to questions met while using the Mila and DRAC clusters, gathered in
  the mila-iqia/faq repository.
---

# Reusable knowledge

These pages come from the [mila-iqia/faq]({repo}) repository, which gathers
useful interactions that occurred while using the Mila and DRAC clusters. To
fix or add an entry, open a pull request on that repository: the pages here
are refreshed at the next build of this site.

"""

# Front matter at the top of a Markdown file, closed by '---' or '...'.
FRONT_MATTER = re.compile(
    r"\A---[ \t]*\n(.*?)^(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE
)


def _add_metadata(markdown: str, name: str, metadata_key: str, metadata_value: str) -> str:
    """Add ``<key>: <value>`` to the front matter, keeping any metadata already there.

    The line is inserted as text, so the existing keys, their order and their
    comments are kept as they are. A key already set by the
    author is never overwritten.
    """
    line = f"{metadata_key}: {metadata_value}\n"
    match = FRONT_MATTER.match(markdown)
    if not match:  # no front matter yet: create one
        return f"---\n{line}---\n\n{markdown}"
    existing = re.search(rf"^{re.escape(metadata_key)}[ \t]*:(.*)$", match.group(1), re.MULTILINE)
    if existing:
        if existing.group(1).split("#")[0].strip().strip("'\"") != metadata_value:
            log.warning(
                "%s already sets '%s:%s'; left unchanged, so the site search will "
                "not filter it out.", name, metadata_key, existing.group(1)
            )
        return markdown
    # Insert right after the opening '---', before the existing keys.
    start = markdown.index("\n") + 1
    return markdown[:start] + line + markdown[start:]


def _title(markdown: str, fallback: str) -> str:
    """Title of an entry: the ``title`` of its front matter, else its first ``# `` line."""
    front_matter = FRONT_MATTER.match(markdown)
    if front_matter:
        try:
            meta = yaml.safe_load(front_matter.group(1)) or {}
        except yaml.YAMLError:
            meta = {}
        if isinstance(meta, dict) and meta.get("title"):
            return str(meta["title"])
        markdown = markdown[front_matter.end():]
    match = re.search(r"^#\s+(.+?)\s*$", markdown, re.MULTILINE)
    return match.group(1) if match else fallback


def _download(dest: str) -> None:
    """Extract the top-level ``*.md`` files of FAQ_SUBDIR into ``dest``."""
    with urllib.request.urlopen(TARBALL_URL, timeout=30) as response:
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = PurePosixPath(member.name).parts
            # <repo>-<branch>/reusable_knowledge/<name>.md, regular files only
            if (
                member.isfile()
                and len(parts) == 3
                and parts[1] == FAQ_SUBDIR
                and parts[2].endswith(".md")
            ):
                content = tar.extractfile(member).read().decode("utf-8")
                content = _add_metadata(content, parts[2], "section", "faq")
                with open(os.path.join(dest, parts[2]), "w", encoding="utf-8") as f:
                    f.write(content)


def _write_index(dest: str) -> None:
    entries = []
    for name in sorted(os.listdir(dest)):
        if name.endswith(".md") and name != "index.md":
            with open(os.path.join(dest, name), encoding="utf-8") as f:
                entries.append((_title(f.read(), name[:-3]), name))
    lines = [INDEX_HEADER.format(repo=FAQ_REPO)]
    lines += [f"* [{title}]({name})\n" for title, name in entries]
    with open(os.path.join(dest, "index.md"), "w", encoding="utf-8") as f:
        f.write("".join(lines))


def on_pre_build(config, **kwargs):
    target = os.path.join(config["docs_dir"], DEST_URI)
    tmp = tempfile.mkdtemp()
    try:
        _download(tmp)
    except Exception as error:  # network error, GitHub down, bad archive...
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.isdir(target):
            log.warning("Could not fetch %s (%s); keeping the local copy.", FAQ_REPO, error)
            return
        raise RuntimeError(f"Could not fetch the FAQ entries from {FAQ_REPO}") from error
    _write_index(tmp)
    # Only rewrite when something changed, so `properdocs serve` does not loop.
    if os.path.isdir(target) and _same_files(tmp, target):
        shutil.rmtree(tmp)
        return
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(tmp, target)
    log.info("Fetched the FAQ entries from %s into docs/%s", FAQ_REPO, DEST_URI)


def _same_files(a: str, b: str) -> bool:
    if sorted(os.listdir(a)) != sorted(os.listdir(b)):
        return False
    for name in os.listdir(a):
        with open(os.path.join(a, name), "rb") as fa, open(os.path.join(b, name), "rb") as fb:
            if fa.read() != fb.read():
                return False
    return True


def on_page_context(context, page, config, nav):
    """Point the "Edit this page" button of FAQ pages to the faq repository."""
    src = page.file.src_uri
    if src.startswith(DEST_URI + "/"):
        name = src[len(DEST_URI) + 1 :]
        if name == "index.md":
            page.edit_url = None
        else:
            page.edit_url = f"{FAQ_REPO}/edit/{FAQ_BRANCH}/{FAQ_SUBDIR}/{name}"
    return context
