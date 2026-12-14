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

log = logging.getLogger("properdocs.hooks.fetch_faq")

FAQ_REPO = "https://github.com/mila-iqia/faq"
FAQ_BRANCH = "main"
FAQ_SUBDIR = "reusable_knowledge"
TARBALL_URL = f"{FAQ_REPO}/archive/refs/heads/{FAQ_BRANCH}.tar.gz"
DEST_URI = "help/reusable_knowledge"  # relative to docs_dir

INDEX_HEADER = """\
---
title: Reusable knowledge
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


def _title(markdown: str, fallback: str) -> str:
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
