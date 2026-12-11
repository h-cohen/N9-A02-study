"""AudioSet ontology and the FSD50K vocabulary hierarchy.

FSD50K's 200 classes are a subset of the AudioSet ontology. The vocabulary
hierarchy (which classes are leaves, and the ancestor/descendant sets of each
class *within the 200-class vocabulary*) is derived from the official AudioSet
ontology ``child_ids`` edges. The ontology is a DAG (a node may have several
parents), so ancestor/descendant sets are computed by graph traversal, not by a
single parent pointer.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field

AUDIOSET_ONTOLOGY_URL = (
    "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"
)


def ensure_ontology(path: str) -> str:
    """Return ``path`` to the AudioSet ontology, downloading it if absent.

    The file is small (~340 KB) and is cached on disk for reproducibility; its
    URL is recorded in the E01 artifacts.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(AUDIOSET_ONTOLOGY_URL, headers={"User-Agent": "n9-a04"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


def load_ontology(path: str) -> list[dict]:
    """Load the AudioSet ontology node list."""
    with open(ensure_ontology(path)) as f:
        return json.load(f)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Hierarchy:
    """The FSD50K vocabulary hierarchy, restricted to the 200 classes.

    ``vocab`` maps class *name* -> AudioSet mid. ``children`` maps class name to
    the set of child class names *within the vocabulary*. ``ancestors`` and
    ``descendants`` are the strict transitive closures, restricted to the
    vocabulary. ``leaves`` are classes with no child in the vocabulary.
    """

    vocab: dict[str, str]  # name -> mid
    mid2name: dict[str, str]
    children: dict[str, set[str]] = field(default_factory=dict)
    ancestors: dict[str, set[str]] = field(default_factory=dict)
    descendants: dict[str, set[str]] = field(default_factory=dict)
    leaves: set[str] = field(default_factory=set)

    @property
    def names(self) -> list[str]:
        return list(self.vocab)


def build_hierarchy(vocabulary: list[tuple[str, str]], nodes: list[dict]) -> Hierarchy:
    """Build the FSD50K vocabulary hierarchy from ``vocabulary`` [(name, mid)] and
    the AudioSet ontology node list."""
    mid2name = {mid: name for name, mid in vocabulary}
    vocab_mids = set(mid2name)
    child_ids = {node["id"]: list(node.get("child_ids", [])) for node in nodes}

    # Direct children within the vocabulary (DAG: a node can have several parents).
    children: dict[str, set[str]] = {name: set() for name, _ in vocabulary}
    parent_mids: dict[str, set[str]] = {mid: set() for mid in mid2name}
    for mid, kids in child_ids.items():
        for child_mid in kids:
            if child_mid in vocab_mids and mid in vocab_mids:
                children[mid2name[mid]].add(mid2name[child_mid])
            if child_mid in vocab_mids:
                parent_mids[child_mid].add(mid)

    # Strict ancestors within the vocabulary.
    ancestors: dict[str, set[str]] = {}
    for mid in vocab_mids:
        seen: set[str] = set()
        stack = list(parent_mids[mid])
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            if p in vocab_mids:
                stack.extend(parent_mids[p])
        ancestors[mid2name[mid]] = {mid2name[p] for p in seen if p in vocab_mids}

    # Strict descendants within the vocabulary.
    descendants: dict[str, set[str]] = {}
    for mid in vocab_mids:
        seen: set[str] = set()
        stack = list(child_ids[mid])
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            stack.extend(child_ids[c])
        descendants[mid2name[mid]] = {mid2name[c] for c in seen if c in vocab_mids}

    leaves = {name for name in children if not children[name]}
    return Hierarchy(
        vocab=dict(vocabulary),
        mid2name=mid2name,
        children=children,
        ancestors=ancestors,
        descendants=descendants,
        leaves=leaves,
    )
