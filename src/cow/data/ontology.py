"""AudioSet ontology and the FSD50K vocabulary hierarchy.

The FSD50K hierarchy is derived from the *smeared* ground-truth labels, not from
the AudioSet ontology directly: the ontology is pinned to a fixed commit and
used only as the candidate edge set. A parent->child edge ``a -> b`` is kept iff
at least 99% of ``b``'s dev+eval clips carry ``a`` (the FSD50K smearing); edges
that FSD50K smears but the ontology lacks are added under the same rule. The
ontology is a DAG (a node may have several parents), while FSD50K's smearing is a
tree, so each class's final parent is its closest surviving ontology ancestor.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field

# Pinned commit (review R1): the master branch drifts and contradicts FSD50K's
# 2020-era labels, so the ontology is frozen here.
AUDIOSET_ONTOLOGY_URL = (
    "https://raw.githubusercontent.com/audioset/ontology/"
    "d417d32bf59c711abb5910fd2f76a0eb44697991/ontology.json"
)
AUDIOSET_ONTOLOGY_COMMIT = "d417d32bf59c711abb5910fd2f76a0eb44697991"
# sha256 of the pinned ontology.json (verified on download and on every load).
AUDIOSET_ONTOLOGY_SHA256 = "9c685f4403eecc3ca9be37fd7285cf212feaaea6ff7229d3e7ca89e0d1f2d15d"

SMEAR_THRESHOLD = 0.99


def ensure_ontology(path: str) -> str:
    """Return ``path`` to the pinned AudioSet ontology, downloading if absent.

    A cached file is verified against the pinned sha256 and the function fails
    loudly (raises) on any mismatch, so a drifted/corrupt cache is never used
    silently.
    """
    if os.path.exists(path) and os.path.getsize(path) > 0:
        if sha256_file(path) != AUDIOSET_ONTOLOGY_SHA256:
            raise RuntimeError(
                f"cached ontology {path} does not match the pinned sha256 "
                f"{AUDIOSET_ONTOLOGY_SHA256}; delete it to re-download"
            )
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(AUDIOSET_ONTOLOGY_URL, headers={"User-Agent": "n9-a04"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != AUDIOSET_ONTOLOGY_SHA256:
        raise RuntimeError(
            f"downloaded ontology does not match the pinned sha256 "
            f"{AUDIOSET_ONTOLOGY_SHA256}"
        )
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
    the set of direct child names. ``ancestors`` / ``descendants`` are the strict
    transitive closures, restricted to the vocabulary. ``leaves`` are classes
    with no descendant. ``removed_edges`` / ``added_edges`` report the diff of the
    final (smeared) direct edges against the pinned ontology's direct edges.
    """

    vocab: dict[str, str]  # name -> mid
    mid2name: dict[str, str]
    children: dict[str, set[str]] = field(default_factory=dict)
    ancestors: dict[str, set[str]] = field(default_factory=dict)
    descendants: dict[str, set[str]] = field(default_factory=dict)
    leaves: set[str] = field(default_factory=set)
    removed_edges: set[tuple[str, str]] = field(default_factory=set)
    added_edges: set[tuple[str, str]] = field(default_factory=set)

    @property
    def names(self) -> list[str]:
        return list(self.vocab)


def _ontology_parent_maps(nodes: list[dict]) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    child_ids = {node["id"]: list(node.get("child_ids", [])) for node in nodes}
    parent_mids: dict[str, set[str]] = {}
    for mid, kids in child_ids.items():
        for c in kids:
            parent_mids.setdefault(c, set()).add(mid)
    return child_ids, parent_mids


def smeared_ancestors(
    gt: dict[str, dict], names: set[str], threshold: float = SMEAR_THRESHOLD
) -> dict[str, set[str]]:
    """For each class ``b``, the labels ``a`` present in >= ``threshold`` of ``b``'s
    clips (the FSD50K smearing evidence), excluding ``b`` itself."""
    clips: dict[str, list[str]] = {n: [] for n in names}
    for fname, row in gt.items():
        for l in row["labels"]:
            if l in names:
                clips[l].append(fname)
    anc: dict[str, set[str]] = {}
    for b in names:
        cb = clips[b]
        nb = len(cb)
        if nb == 0:
            anc[b] = set()
            continue
        cnt: dict[str, int] = {}
        for f in cb:
            for l in gt[f]["labels"]:
                if l in names and l != b:
                    cnt[l] = cnt.get(l, 0) + 1
        anc[b] = {a for a, c in cnt.items() if c >= threshold * nb}
    return anc


def build_hierarchy(
    vocabulary: list[tuple[str, str]],
    nodes: list[dict],
    gt: dict[str, dict] | None = None,
) -> Hierarchy:
    """Build the FSD50K vocabulary hierarchy.

    With ``gt`` (smeared ground truth), the hierarchy is derived from the labels
    via the 99% smearing rule using the pinned ontology as the candidate edge
    set; ``removed_edges`` / ``added_edges`` record the diff. Without ``gt`` (used
    by unit tests), the hierarchy is the ontology edges directly.
    """
    mid2name = {mid: name for name, mid in vocabulary}
    vocab_mids = set(mid2name)
    names = set(mid2name.values())
    name2mid = dict(vocabulary)
    child_ids, parent_mids = _ontology_parent_maps(nodes)

    # Ontology strict ancestors (vocab-only), full chain (DAG-safe).
    def onto_anc(mid: str) -> set[str]:
        seen: set[str] = set()
        stack = list(parent_mids.get(mid, set()))
        out: set[str] = set()
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            if p in vocab_mids:
                out.add(mid2name[p])
            stack.extend(parent_mids.get(p, set()))
        return out

    removed: set[tuple[str, str]] = set()
    added: set[tuple[str, str]] = set()
    children: dict[str, set[str]] = {name: set() for name in names}
    ancestors: dict[str, set[str]] = {}
    descendants: dict[str, set[str]] = {name: set() for name in names}

    if gt is None:
        # Ontology-only (unit tests): direct edges, transitive closures.
        for mid, kids in child_ids.items():
            if mid not in vocab_mids:
                continue
            for c in kids:
                if c in vocab_mids:
                    children[mid2name[mid]].add(mid2name[c])
        for name in names:
            ancestors[name] = onto_anc(name2mid[name])
        for b, anc in ancestors.items():
            for a in anc:
                descendants[a].add(b)
    else:
        smeared = smeared_ancestors(gt, names)
        clips = {n: [f for f, r in gt.items() if n in r["labels"]] for n in names}

        def frac(child: str, par: str) -> float:
            cb = clips[child]
            return (sum(1 for f in cb if par in gt[f]["labels"]) / len(cb)) if cb else 0.0

        # Closest surviving ontology ancestor is the parent (FSD50K smearing is a tree).
        parent: dict[str, set[str]] = {}
        for b in names:
            cand = {a for a in onto_anc(name2mid[b]) if a in smeared[b]}
            parent[b] = {
                a for a in cand
                if not any(c != a and c in cand and a in onto_anc(name2mid[c]) for c in cand)
            }
            ancestors[b] = cand
        for b, ps in parent.items():
            for a in ps:
                children[a].add(b)
        for b, anc in ancestors.items():
            for a in anc:
                descendants[a].add(b)
        # Edge diffs vs the pinned ontology direct edges.
        ont_direct = set()
        for mid, kids in child_ids.items():
            if mid not in vocab_mids:
                continue
            for c in kids:
                if c in vocab_mids:
                    ont_direct.add((mid2name[mid], mid2name[c]))
        smeared_direct = {(a, b) for b in names for a in parent[b]}
        removed = {(p, c) for (p, c) in ont_direct if frac(c, p) < SMEAR_THRESHOLD}
        added = {(p, c) for (p, c) in smeared_direct if (p, c) not in ont_direct}

    leaves = {name for name in names if not descendants[name]}
    return Hierarchy(
        vocab=dict(vocabulary),
        mid2name=mid2name,
        children=children,
        ancestors=ancestors,
        descendants=descendants,
        leaves=leaves,
        removed_edges=removed,
        added_edges=added,
    )
