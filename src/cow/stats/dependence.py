"""Source/family dependence-structure helpers."""

from __future__ import annotations

from collections import Counter, defaultdict


def source_reuse_stats(values_by_role):
    """Distinct/mean/max reuse counts per source role.

    ``values_by_role`` maps a role name to the list of source IDs over the
    families that use that role (one entry per family; missing roles omitted).
    """
    out = {}
    for role, values in values_by_role.items():
        c = Counter(str(v) for v in values if v is not None and str(v) != "")
        n = sum(c.values())
        out[role] = {
            "n_families_using_role": int(n),
            "n_distinct": int(len(c)),
            "mean_families_per_source": (float(n / len(c)) if c else None),
            "max_families_per_source": (int(max(c.values())) if c else None),
            "min_families_per_source": (int(min(c.values())) if c else None),
        }
    return out


def graph_components(family_sources):
    """Connected components of the bipartite family-source graph.

    ``family_sources`` is a sequence of ``(family_id, sources)`` pairs where
    ``sources`` is an iterable of source IDs; each distinct source ID is one
    graph node (source identity is shared across roles when IDs match).
    Returns a dict with component family sizes (sorted descending) and the
    largest-component family fraction.
    """
    adj = defaultdict(set)
    fam_nodes = []
    src_nodes = set()
    for i, (fam, sources) in enumerate(family_sources):
        fn = ("F", i, fam)
        fam_nodes.append(fn)
        adj[fn]
        for s in dict.fromkeys(str(x) for x in sources):
            sn = ("S", s)
            src_nodes.add(sn)
            adj[fn].add(sn)
            adj[sn].add(fn)
    seen = set()
    comps = []
    for node in list(adj):
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        n_f = 0
        n_s = 0
        while stack:
            x = stack.pop()
            if x[0] == "F":
                n_f += 1
            else:
                n_s += 1
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        comps.append((n_f, n_s))
    comps.sort(reverse=True)
    n_fam = len(fam_nodes)
    return {
        "n_families": int(n_fam),
        "n_sources": int(len(src_nodes)),
        "n_components": int(len(comps)),
        "largest_component_families": int(comps[0][0]) if comps else 0,
        "largest_component_sources": int(comps[0][1]) if comps else 0,
        "largest_component_family_fraction": (
            float(comps[0][0] / n_fam) if n_fam and comps else 0.0),
        "n_families_in_components_gt_1": int(sum(n for n, _ in comps if n > 1)),
        "largest_10_family_sizes": [int(n) for n, _ in comps[:10]],
        "n_singleton_family_components": int(sum(1 for n, _ in comps if n == 1)),
    }
