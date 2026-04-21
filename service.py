"""
service.py  –  OCEL analysis pipeline
======================================
Responsible for:
  • Reading the OCEL and building ProcessExecutions
  • Loading optional JSON object-type hierarchies
  • Computing the full pyramid of behaviors across all level configs
  • Assigning global iso-class ids across configs
  • Providing statistics helpers for the UI
"""
from __future__ import annotations

import itertools
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pm4py

from core import (
    BehaviorFootprint, BehaviorGraph, EV_ID, OBJ_ID,
    LevelConfiguration, OCELLevelGraph, ObjectTypeHierarchy,
    ProcessExecution, are_isomorphic, compute_behavior,
    compute_footprint, compute_iso_classes, extract_process_executions,
)

_STD_COLS: set = {
    "ocel:eid", "ocel:activity", "ocel:timestamp", "ocel:type", "ocel:oid",
}


# ══════════════════════════════════════════════════════════════════════════════
# §1  Result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnalysisResult:
    """
    Full analysis output for one OCEL file.

    pyramid[cfg_tuple] = {
        "behaviors": List[BehaviorGraph],
        "iso_ids":   List[int],
        "n_classes": int,
    }
    global_ids[(cfg_tuple, local_lid)] = global_iso_class_id
    level_names[tau]  = ["id", intermediate_name, …, "type"]
    behavior_names[global_id] = human-readable name string
    """
    pyramid:        Dict[Tuple, Dict]
    types:          List[str]
    executions:     List[ProcessExecution]
    global_ids:     Dict[Tuple, int]
    obj_types_map:  Dict[str, str]
    events_df:      pd.DataFrame
    hierarchies:    Dict[str, ObjectTypeHierarchy]
    level_names:    Dict[str, List[str]]
    behavior_names: Dict[int, str]   # global_id → name


# ══════════════════════════════════════════════════════════════════════════════
# §2  Hierarchy loading
# ══════════════════════════════════════════════════════════════════════════════

def load_hierarchy_from_json(
    json_path: str,
    obj_types_map: Dict[str, str],
) -> Tuple[Dict[str, ObjectTypeHierarchy], Dict[str, List[str]]]:
    with open(json_path) as fh:
        raw: Dict = json.load(fh)

    all_types = set(obj_types_map.values())
    hierarchies: Dict[str, ObjectTypeHierarchy] = {}
    level_names: Dict[str, List[str]] = {}

    for tau in all_types:
        objs = {o for o, t in obj_types_map.items() if t == tau}

        if tau not in raw:
            hierarchies[tau] = ObjectTypeHierarchy(
                object_type=tau,
                levels=[objs, {tau}],
                mappings=[lambda _o, t=tau: t],
            )
            level_names[tau] = ["id", "type"]
            continue

        specs = raw[tau]
        levels   = [objs]
        mappings = []
        names    = ["id"]

        for spec in specs:
            m = spec["mapping"]
            mappings.append(lambda o, md=m: md.get(str(o), f"?{o}"))
            levels.append(set(m.values()))
            names.append(spec["name"])

        mappings.append(lambda _o, t=tau: t)
        levels.append({tau})
        names.append("type")

        hierarchies[tau] = ObjectTypeHierarchy(
            object_type=tau, levels=levels, mappings=mappings,
        )
        level_names[tau] = names

    return hierarchies, level_names


def _default_hierarchies(
    obj_types_map: Dict[str, str],
) -> Tuple[Dict[str, ObjectTypeHierarchy], Dict[str, List[str]]]:
    all_types = set(obj_types_map.values())
    hiers = {
        tau: ObjectTypeHierarchy(
            object_type=tau,
            levels=[{o for o, t in obj_types_map.items() if t == tau}, {tau}],
            mappings=[lambda _o, t=tau: t],
        )
        for tau in all_types
    }
    return hiers, {tau: ["id", "type"] for tau in all_types}


# ══════════════════════════════════════════════════════════════════════════════
# §3  Global iso-class assignment  (footprint-accelerated)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_global_ids(pyramid: Dict) -> Dict[Tuple, int]:
    """
    Assign global iso-class ids across all configurations.
    Two (cfg, lid) pairs get the same global id iff their representative
    BehaviorGraphs are isomorphic.

    Uses footprint bucketing: VF2 only within the same footprint group.
    """
    # Collect one representative BehaviorGraph per (cfg, lid) pair
    reps: Dict[Tuple, BehaviorGraph] = {}
    for cfg, data in pyramid.items():
        seen: Dict[int, int] = {}
        for i, lid in enumerate(data["iso_ids"]):
            if lid not in seen:
                seen[lid] = i
        for lid, idx in seen.items():
            reps[(cfg, lid)] = data["behaviors"][idx]

    keys = list(reps.keys())
    fps  = {k: compute_footprint(reps[k]) for k in keys}

    # Group keys by footprint
    fp_groups: Dict[BehaviorFootprint, List] = defaultdict(list)
    for k in keys:
        fp_groups[fps[k]].append(k)

    gids = {k: -1 for k in keys}
    nxt  = 0

    for group in fp_groups.values():
        for i, k1 in enumerate(group):
            if gids[k1] >= 0:
                continue
            gids[k1] = nxt
            for k2 in group[i + 1:]:
                if gids[k2] < 0 and are_isomorphic(reps[k1], reps[k2]):
                    gids[k2] = nxt
            nxt += 1

    return gids


# ══════════════════════════════════════════════════════════════════════════════
# §3b  Behavior naming
# ══════════════════════════════════════════════════════════════════════════════

# Adjectives and nouns for generating memorable names
_ADJECTIVES = [
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
    "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi",
    "Rho", "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega",
]

_SHAPES = [
    "Path", "Cycle", "Star", "Chain", "Tree", "Fork", "Loop",
    "Arc", "Ring", "Hub", "Spoke", "Bridge", "Mesh", "Flow",
    "Stream", "Route", "Track", "Thread", "Strand", "Branch",
    "Cluster", "Web", "Line", "Net",
]


def _make_behavior_name(gid: int, beh: BehaviorGraph) -> str:
    """
    Generate a memorable, descriptive name for a global iso-class.

    Format: <Greek>-<Shape>  e.g. "Alpha-Path", "Beta-Hub"
    The Greek letter cycles by gid; the shape is chosen from structural hints:
      - 0 nodes → "Empty"
      - 1 node → "Atom"
      - linear chain (max_deg ≤ 1 in/out) → "Chain"
      - has a node with out_deg > 1 → "Fork"
      - has a node with in_deg > 1  → "Merge"
      - both → "Mesh"
      - otherwise → "Flow"
    """
    n = len(beh.abstract_nodes)
    e = len(beh.abstract_edges)

    greek = _ADJECTIVES[gid % len(_ADJECTIVES)]

    if n == 0:
        return f"{greek}-Empty"
    if n == 1:
        return f"{greek}-Atom"

    # compute degree
    in_deg:  Dict[int, int] = defaultdict(int)
    out_deg: Dict[int, int] = defaultdict(int)
    for ae in beh.abstract_edges:
        s, t = beh.edge_endpoints[ae]
        out_deg[s] += 1
        in_deg[t]  += 1

    max_out = max((out_deg.get(nd, 0) for nd in beh.abstract_nodes), default=0)
    max_in  = max((in_deg.get(nd, 0) for nd in beh.abstract_nodes), default=0)

    if e == 0:
        shape = "Island"
    elif max_out > 1 and max_in > 1:
        shape = "Mesh"
    elif max_out > 1:
        shape = "Fork"
    elif max_in > 1:
        shape = "Merge"
    elif n == e + 1:
        shape = "Chain"
    elif n == e:
        shape = "Cycle"
    else:
        shape = "Flow"

    return f"{greek}-{shape}"


def _compute_behavior_names(
    global_ids: Dict[Tuple, int],
    pyramid: Dict,
) -> Dict[int, str]:
    """Build gid → name map. One representative BehaviorGraph per gid."""
    rep_beh: Dict[int, BehaviorGraph] = {}
    for (cfg, lid), gid in global_ids.items():
        if gid not in rep_beh:
            data    = pyramid[cfg]
            beh_idx = next(j for j, x in enumerate(data["iso_ids"]) if x == lid)
            rep_beh[gid] = data["behaviors"][beh_idx]

    return {gid: _make_behavior_name(gid, beh) for gid, beh in rep_beh.items()}


# ══════════════════════════════════════════════════════════════════════════════
# §4  Statistics helpers (called from UI callbacks)
# ══════════════════════════════════════════════════════════════════════════════

def get_activity_event_ids(
    executions: List[ProcessExecution],
    iso_ids:    List[int],
    lid:        int,
    activity:   str,
) -> List[str]:
    """Event ids with the given activity from all executions in iso-class lid."""
    eids: List[str] = []
    for ex, cls in zip(executions, iso_ids):
        if cls != lid:
            continue
        for eid, info in ex.event_info.items():
            if info["activity"] == activity:
                eids.append(eid)
    return eids


def compute_attribute_stats(
    events_df: pd.DataFrame,
    event_ids: List[str],
) -> Tuple[Dict, Dict]:
    """
    Compute attribute statistics for a set of event ids.

    Returns
    -------
    numeric     : {col → {values, mean, std, min, max, q25, q75}}
    categorical : {col → {counts, n_unique}}
    """
    df       = events_df[events_df[EV_ID].isin(set(event_ids))].copy()
    attr_cols = [c for c in df.columns if c not in _STD_COLS]

    numeric:     Dict = {}
    categorical: Dict = {}

    for col in attr_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        if pd.api.types.is_numeric_dtype(series):
            numeric[col] = {
                "values": series.tolist(),
                "mean":   round(float(series.mean()), 4),
                "std":    round(float(series.std()), 4) if len(series) > 1 else 0.0,
                "min":    round(float(series.min()), 4),
                "max":    round(float(series.max()), 4),
                "q25":    round(float(series.quantile(0.25)), 4),
                "q75":    round(float(series.quantile(0.75)), 4),
            }
        else:
            vc = series.astype(str).value_counts()
            categorical[col] = {
                "counts":   vc.to_dict(),
                "n_unique": int(len(vc)),
            }

    return numeric, categorical


def compute_execution_merge_stats(
    executions:  List[ProcessExecution],
    behaviors:   List[BehaviorGraph],
    iso_ids:     List[int],
    lid:         int,
) -> List[Dict]:
    """
    For each execution in iso-class lid, compute:
      - execution index
      - n_events (concrete)
      - n_abstract_nodes (merged)
      - merge_ratio = n_events / n_abstract_nodes
      - n_objects, n_edges
      - activity breakdown

    Returns list of dicts, one per execution in the class.
    """
    rows = []
    for i, (ex, beh, cls) in enumerate(zip(executions, behaviors, iso_ids)):
        if cls != lid:
            continue
        n_ev   = len(ex.events)
        n_abs  = len(beh.abstract_nodes)
        rows.append({
            "exec_idx":       i,
            "n_events":       n_ev,
            "n_abstract":     n_abs,
            "merge_ratio":    round(n_ev / n_abs, 2) if n_abs > 0 else 0,
            "n_objects":      len(ex.objects),
            "n_edges":        len(ex.edges),
            "n_abs_edges":    len(beh.abstract_edges),
        })
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# §5  Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def analyze_ocel(
    path:           str,
    hierarchy_path: Optional[str] = None,
) -> AnalysisResult:
    """
    Full pipeline: OCEL → executions → pyramid of behaviors → global ids.
    """
    try:
        ocel = pm4py.read_ocel2_sqlite(path)
    except Exception:
        ocel = pm4py.read_ocel(path)

    obj_types_map = dict(zip(ocel.objects[OBJ_ID], ocel.objects["ocel:type"]))
    types         = sorted(set(obj_types_map.values()))
    executions    = extract_process_executions(ocel)
    print(len(executions))

    if hierarchy_path and os.path.exists(hierarchy_path):
        hierarchies, level_names = load_hierarchy_from_json(
            hierarchy_path, obj_types_map
        )
    else:
        hierarchies, level_names = _default_hierarchies(obj_types_map)

    type_ranges = [range(hierarchies[tau].k + 1) for tau in types]

    pyramid: Dict = {}
    for cfg_vals in itertools.product(*type_ranges):
        lc   = LevelConfiguration(dict(zip(types, cfg_vals)), hierarchies, obj_types_map)
        behs = [compute_behavior(OCELLevelGraph(ex, lc)) for ex in executions]
        ids  = compute_iso_classes(behs)
        pyramid[cfg_vals] = {
            "behaviors": behs,
            "iso_ids":   ids,
            "n_classes": len(set(ids)),
        }

    global_ids     = _compute_global_ids(pyramid)
    behavior_names = _compute_behavior_names(global_ids, pyramid)

    return AnalysisResult(
        pyramid        = pyramid,
        types          = types,
        executions     = executions,
        global_ids     = global_ids,
        obj_types_map  = obj_types_map,
        events_df      = ocel.events,
        hierarchies    = hierarchies,
        level_names    = level_names,
        behavior_names = behavior_names,
    )