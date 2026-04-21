"""
core.py – OCEL behavior graph: data structures, algorithms, isomorphism.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Set, Tuple

import networkx as nx
from pm4py.objects.ocel.obj import OCEL

# ── OCEL column constants ─────────────────────────────────────────────────────
EV_ID     = "ocel:eid"
OBJ_ID    = "ocel:oid"
OBJ_TYPE  = "ocel:type"
ACTIVITY  = "ocel:activity"
TIMESTAMP = "ocel:timestamp"

Edge = Tuple[str, str, str]   # (src_event, tgt_event, object_id)


# ══════════════════════════════════════════════════════════════════════════════
# §1  Core data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ProcessExecution:
    objects:    FrozenSet[str]
    events:     Set[str]
    edges:      List[Edge]
    event_info: Dict[str, Dict]  # eid → {activity, timestamp, objects}


@dataclass
class ObjectTypeHierarchy:
    """
    Per-type aggregation lattice (not necessarily a chain).

    Semantica dei livelli:
      • level 0              = id (bottom, oggetti concreti)
      • level 1 … level k-1  = atomi (dimensioni parallele, incomparabili
                               tra loro). Ognuno è una mappa diretta id→valore.
      • level k              = type (top)

    Casi degeneri:
      • k == 1  → "catena" id → type (nessuno spec fornito dall'utente).
      • k == 2  → un solo atomo (equivale a una catena "piatta").
      • k ≥ 3   → vero diamante con (k-1) atomi paralleli + top.

    Tutte le ``mappings[i]`` sono funzioni id→valore-al-livello-(i+1);
    NON sono composte (le versioni precedenti del codice le componevano,
    ma ogni mapping JSON è chiavato sull'id, quindi la composizione
    produceva valori come ``?<qualcosa>``).
    """
    object_type: str
    levels:      List[Set]
    mappings:    List[Callable]

    def apply(self, o: Any, level: int) -> Any:
        """
        Restituisce la proiezione di o al livello `level`.
        Ogni mapping parte dall'id, non dal livello precedente.
        """
        if level == 0:
            return o
        return self.mappings[level - 1](o)

    @property
    def k(self) -> int:
        return len(self.levels) - 1

    def covers(self, lev: int) -> List[int]:
        """Livelli immediatamente sopra `lev` nel lattice del tipo."""
        k = self.k
        if lev == k:
            return []
        if lev == 0:
            # bottom → atomi (o direttamente top se non ci sono atomi)
            return [1] if k <= 1 else list(range(1, k))
        # atomo (1 ≤ lev ≤ k-1) → top
        return [k]

    def height(self, lev: int) -> int:
        """Altezza di `lev` nel lattice (per il layout verticale)."""
        k = self.k
        if k <= 1:
            return lev
        if lev == 0:
            return 0
        if lev == k:
            return 2
        return 1  # atomo


class LevelConfiguration:
    """
    γ : T → ℕ with 0 ≤ γ(τ) ≤ k_τ.
    Induces the relabeling ρ_γ : O → D.
    """
    def __init__(
        self,
        config:      Dict[str, int],
        hierarchies: Dict[str, ObjectTypeHierarchy],
        obj_types:   Dict[str, str],
    ) -> None:
        self.config      = config
        self.hierarchies = hierarchies
        self.obj_types   = obj_types

    def relabel(self, o: str) -> Any:
        tau = self.obj_types[o]
        lv  = self.config.get(tau, 0)
        return o if lv == 0 else self.hierarchies[tau].apply(o, lv)


@dataclass
class BehaviorGraph:
    abstract_nodes: Set[int]
    abstract_edges: Set[int]
    node_activity:  Dict[int, str]
    node_objects:   Dict[int, FrozenSet]           # λ̄_obj: N̄ → 2^(Label × {1,*})
    edge_label:     Dict[int, Any]                 # λ̄_C
    edge_kappa:     Dict[int, Tuple[str, str]]     # κ̄ : C̄ → {1,*}²
    edge_endpoints: Dict[int, Tuple[int, int]]     # (src, tgt) in N̄
    alpha:          Dict[str, int]                 # N → N̄
    beta:           Dict[int, int]                 # edge-list index → C̄ id


# ══════════════════════════════════════════════════════════════════════════════
# §1b  Behavior Footprint  (fast pre-filter for isomorphism)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BehaviorFootprint:
    """
    Structural fingerprint of a BehaviorGraph.
    Two graphs can be isomorphic ONLY IF their footprints are equal.
    Used as a cheap pre-filter: if footprints differ → skip VF2.

    Components (all order-independent):
      n_nodes, n_edges
      act_multiset   : frozenset of (activity, count) — abstract node activities
      obj_multiset   : frozenset of all (obj_label, card) pairs across all nodes
      edge_multiset  : frozenset of (label, kappa_s, kappa_t) abstract edge attrs
      degree_seq     : sorted tuple of (in_deg, out_deg) pairs
    """
    n_nodes:      int
    n_edges:      int
    act_multiset: FrozenSet
    obj_multiset: FrozenSet
    edge_multiset: FrozenSet
    degree_seq:   Tuple


def compute_footprint(beh: BehaviorGraph) -> BehaviorFootprint:
    """O(V+E) fingerprint — call once per BehaviorGraph."""
    if not beh.abstract_nodes:
        return BehaviorFootprint(0, 0, frozenset(), frozenset(), frozenset(), ())

    # activity multiset
    from collections import Counter
    act_cnt = Counter(beh.node_activity.values())
    act_ms  = frozenset(act_cnt.items())

    # object-label multiset across all nodes
    obj_pairs = frozenset(
        pair
        for pairs in beh.node_objects.values()
        for pair in pairs
    )

    # abstract edge attribute multiset
    edge_ms = frozenset(
        (str(beh.edge_label[ae]), beh.edge_kappa[ae][0], beh.edge_kappa[ae][1])
        for ae in beh.abstract_edges
    )

    # degree sequence: (in_deg, out_deg) per abstract node, sorted
    in_deg:  Dict[int, int] = defaultdict(int)
    out_deg: Dict[int, int] = defaultdict(int)
    for ae in beh.abstract_edges:
        s, t = beh.edge_endpoints[ae]
        out_deg[s] += 1
        in_deg[t]  += 1

    deg_seq = tuple(sorted(
        (in_deg.get(n, 0), out_deg.get(n, 0))
        for n in beh.abstract_nodes
    ))

    return BehaviorFootprint(
        n_nodes       = len(beh.abstract_nodes),
        n_edges       = len(beh.abstract_edges),
        act_multiset  = act_ms,
        obj_multiset  = obj_pairs,
        edge_multiset = edge_ms,
        degree_seq    = deg_seq,
    )


# ══════════════════════════════════════════════════════════════════════════════
# §2  OCEL indexing & process executions
# ══════════════════════════════════════════════════════════════════════════════

def _index_ocel(ocel: OCEL):
    """Single-pass pre-computation of event→objects, object→trace, event-info."""
    e2o: Dict[str, Set[str]] = defaultdict(set)
    for _, row in ocel.relations.iterrows():
        e2o[row[EV_ID]].add(row[OBJ_ID])

    ts  = dict(zip(ocel.events[EV_ID], ocel.events[TIMESTAMP]))
    act = dict(zip(ocel.events[EV_ID], ocel.events[ACTIVITY]))

    o2tr = {
        oid: sorted(grp[EV_ID].tolist(), key=lambda e: ts.get(e))
        for oid, grp in ocel.relations.groupby(OBJ_ID)
    }
    einfo = {
        e: {"activity": act[e], "timestamp": ts[e], "objects": e2o[e]}
        for e in ocel.events[EV_ID]
    }
    return e2o, o2tr, einfo


def extract_process_executions(ocel: OCEL) -> List[ProcessExecution]:
    """
    Build the object graph and return one ProcessExecution per
    connected component (Definition: Process Execution).
    """
    G: nx.Graph = nx.Graph()
    G.add_nodes_from(ocel.objects[OBJ_ID])
    e2o, o2tr, einfo = _index_ocel(ocel)

    for _, grp in ocel.relations.groupby(EV_ID):
        objs = grp[OBJ_ID].tolist()
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                G.add_edge(objs[i], objs[j])

    result: List[ProcessExecution] = []
    for comp in nx.connected_components(G):
        X   = frozenset(comp)
        E_X = {e for e, obs in e2o.items() if X & obs}
        D_X: List[Edge] = []
        for o in X:
            trace = [e for e in o2tr.get(o, []) if e in E_X]
            for i in range(len(trace) - 1):
                D_X.append((trace[i], trace[i + 1], o))
        result.append(ProcessExecution(X, E_X, D_X, {e: einfo[e] for e in E_X}))
    return result


# ══════════════════════════════════════════════════════════════════════════════
# §3  OCEL Level Graph
# ══════════════════════════════════════════════════════════════════════════════

class OCELLevelGraph:
    """
    Combines the Fact Graph and the Level Graph under a given LevelConfiguration.
    (γ=0 for all types is equivalent to the pure Fact Graph.)
    """
    def __init__(self, ex: ProcessExecution, lc: LevelConfiguration) -> None:
        self.ex = ex
        self.lc = lc

    @property
    def nodes(self) -> Set[str]:
        return self.ex.events

    @property
    def edges(self) -> List[Edge]:
        return self.ex.edges

    def lambda_act(self, e: str) -> str:
        return self.ex.event_info[e]["activity"]

    def lambda_C(self, edge: Edge) -> Any:
        """λ_C(e,e',o) = ρ_γ(o)"""
        return self.lc.relabel(edge[2])

    def lambda_obj(self, n: str) -> FrozenSet[Tuple[Any, str]]:
        """
        λ_obj(n) = {(u, m(|{o : ρ_γ(o)=u}|)) | u ∈ U, ∃o ∈ π_obj(n): ρ_γ(o)=u}
        where m(k) = '1' if k=1 else '*'
        """
        cnt: Dict[Any, int] = defaultdict(int)
        for o in self.ex.event_info[n]["objects"]:
            cnt[self.lc.relabel(o)] += 1
        return frozenset((u, "1" if c == 1 else "*") for u, c in cnt.items())


# ══════════════════════════════════════════════════════════════════════════════
# §4  Behavior (partition-refinement fixed point)
# ══════════════════════════════════════════════════════════════════════════════

def compute_behavior(lg: OCELLevelGraph) -> BehaviorGraph:
    """
    Compute B_X^γ via partition refinement.

    Node signature: (activity, sorted in-neighbourhood, sorted out-neighbourhood)
    Fixed point → quotient graph with corrected κ̄ computation.
    """
    nodes = list(lg.nodes)
    edges = lg.edges

    if not nodes:
        empty: Dict = {}
        return BehaviorGraph(set(), set(), empty, empty, empty, empty, empty, empty, empty)

    # Adjacency index
    in_e : Dict[str, List] = defaultdict(list)
    out_e: Dict[str, List] = defaultdict(list)
    for idx, edge in enumerate(edges):
        out_e[edge[0]].append((idx, edge))
        in_e[edge[1]].append((idx, edge))

    # Initial partition: one class per activity
    a2c:  Dict[str, int] = {}
    part: Dict[str, int] = {}
    ctr = 0
    for n in nodes:
        a = lg.lambda_act(n)
        if a not in a2c:
            a2c[a] = ctr
            ctr += 1
        part[n] = a2c[a]

    # Fixed-point refinement
    while True:
        s2c: Dict[tuple, int] = {}
        np:  Dict[str, int]   = {}
        nc = 0
        for n in nodes:
            ins  = tuple(sorted((lg.lambda_C(e), part[e[0]]) for _, e in in_e[n]))
            outs = tuple(sorted((lg.lambda_C(e), part[e[1]]) for _, e in out_e[n]))
            sig  = (lg.lambda_act(n), ins, outs)
            if sig not in s2c:
                s2c[sig] = nc
                nc += 1
            np[n] = s2c[sig]
        if np == part:
            break
        part = np

    alpha = part

    # Abstract node labels: λ̄_act and λ̄_obj
    nact: Dict[int, str]       = {}
    nobj: Dict[int, FrozenSet] = {}
    for n in nodes:
        nact[alpha[n]] = lg.lambda_act(n)
        nobj[alpha[n]] = lg.lambda_obj(n)

    # Abstract edges (β)
    ak2i: Dict[tuple, int] = {}
    beta: Dict[int, int]   = {}
    ac = 0
    for idx, edge in enumerate(edges):
        key = (alpha[edge[0]], alpha[edge[1]], lg.lambda_C(edge))
        if key not in ak2i:
            ak2i[key] = ac
            ac += 1
        beta[idx] = ak2i[key]

    # Preimage index
    apre: Dict[int, List[Edge]] = defaultdict(list)
    for idx, edge in enumerate(edges):
        apre[beta[idx]].append(edge)

    # κ̄ (corrected definition)
    el: Dict[int, Any]              = {}
    ek: Dict[int, Tuple[str, str]]  = {}
    ee: Dict[int, Tuple[int, int]]  = {}

    for (sc, tc, lbl), ai in ak2i.items():
        pre = apre[ai]

        src_to_tgts: Dict[str, Set[str]] = defaultdict(set)
        tgt_to_srcs: Dict[str, Set[str]] = defaultdict(set)
        for e in pre:
            src_to_tgts[e[0]].add(e[1])
            tgt_to_srcs[e[1]].add(e[0])

        ks = "*" if any(len(v) > 1 for v in src_to_tgts.values()) else "1"
        kt = "*" if any(len(v) > 1 for v in tgt_to_srcs.values()) else "1"

        el[ai] = lbl
        ek[ai] = (ks, kt)
        ee[ai] = (sc, tc)

    return BehaviorGraph(
        set(alpha.values()), set(ak2i.values()),
        nact, nobj, el, ek, ee, alpha, beta,
    )


# ══════════════════════════════════════════════════════════════════════════════
# §5  Isomorphism  (footprint-accelerated)
# ══════════════════════════════════════════════════════════════════════════════

def _beh_to_nx(beh: BehaviorGraph) -> nx.DiGraph:
    """
    Convert BehaviorGraph to nx.DiGraph for isomorphism checking.
    Parallel abstract edges between the same (src, tgt) pair are collapsed
    into one DiGraph edge whose attribute is a sorted tuple of (label, kappa).
    """
    G: nx.DiGraph = nx.DiGraph()
    for n in beh.abstract_nodes:
        G.add_node(n,
                   act=beh.node_activity[n],
                   obj=frozenset(beh.node_objects[n]))

    by_pair: Dict[Tuple[int, int], List] = defaultdict(list)
    for ae in beh.abstract_edges:
        s, t = beh.edge_endpoints[ae]
        by_pair[(s, t)].append((str(beh.edge_label[ae]), beh.edge_kappa[ae]))

    for (s, t), attrs in by_pair.items():
        G.add_edge(s, t, edges=tuple(sorted(attrs)))
    return G


def are_isomorphic(b1: BehaviorGraph, b2: BehaviorGraph) -> bool:
    """
    Label-preserving graph isomorphism check between two BehaviorGraphs.
    Uses footprint pre-filtering to avoid VF2 when possible.
    """
    # Fast structural pre-filter
    if len(b1.abstract_nodes) != len(b2.abstract_nodes):
        return False
    if len(b1.abstract_edges) != len(b2.abstract_edges):
        return False

    fp1 = compute_footprint(b1)
    fp2 = compute_footprint(b2)
    if fp1 != fp2:
        return False

    # Full VF2 isomorphism only when footprints match
    nm = lambda d1, d2: d1["act"] == d2["act"] and d1["obj"] == d2["obj"]
    em = lambda d1, d2: d1["edges"] == d2["edges"]
    return nx.is_isomorphic(_beh_to_nx(b1), _beh_to_nx(b2),
                            node_match=nm, edge_match=em)


def compute_iso_classes(behaviors: List[BehaviorGraph]) -> List[int]:
    """
    Assign a local iso-class id to each BehaviorGraph in the list.
    Same id ↔ isomorphic (within this list).

    Optimisation: group by footprint first — VF2 only within same footprint group.
    """
    n    = len(behaviors)
    ids  = [-1] * n
    fps  = [compute_footprint(b) for b in behaviors]

    # Build footprint → [indices] map
    fp_groups: Dict[BehaviorFootprint, List[int]] = defaultdict(list)
    for i, fp in enumerate(fps):
        fp_groups[fp].append(i)

    nxt = 0
    for group in fp_groups.values():
        # Within each group all footprints are identical → run VF2
        local_ids: Dict[int, int] = {}   # index → class id within group
        for i in group:
            if ids[i] >= 0:
                continue
            ids[i] = nxt
            local_ids[i] = nxt
            for j in group:
                if ids[j] < 0 and are_isomorphic(behaviors[i], behaviors[j]):
                    ids[j] = nxt
            nxt += 1

    return ids