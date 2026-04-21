from itertools import combinations

import pm4py
import pandas as pd
from collections import defaultdict, Counter
from pm4py.read import read_ocel2_sqlite
from pm4py.algo.transformation.ocel.split_ocel import algorithm as split_ocel_algorithm

def ordered_intersection_with_multiplicity(seq_a, seq_b):
    """
    Intersezione multinsieme tra due sequenze, preservando l'ordine di seq_a.
    Se uno step compare 2 volte in entrambe, lo tiene 2 volte.
    """
    cnt = Counter(seq_a) & Counter(seq_b)
    used = Counter()
    out = []

    for x in seq_a:
        if used[x] < cnt[x]:
            out.append(x)
            used[x] += 1

    return tuple(out)


def common_activities(sig_a, sig_b):
    """
    Attività comuni ignorando la parte tipologica.
    Preserva ordine e molteplicità rispetto a sig_a.
    """
    acts_a = [activity for activity, _ in sig_a]
    acts_b = [activity for activity, _ in sig_b]
    return ordered_intersection_with_multiplicity(acts_a, acts_b)


def common_steps(sig_a, sig_b):
    """
    Step comuni esatti:
    (activity, typed_cardinality) in comune tra due signature.
    """
    return ordered_intersection_with_multiplicity(sig_a, sig_b)


def build_signature_catalog(all_groups):
    """
    Trasforma all_groups in una lista piatta con ID di signature.
    Una riga = un gruppo di oggetti che condivide la stessa signature.
    """
    rows = []
    sig_counter = 1

    for cc_idx, by_type in all_groups.items():
        for obj_type, groups in by_type.items():
            for sig, obj_ids in groups.items():
                rows.append({
                    "component": cc_idx,
                    "object_type": obj_type,
                    "signature_id": f"S{sig_counter}",
                    "group_size": len(obj_ids),
                    "objects": list(obj_ids),
                    "flow_length": len(sig),
                    "signature": sig
                })
                sig_counter += 1

    return pd.DataFrame(rows)


def compare_signatures(catalog_df):
    """
    Confronta le signature a coppie dentro la stessa componente e lo stesso object type.
    Restituisce una tabella con eventi/attività in comune.
    """
    rows = []

    grouped = catalog_df.groupby(["component", "object_type"], sort=False)

    for (cc_idx, obj_type), df in grouped:
        records = df.to_dict("records")

        for a, b in combinations(records, 2):
            sig_a = a["signature"]
            sig_b = b["signature"]

            shared_steps = common_steps(sig_a, sig_b)
            shared_acts = common_activities(sig_a, sig_b)

            rows.append({
                "component": cc_idx,
                "object_type": obj_type,

                "signature_a": a["signature_id"],
                "signature_b": b["signature_id"],

                "group_size_a": a["group_size"],
                "group_size_b": b["group_size"],

                "flow_length_a": a["flow_length"],
                "flow_length_b": b["flow_length"],

                "num_shared_steps": len(shared_steps),
                "shared_steps": shared_steps,

                "num_shared_activities": len(shared_acts),
                "shared_activities": shared_acts,
            })

    return pd.DataFrame(rows)

# =========================
# 1) STATISTICHE COMPONENTI
# =========================

def connected_components_stats(ocel, label="OCEL"):
    components = split_ocel_algorithm.apply(ocel)

    num_objects_cc = [len(cc.objects) for cc in components]
    num_events_cc = [len(cc.events) for cc in components]

    rel_global = ocel.relations.drop_duplicates(
        subset=[ocel.event_id_column, ocel.object_id_column]
    )

    ev_per_obj_global = (
        rel_global
        .groupby(ocel.object_id_column)[ocel.event_id_column]
        .nunique()
    )

    avg_ev_per_obj_each_cc = []
    for cc in components:
        rel_cc = cc.relations.drop_duplicates(
            subset=[cc.event_id_column, cc.object_id_column]
        )
        ev_per_obj_cc = (
            rel_cc
            .groupby(cc.object_id_column)[cc.event_id_column]
            .nunique()
        )
        avg_ev_per_obj_each_cc.append(float(ev_per_obj_cc.mean()) if len(ev_per_obj_cc) > 0 else 0.0)

    stats = {
        "label": label,
        "num_connected_components": int(len(components)),
        "total_objects": int(len(ocel.objects)),
        "total_events": int(len(ocel.events)),
        "avg_objects_per_component": float(pd.Series(num_objects_cc).mean()) if num_objects_cc else 0.0,
        "median_objects_per_component": float(pd.Series(num_objects_cc).median()) if num_objects_cc else 0.0,
        "max_objects_in_component": int(pd.Series(num_objects_cc).max()) if num_objects_cc else 0,
        "avg_events_per_component": float(pd.Series(num_events_cc).mean()) if num_events_cc else 0.0,
        "median_events_per_component": float(pd.Series(num_events_cc).median()) if num_events_cc else 0.0,
        "max_events_in_component": int(pd.Series(num_events_cc).max()) if num_events_cc else 0,
        "avg_events_per_object_global": float(ev_per_obj_global.mean()) if len(ev_per_obj_global) > 0 else 0.0,
        "median_events_per_object_global": float(ev_per_obj_global.median()) if len(ev_per_obj_global) > 0 else 0.0,
        "avg_events_per_object_componentwise": float(pd.Series(avg_ev_per_obj_each_cc).mean()) if avg_ev_per_obj_each_cc else 0.0,
    }

    return stats, components


# ==========================================
# 2) PREPROCESSING VELOCE PER UNA COMPONENTE
# ==========================================

def preprocess_component(cc):
    eid = cc.event_id_column
    oid = cc.object_id_column
    otype = cc.object_type_column
    act = cc.event_activity
    ts = cc.event_timestamp

    # relations contiene già tutte le colonne che servono
    rel = cc.relations[[eid, act, ts, oid, otype]].drop_duplicates(
        subset=[eid, oid]
    ).copy()

    rel = rel.sort_values(by=[ts, act, eid, oid]).reset_index(drop=True)

    # object_id -> object_type
    obj_type_map = (
        cc.objects[[oid, otype]]
        .drop_duplicates(subset=[oid])
        .set_index(oid)[otype]
        .to_dict()
    )

    # event_id -> {object_type: count}
    counts = rel.groupby([eid, otype]).size()
    event_to_type_counts = defaultdict(dict)
    for (ev_id, obj_type), cnt in counts.items():
        event_to_type_counts[ev_id][obj_type] = int(cnt)

    # object_id -> [(event_id, activity), ...] in ordine temporale
    object_event_sequence = {}
    for obj_id, df in rel.groupby(oid, sort=False):
        object_event_sequence[obj_id] = list(zip(df[eid].tolist(), df[act].tolist()))

    return {
        "rel": rel,
        "obj_type_map": obj_type_map,
        "event_to_type_counts": dict(event_to_type_counts),
        "object_event_sequence": object_event_sequence,
    }


# =====================================
# 3) SIGNATURE DI UN SINGOLO OGGETTO
# =====================================

def get_object_signature_from_cache(
    object_id,
    obj_type_map,
    event_to_type_counts,
    object_event_sequence,
    include_self_type=False
):
    obj_type = obj_type_map[object_id]
    seq = object_event_sequence.get(object_id, [])

    signature = []

    for ev_id, activity in seq:
        type_counts = dict(event_to_type_counts.get(ev_id, {}))

        if not include_self_type:
            if obj_type in type_counts:
                type_counts[obj_type] -= 1
                if type_counts[obj_type] <= 0:
                    del type_counts[obj_type]

        # cardinalità binaria: 1 oppure N
        typed_cardinality = tuple(
            sorted(
                (ot, 1 if cnt == 1 else "N")
                for ot, cnt in type_counts.items()
            )
        )

        signature.append((activity, typed_cardinality))

    return tuple(signature)


# =================================================
# 4) GROUPING OGGETTI PER FLUSSO DENTRO COMPONENTE
# =================================================

def group_objects_by_flow_in_component(cc, include_self_type=False):
    cache = preprocess_component(cc)

    obj_type_map = cache["obj_type_map"]
    event_to_type_counts = cache["event_to_type_counts"]
    object_event_sequence = cache["object_event_sequence"]

    # result[obj_type][signature] = [obj_ids]
    result = defaultdict(lambda: defaultdict(list))

    for obj_id, obj_type in obj_type_map.items():
        sig = get_object_signature_from_cache(
            object_id=obj_id,
            obj_type_map=obj_type_map,
            event_to_type_counts=event_to_type_counts,
            object_event_sequence=object_event_sequence,
            include_self_type=include_self_type
        )
        result[obj_type][sig].append(obj_id)

    return result


# =========================================================
# 5) APPLICA IL GROUPING A TUTTE LE COMPONENTI CONNESSE
# =========================================================

def group_objects_by_flow_over_connected_components(components, include_self_type=False):
    all_groups = {}

    for i, cc in enumerate(components, start=1):
        all_groups[i] = group_objects_by_flow_in_component(
            cc,
            include_self_type=include_self_type
        )

    return all_groups, components


# =====================
# 6) STAMPA DETTAGLIATA
# =====================

def print_grouped_flows(all_groups):
    for cc_idx, by_type in all_groups.items():
        print(f"\n========== COMPONENTE {cc_idx} ==========")

        for obj_type, groups in by_type.items():
            print(f"\nTipo oggetto: {obj_type}")
            print(f"Numero gruppi di flusso: {len(groups)}")

            for g_idx, (sig, obj_ids) in enumerate(groups.items(), start=1):
                print(f"\n  Gruppo {g_idx}")
                print(f"  Cardinalità gruppo: {len(obj_ids)}")
                print(f"  Oggetti: {obj_ids}")
                print("  Flusso:")

                for step_idx, (activity, typed_cardinality) in enumerate(sig, start=1):
                    print(f"    {step_idx}. {activity} -> {typed_cardinality}")


# ====================
# 7) VERSIONE SINTETICA
# ====================

def grouped_flows_summary(all_groups):
    rows = []

    for cc_idx, by_type in all_groups.items():
        for obj_type, groups in by_type.items():
            for g_idx, (sig, obj_ids) in enumerate(groups.items(), start=1):
                rows.append({
                    "component": cc_idx,
                    "object_type": obj_type,
                    "group": g_idx,
                    "group_size": len(obj_ids),
                    "flow_length": len(sig),
                    "objects": obj_ids,
                    "signature": sig
                })

    return pd.DataFrame(rows)


# ====================
# 8) ESEMPIO COMPLETO
# ====================

if __name__ == "__main__":
    # ocel = read_ocel2_sqlite("datasets/order-management/order-management-sub.sqlite")

    ocel = pm4py.read_ocel("datasets/p2p/p2p.jsonocel")

    import pm4py

    from core import (
        extract_process_executions,
        LevelConfiguration,
        OCELLevelGraph,
        compute_behavior,
        compute_iso_classes,
    )

    # 2) mappa object_id -> object_type
    obj_types = dict(zip(ocel.objects["ocel:oid"], ocel.objects["ocel:type"]))

    # 3) estrai le process executions
    executions = extract_process_executions(ocel)

    print('fine esecuzioni')

    # 4) configurazione livelli: tutto a livello 0
    lc = LevelConfiguration(
        config={},  # oppure {tipo: 0 for tipo in set(obj_types.values())}
        hierarchies={},  # non servono se resti sempre a livello 0
        obj_types=obj_types,
    )

    # 5) calcola un behavior graph per ogni execution
    behaviors = []
    for ex in executions:
        lg = OCELLevelGraph(ex, lc)
        beh = compute_behavior(lg)
        behaviors.append(beh)

    print('fine behaviors')

    # 6) calcola le classi di isomorfismo
    iso_ids = compute_iso_classes(behaviors)

    print('fine iso')

    print("Numero executions:", len(executions))
    print("Iso classes:", iso_ids)

    print(ocel)
