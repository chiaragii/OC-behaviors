from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd
import pm4py
from pm4py.objects.ocel.util.filtering_utils import propagate_relations_filtering


# ============================================================
# CONFIG
# ============================================================

INPUT_OCEL = "ContainerLogistics.sqlite"

OUTPUT_HIERARCHY_JSON = "hierarchy_all.json"
OUTPUT_SUBLOG_JSONOCEL = "ContainerLogistics-sub.jsonocel"
OUTPUT_SUBLOG_SQLITE = "ContainerLogistics-sub.sqlite"

EXCLUDED_TYPES = {"Truck", "Forklift"}

CONTAINER_TYPE = "Container"
TRUCK_TYPE = "Truck"
FORKLIFT_TYPE = "Forklift"


# ============================================================
# IO HELPERS
# ============================================================

def read_ocel_any(path: str):
    try:
        return pm4py.read_ocel2_sqlite(path)
    except Exception:
        return pm4py.read_ocel(path)


def write_ocel_any(ocel, path: str):
    try:
        pm4py.write_ocel2(ocel, path)
    except Exception:
        pm4py.write.write_ocel(ocel, path)


# ============================================================
# GENERIC HELPERS
# ============================================================

def to_str_set(values: Iterable) -> Set[str]:
    return {str(v) for v in values if pd.notna(v)}


def infer_unique_parent_mapping_from_event_cooccurrence(
    relations: pd.DataFrame,
    all_child_ids: Set[str],
    child_type: str,
    parent_type: str,
    event_id_col: str,
    object_id_col: str,
    object_type_col: str,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """
    Costruisce una mappa child -> parent usando la co-occorrenza negli eventi.

    Regola:
    - se l'intersezione dei parent osservati nei vari eventi del child ha cardinalità 1,
      uso quel parent;
    - altrimenti, se l'unione ha cardinalità 1, uso comunque quel parent;
    - altrimenti il child resta non risolto: '?<child_id>'
    """
    rel = relations[[event_id_col, object_id_col, object_type_col]].drop_duplicates().copy()
    rel[event_id_col] = rel[event_id_col].astype(str)
    rel[object_id_col] = rel[object_id_col].astype(str)
    rel[object_type_col] = rel[object_type_col].astype(str)

    child_rel = rel[rel[object_type_col] == child_type]
    parent_rel = rel[rel[object_type_col] == parent_type]

    parents_by_event: Dict[str, Set[str]] = (
        parent_rel.groupby(event_id_col)[object_id_col]
        .agg(lambda s: set(map(str, s)))
        .to_dict()
    )

    events_by_child: Dict[str, List[str]] = (
        child_rel.groupby(object_id_col)[event_id_col]
        .agg(list)
        .to_dict()
    )

    mapping: Dict[str, str] = {}
    ambiguous: Dict[str, List[str]] = {}

    for child_id in sorted(all_child_ids):
        evs = events_by_child.get(child_id, [])
        candidate_sets = [parents_by_event[e] for e in evs if e in parents_by_event]

        if not candidate_sets:
            mapping[child_id] = f"?{child_id}"
            ambiguous[child_id] = []
            continue

        inter = set.intersection(*candidate_sets)
        union = set().union(*candidate_sets)

        if len(inter) == 1:
            mapping[child_id] = next(iter(inter))
        elif len(union) == 1:
            mapping[child_id] = next(iter(union))
        else:
            mapping[child_id] = f"?{child_id}"
            ambiguous[child_id] = sorted(union)

    return mapping, ambiguous


def event_resource_attributes(
    relations: pd.DataFrame,
    event_id_col: str,
    object_id_col: str,
    object_type_col: str,
    resource_type: str,
    attr_prefix: str,
) -> pd.DataFrame:
    """
    Trasforma un object type in attributi evento.

    Esempio:
      Forklift -> forklift_ids, forklift_count
    """
    rel = relations[[event_id_col, object_id_col, object_type_col]].drop_duplicates().copy()
    rel[event_id_col] = rel[event_id_col].astype(str)
    rel[object_id_col] = rel[object_id_col].astype(str)
    rel[object_type_col] = rel[object_type_col].astype(str)

    res_rel = rel[rel[object_type_col] == resource_type][[event_id_col, object_id_col]]

    if res_rel.empty:
        return pd.DataFrame(columns=[event_id_col, f"{attr_prefix}_ids", f"{attr_prefix}_count"])

    by_event = (
        res_rel.groupby(event_id_col)[object_id_col]
        .agg(lambda s: sorted(set(map(str, s))))
        .to_dict()
    )

    rows = []
    for eid, ids_list in by_event.items():
        rows.append({
            event_id_col: eid,
            f"{attr_prefix}_ids": "|".join(ids_list),
            f"{attr_prefix}_count": len(ids_list),
        })

    return pd.DataFrame(rows)


def build_hierarchy_json(
    container_to_truck: Dict[str, str],
    kept_types: List[str],
) -> dict:
    """
    Costruisce il file gerarchico.
    Solo Container ha un livello intermedio esplicito: Truck.
    Gli altri tipi restano con gerarchia implicita id -> type.
    """
    hierarchy = {
        "_doc": {
            "format": "OCEL Behavior Hierarchy JSON",
            "rules": [
                "Top-level keys are object type names (must match the OCEL).",
                "Each type maps to an ordered list of level specs.",
                "Level 0 (object identity) and the final level (type name) are implicit.",
                "Intermediate levels are listed in order from finest to coarsest.",
                "Types absent from this file get a default 1-level hierarchy (id -> type).",
                "If an object is unresolved, its mapping value is '?<object_id>'."
            ],
            "note": "Forklift is not kept as object type in the sublog: it is moved to event attributes."
        }
    }

    for ot in kept_types:
        hierarchy[ot] = []

    if CONTAINER_TYPE in kept_types:
        hierarchy[CONTAINER_TYPE] = [
            {
                "name": "truck",
                "mapping": container_to_truck
            }
        ]

    return hierarchy


# ============================================================
# MAIN
# ============================================================

def main():
    ocel = read_ocel_any(INPUT_OCEL)

    events = ocel.events.copy()
    objects = ocel.objects.copy()
    relations = ocel.relations.copy()

    eid = ocel.event_id_column
    oid = ocel.object_id_column
    otype = ocel.object_type_column

    # -----------------------------------
    # Normalizzazione a stringa
    # -----------------------------------
    events[eid] = events[eid].astype(str)
    objects[oid] = objects[oid].astype(str)
    objects[otype] = objects[otype].astype(str)
    relations[eid] = relations[eid].astype(str)
    relations[oid] = relations[oid].astype(str)
    relations[otype] = relations[otype].astype(str)

    # -----------------------------------
    # Tipi da tenere / escludere
    # -----------------------------------
    all_types = sorted(objects[otype].dropna().astype(str).unique().tolist())
    keep_types = [t for t in all_types if t not in EXCLUDED_TYPES]

    # -----------------------------------
    # 1) Gerarchia Container -> Truck
    #    costruita sul log completo
    # -----------------------------------
    container_ids = to_str_set(objects.loc[objects[otype] == CONTAINER_TYPE, oid])

    container_to_truck, ambiguous_containers = infer_unique_parent_mapping_from_event_cooccurrence(
        relations=relations,
        all_child_ids=container_ids,
        child_type=CONTAINER_TYPE,
        parent_type=TRUCK_TYPE,
        event_id_col=eid,
        object_id_col=oid,
        object_type_col=otype,
    )

    hierarchy = build_hierarchy_json(
        container_to_truck=container_to_truck,
        kept_types=keep_types,
    )

    with open(OUTPUT_HIERARCHY_JSON, "w", encoding="utf-8") as f:
        json.dump(hierarchy, f, ensure_ascii=False, indent=2)

    # -----------------------------------
    # 2) Forklift -> attributi evento
    # -----------------------------------
    forklift_attrs = event_resource_attributes(
        relations=relations,
        event_id_col=eid,
        object_id_col=oid,
        object_type_col=otype,
        resource_type=FORKLIFT_TYPE,
        attr_prefix="forklift",
    )

    if not forklift_attrs.empty:
        events = events.merge(forklift_attrs, on=eid, how="left")
    else:
        events["forklift_ids"] = ""
        events["forklift_count"] = 0

    events["forklift_ids"] = events["forklift_ids"].fillna("")
    events["forklift_count"] = events["forklift_count"].fillna(0).astype(int)

    # opzionale ma utile
    events["has_forklift"] = events["forklift_count"] > 0

    # -----------------------------------
    # 3) Taglio del sottolog:
    #    tengo tutti i tipi tranne Truck e Forklift
    # -----------------------------------
    kept_objects = objects[objects[otype].isin(keep_types)].copy()
    kept_object_ids = set(kept_objects[oid].astype(str))

    kept_relations = relations[relations[oid].astype(str).isin(kept_object_ids)].copy()
    kept_event_ids = set(kept_relations[eid].astype(str))

    kept_events = events[events[eid].astype(str).isin(kept_event_ids)].copy()

    # -----------------------------------
    # 4) Ricostruzione OCEL filtrato
    # -----------------------------------
    sub_ocel = copy.deepcopy(ocel)
    sub_ocel.events = kept_events
    sub_ocel.objects = kept_objects
    sub_ocel.relations = kept_relations

    # pulizia finale coerente
    sub_ocel = propagate_relations_filtering(sub_ocel)

    # -----------------------------------
    # 5) Salvataggio
    # -----------------------------------
    write_ocel_any(sub_ocel, OUTPUT_SUBLOG_JSONOCEL)

    sqlite_saved = False
    try:
        write_ocel_any(sub_ocel, OUTPUT_SUBLOG_SQLITE)
        sqlite_saved = True
    except Exception:
        sqlite_saved = False

    # -----------------------------------
    # 6) Report finale
    # -----------------------------------
    unresolved_containers = {
        k: v for k, v in ambiguous_containers.items()
        if container_to_truck.get(k, "").startswith("?")
    }

    print("\n=== FILE CREATI ===")
    print(f"Gerarchia JSON:  {Path(OUTPUT_HIERARCHY_JSON).resolve()}")
    print(f"Sublog JSONOCEL: {Path(OUTPUT_SUBLOG_JSONOCEL).resolve()}")
    if sqlite_saved:
        print(f"Sublog SQLite:   {Path(OUTPUT_SUBLOG_SQLITE).resolve()}")
    else:
        print("Sublog SQLite:   non salvato (export non supportato dalla tua versione)")

    print("\n=== DIMENSIONI SUBLOG ===")
    print(f"Eventi:    {len(sub_ocel.events)}")
    print(f"Oggetti:   {len(sub_ocel.objects)}")
    print(f"Relazioni: {len(sub_ocel.relations)}")

    print("\n=== TIPI OGGETTO RIMASTI ===")
    print(sub_ocel.objects[otype].value_counts().to_dict())

    print("\n=== COLONNE EVENTO AGGIUNTE ===")
    print(["forklift_ids", "forklift_count", "has_forklift"])

    print("\n=== GERARCHIA COSTRUITA ===")
    print(f"{CONTAINER_TYPE} -> {TRUCK_TYPE}: {len(container_to_truck)} mapping")

    print("\n=== CONTAINER NON RISOLTI ===")
    print(f"Totale: {len(unresolved_containers)}")
    if unresolved_containers:
        for i, (cid, candidates) in enumerate(unresolved_containers.items()):
            print(f"  {cid} -> candidati truck: {candidates}")
            if i >= 9:
                break


if __name__ == "__main__":
    main()