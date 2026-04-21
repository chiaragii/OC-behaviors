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

INPUT_OCEL = "order-management.sqlite"

OUTPUT_HIERARCHY_JSON = "hierarchy_all.json"
OUTPUT_SUBLOG_JSONOCEL = "order-management-sub.jsonocel"

# opzionale: prova anche a salvarlo in sqlite
OUTPUT_SUBLOG_SQLITE = "order-management-sub.sqlite"


KEEP_TYPES = {"packages", "orders", "items"}

ITEM_TYPE = "items"
PRODUCT_TYPE = "products"

ORDER_TYPE = "orders"
CUSTOMER_TYPE = "customers"

EMPLOYEE_TYPE = "employees"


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
# HELPERS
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

    Esempi:
      items -> products
      orders -> customers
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


def event_employee_attributes(
    relations: pd.DataFrame,
    event_id_col: str,
    object_id_col: str,
    object_type_col: str,
    employee_type: str = "employees",
) -> pd.DataFrame:
    """
    Trasforma gli employees in attributi evento:
      - employee_ids
      - employee_count
    """
    rel = relations[[event_id_col, object_id_col, object_type_col]].drop_duplicates().copy()
    rel[event_id_col] = rel[event_id_col].astype(str)
    rel[object_id_col] = rel[object_id_col].astype(str)
    rel[object_type_col] = rel[object_type_col].astype(str)

    emp_rel = rel[rel[object_type_col] == employee_type][[event_id_col, object_id_col]]

    if emp_rel.empty:
        return pd.DataFrame(columns=[event_id_col, "employee_ids", "employee_count"])

    emp_by_event = (
        emp_rel.groupby(event_id_col)[object_id_col]
        .agg(lambda s: sorted(set(map(str, s))))
        .to_dict()
    )

    rows = []
    for eid, emp_list in emp_by_event.items():
        rows.append({
            event_id_col: eid,
            "employee_ids": "|".join(emp_list),
            "employee_count": len(emp_list),
        })

    return pd.DataFrame(rows)


def build_hierarchy_json(
    order_to_customer: Dict[str, str],
    item_to_product: Dict[str, str],
) -> dict:
    return {
        "_doc": {
            "format": "OCEL Behavior Hierarchy JSON",
            "rules": [
                "Top-level keys are object type names (must match the OCEL).",
                "Each type maps to an ordered list of level specs.",
                "Level 0 (object identity) and the final level (type name) are implicit.",
                "Intermediate levels are listed in order from finest to coarsest.",
                "Types absent from this file get a default 1-level hierarchy (id → type).",
                "The 'mapping' dict keys must cover all objects of that type (or be a subset; unmapped objects get label '?<id>')."
            ]
        },
        "packages": [],
        "orders": [
            {
                "name": "customers",
                "mapping": order_to_customer
            }
        ],
        "items": [
            {
                "name": "products",
                "mapping": item_to_product
            }
        ]
    }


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

    # normalizzazione a stringa
    events[eid] = events[eid].astype(str)
    objects[oid] = objects[oid].astype(str)
    objects[otype] = objects[otype].astype(str)
    relations[eid] = relations[eid].astype(str)
    relations[oid] = relations[oid].astype(str)
    relations[otype] = relations[otype].astype(str)

    # --------------------------------------------------------
    # 1) Costruzione gerarchie sul log originale
    # --------------------------------------------------------
    item_ids = to_str_set(objects.loc[objects[otype] == ITEM_TYPE, oid])
    order_ids = to_str_set(objects.loc[objects[otype] == ORDER_TYPE, oid])
    package_ids = to_str_set(objects.loc[objects[otype] == "packages", oid])

    item_to_product, item_ambiguous = infer_unique_parent_mapping_from_event_cooccurrence(
        relations=relations,
        all_child_ids=item_ids,
        child_type=ITEM_TYPE,
        parent_type=PRODUCT_TYPE,
        event_id_col=eid,
        object_id_col=oid,
        object_type_col=otype,
    )

    order_to_customer, order_ambiguous = infer_unique_parent_mapping_from_event_cooccurrence(
        relations=relations,
        all_child_ids=order_ids,
        child_type=ORDER_TYPE,
        parent_type=CUSTOMER_TYPE,
        event_id_col=eid,
        object_id_col=oid,
        object_type_col=otype,
    )

    hierarchy = build_hierarchy_json(
        order_to_customer=order_to_customer,
        item_to_product=item_to_product,
    )

    with open(OUTPUT_HIERARCHY_JSON, "w", encoding="utf-8") as f:
        json.dump(hierarchy, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------
    # 2) Employees -> attributi evento
    # --------------------------------------------------------
    emp_attrs = event_employee_attributes(
        relations=relations,
        event_id_col=eid,
        object_id_col=oid,
        object_type_col=otype,
        employee_type=EMPLOYEE_TYPE,
    )

    if not emp_attrs.empty:
        events = events.merge(emp_attrs, on=eid, how="left")
    else:
        events["employee_ids"] = ""
        events["employee_count"] = 0

    events["employee_ids"] = events["employee_ids"].fillna("")
    events["employee_count"] = events["employee_count"].fillna(0).astype(int)

    # --------------------------------------------------------
    # 3) Taglio del sottolog: tengo solo packages, orders, items
    # --------------------------------------------------------
    kept_objects = objects[objects[otype].isin(KEEP_TYPES)].copy()
    kept_object_ids = set(kept_objects[oid].astype(str))

    kept_relations = relations[relations[oid].astype(str).isin(kept_object_ids)].copy()
    kept_event_ids = set(kept_relations[eid].astype(str))

    kept_events = events[events[eid].astype(str).isin(kept_event_ids)].copy()

    # --------------------------------------------------------
    # 4) Ricostruisco l'OCEL filtrato
    # --------------------------------------------------------
    sub_ocel = copy.deepcopy(ocel)
    sub_ocel.events = kept_events
    sub_ocel.objects = kept_objects
    sub_ocel.relations = kept_relations

    # pulizia finale
    sub_ocel = propagate_relations_filtering(sub_ocel)

    # --------------------------------------------------------
    # 5) Salvataggio sublog
    # --------------------------------------------------------
    write_ocel_any(sub_ocel, OUTPUT_SUBLOG_JSONOCEL)

    sqlite_saved = False
    try:
        write_ocel_any(sub_ocel, OUTPUT_SUBLOG_SQLITE)
        sqlite_saved = True
    except Exception:
        sqlite_saved = False

    # --------------------------------------------------------
    # 6) Report finale
    # --------------------------------------------------------
    unresolved_items = {k: v for k, v in item_ambiguous.items() if item_to_product[k].startswith("?")}
    unresolved_orders = {k: v for k, v in order_ambiguous.items() if order_to_customer[k].startswith("?")}

    print("\n=== FILE CREATI ===")
    print(f"Gerarchia JSON: {Path(OUTPUT_HIERARCHY_JSON).resolve()}")
    print(f"Sublog JSON-OCEL: {Path(OUTPUT_SUBLOG_JSONOCEL).resolve()}")
    if sqlite_saved:
        print(f"Sublog SQLite: {Path(OUTPUT_SUBLOG_SQLITE).resolve()}")
    else:
        print("Sublog SQLite: non salvato (export non supportato nella tua versione)")

    print("\n=== DIMENSIONI SUBLOG ===")
    print(f"Eventi:    {len(sub_ocel.events)}")
    print(f"Oggetti:   {len(sub_ocel.objects)}")
    print(f"Relazioni: {len(sub_ocel.relations)}")

    print("\nTipi oggetto rimasti:")
    print(sub_ocel.objects[otype].value_counts().to_dict())

    print("\n=== GERARCHIE ===")
    print(f"packages: {len(package_ids)} oggetti (nessun livello intermedio)")
    print(f"orders -> customers: {len(order_to_customer)} mapping")
    print(f"items -> products:   {len(item_to_product)} mapping")

    print("\n=== NON RISOLTI ===")
    print(f"Items non risolti:  {len(unresolved_items)}")
    print(f"Orders non risolti: {len(unresolved_orders)}")

    if unresolved_items:
        print("\nEsempi items non risolti:")
        for i, (k, v) in enumerate(unresolved_items.items()):
            print(f"  {k} -> candidati: {v}")
            if i >= 9:
                break

    if unresolved_orders:
        print("\nEsempi orders non risolti:")
        for i, (k, v) in enumerate(unresolved_orders.items()):
            print(f"  {k} -> candidati: {v}")
            if i >= 9:
                break


if __name__ == "__main__":
    main()