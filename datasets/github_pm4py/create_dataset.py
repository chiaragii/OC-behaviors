from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, List

import pandas as pd
import pm4py
from pm4py.objects.ocel.obj import OCEL


RESOURCE_TYPE = "org:resource"
REPO_TYPE = "case:repo"
PARENT_REPO_ATTR = "parent_case_repo"


def load_ocel(path: str) -> OCEL:
    """
    Prova a leggere l'OCEL sia come OCEL 2.0 sia come OCEL 1.0.
    """
    errors = []

    for fn_name in ["read_ocel2", "read_ocel"]:
        fn = getattr(pm4py, fn_name, None)
        if fn is None:
            continue
        try:
            return fn(path)
        except Exception as e:
            errors.append(f"{fn_name}: {e}")

    raise RuntimeError(
        "Impossibile leggere l'OCEL.\n" + "\n".join(errors)
    )


def save_ocel(ocel: OCEL, path: str) -> None:
    """
    Prova a salvare l'OCEL sia come OCEL 2.0 sia come OCEL 1.0.
    """
    errors = []

    for fn_name in ["write_ocel", "write_ocel2"]:
        fn = getattr(pm4py, fn_name, None)
        if fn is None:
            continue
        try:
            fn(ocel, path)
            return
        except Exception as e:
            errors.append(f"{fn_name}: {e}")

    raise RuntimeError(
        "Impossibile salvare l'OCEL.\n" + "\n".join(errors)
    )


def infer_resource_repo_mapping(
    ocel: OCEL,
    resource_type: str = RESOURCE_TYPE,
    repo_type: str = REPO_TYPE,
) -> Tuple[Dict[str, str], pd.DataFrame, pd.Series]:
    """
    Ricostruisce la mappa resource -> repo tramite co-occorrenza nello stesso evento.

    Ritorna:
    - mapping finale resource_id -> repo_id
    - tabella con tutte le frequenze (resource_id, repo_id, count)
    - serie con le resource ambigue (associate a più repo)
    """
    rel = ocel.relations.copy()

    required = {"ocel:eid", "ocel:oid", "ocel:type"}
    missing = required - set(rel.columns)
    if missing:
        raise ValueError(f"Mancano colonne in ocel.relations: {missing}")

    rel_res = (
        rel[rel["ocel:type"] == resource_type][["ocel:eid", "ocel:oid"]]
        .rename(columns={"ocel:oid": "resource_id"})
        .drop_duplicates()
    )

    rel_repo = (
        rel[rel["ocel:type"] == repo_type][["ocel:eid", "ocel:oid"]]
        .rename(columns={"ocel:oid": "repo_id"})
        .drop_duplicates()
    )

    pairs = rel_res.merge(rel_repo, on="ocel:eid", how="inner")

    if pairs.empty:
        raise ValueError(
            f"Nessuna co-occorrenza trovata tra {resource_type} e {repo_type}."
        )

    freq = (
        pairs.groupby(["resource_id", "repo_id"])
        .size()
        .reset_index(name="count")
        .sort_values(["resource_id", "count", "repo_id"], ascending=[True, False, True])
    )

    # Per ogni resource scegliamo il repo più frequente
    best = freq.drop_duplicates(subset=["resource_id"], keep="first")
    mapping = dict(zip(best["resource_id"], best["repo_id"]))

    ambiguous = (
        freq.groupby("resource_id")["repo_id"]
        .nunique()
    )
    ambiguous = ambiguous[ambiguous > 1].sort_values(ascending=False)

    return mapping, freq, ambiguous


def attach_parent_repo_to_resources(
    ocel: OCEL,
    mapping: Dict[str, str],
    resource_type: str = RESOURCE_TYPE,
    parent_attr: str = PARENT_REPO_ATTR,
) -> List[str]:
    """
    Aggiunge agli oggetti org:resource l'attributo parent_case_repo.
    Ritorna la lista delle resource senza parent trovato.
    """
    objs = ocel.objects.copy()

    required = {"ocel:oid", "ocel:type"}
    missing = required - set(objs.columns)
    if missing:
        raise ValueError(f"Mancano colonne in ocel.objects: {missing}")

    is_resource = objs["ocel:type"] == resource_type
    objs.loc[is_resource, parent_attr] = objs.loc[is_resource, "ocel:oid"].map(mapping)

    missing_parent = objs.loc[is_resource & objs[parent_attr].isna(), "ocel:oid"].tolist()

    ocel.objects = objs
    return missing_parent


def remove_repo_objects_from_ocel(
    ocel: OCEL,
    repo_type: str = REPO_TYPE,
    drop_orphan_events: bool = True,
) -> OCEL:
    """
    Rimuove gli oggetti case:repo e tutte le loro relazioni dal log.
    Se richiesto, elimina anche gli eventi che restano senza oggetti collegati.
    """
    repo_ids = set(
        ocel.objects.loc[ocel.objects["ocel:type"] == repo_type, "ocel:oid"].tolist()
    )

    new_objects = ocel.objects.loc[ocel.objects["ocel:type"] != repo_type].copy()
    new_relations = ocel.relations.loc[ocel.relations["ocel:type"] != repo_type].copy()

    # Eventi orfani
    new_events = ocel.events.copy()
    if drop_orphan_events and "ocel:eid" in new_events.columns and "ocel:eid" in new_relations.columns:
        surviving_eids = set(new_relations["ocel:eid"].unique())
        new_events = new_events.loc[new_events["ocel:eid"].isin(surviving_eids)].copy()

    # O2O: togli tutte le relazioni che coinvolgono repo
    new_o2o = None
    if hasattr(ocel, "o2o") and ocel.o2o is not None:
        new_o2o = ocel.o2o.copy()
        if {"ocel:oid", "ocel:oid_2"}.issubset(new_o2o.columns):
            new_o2o = new_o2o.loc[
                (~new_o2o["ocel:oid"].isin(repo_ids)) &
                (~new_o2o["ocel:oid_2"].isin(repo_ids))
            ].copy()

    cleaned = OCEL(
        events=new_events,
        objects=new_objects,
        relations=new_relations,
        globals=ocel.globals,
        parameters=ocel.parameters,
    )

    if new_o2o is not None:
        cleaned.o2o = new_o2o

    # Se esiste e2e, lo lasciamo com'è solo se non referenzia oggetti.
    if hasattr(ocel, "e2e"):
        try:
            cleaned.e2e = ocel.e2e.copy()
        except Exception:
            pass

    return cleaned


def save_hierarchy_json(
    mapping: Dict[str, str],
    out_path: str,
    resource_type: str = RESOURCE_TYPE,
    repo_type: str = REPO_TYPE,
    parent_attr: str = PARENT_REPO_ATTR,
) -> None:
    """
    Salva un JSON semplice con la gerarchia resource -> repo.
    """
    payload = {
        "_doc": {
            "description": "Gerarchia derivata dagli oggetti case:repo rimossi dal log",
            "resource_type": resource_type,
            "parent_type": repo_type,
            "object_attribute_used_in_cleaned_ocel": parent_attr,
        },
        resource_type: {
            "level_name": "repo",
            "parent_type": repo_type,
            "attribute_name": parent_attr,
            "mapping": mapping,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def transform_ocel_remove_repo_and_add_resource_hierarchy(
    in_ocel_path: str,
    out_ocel_path: str,
    out_hierarchy_json: str,
) -> None:
    ocel = load_ocel(in_ocel_path)

    mapping, freq, ambiguous = infer_resource_repo_mapping(ocel)

    print(f"[INFO] Resource con parent repo trovato: {len(mapping)}")

    if not ambiguous.empty:
        print("\n[WARNING] Alcune resource compaiono con più repo.")
        print("Userò il repo più frequente per ciascuna resource.")
        print(ambiguous.head(20))

        print("\n[DEBUG] Prime associazioni ambigue:")
        amb_ids = set(ambiguous.index.tolist()[:10])
        print(freq[freq["resource_id"].isin(amb_ids)].sort_values(["resource_id", "count"], ascending=[True, False]))

    missing_parent = attach_parent_repo_to_resources(ocel, mapping)
    if missing_parent:
        print(f"\n[WARNING] Resource senza parent repo trovato: {len(missing_parent)}")
        print(missing_parent[:20])

    cleaned = remove_repo_objects_from_ocel(ocel, repo_type=REPO_TYPE, drop_orphan_events=True)

    save_ocel(cleaned, out_ocel_path)
    save_hierarchy_json(mapping, out_hierarchy_json)

    print("\n=== FATTO ===")
    print(f"OCEL pulito salvato in: {out_ocel_path}")
    print(f"Gerarchia salvata in:   {out_hierarchy_json}")
    print(f"Oggetti rimasti:        {cleaned.objects['ocel:type'].value_counts().to_dict()}")


if __name__ == "__main__":
    in_ocel = "github_pm4py.jsonocel"
    out_ocel = "github_pm4py-sub.jsonocel"
    out_hierarchy = "hierarchy_all.json"

    transform_ocel_remove_repo_and_add_resource_hierarchy(
        in_ocel_path=in_ocel,
        out_ocel_path=out_ocel,
        out_hierarchy_json=out_hierarchy,
    )