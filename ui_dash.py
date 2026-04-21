"""
ui_dash.py  –  OCEL Behavior Explorer  (Dash UI layer)
=======================================================
Run:
    python ui_dash.py [port]      (default: 8050)

Tabs
----
⬡  Lattice      – Hasse diagram of level configurations. Sliders highlight and
                   DRIVE the iso-class panel + executions table live.
◈  Behavior     – Full behavior graph for a selected iso-class, with λ_obj
                   labels, merge statistics, and attribute distributions.
⊞  Executions   – ROLAP fact table: one row per process execution, colored
                   by iso-class. Updates when a config is selected.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import dash
import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
from dash import (
    Input, Output, State, callback_context, dash_table,
    dcc, html, no_update,
)

from core import BehaviorGraph
from service import (
    AnalysisResult, analyze_ocel,
    compute_attribute_stats, compute_execution_merge_stats,
)

cyto.load_extra_layouts()


# ══════════════════════════════════════════════════════════════════════════════
# §1  Colour palette
# ══════════════════════════════════════════════════════════════════════════════

_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
    "#1F78B4", "#33A02C", "#E31A1C", "#FF7F00", "#6A3D9A",
    "#A65628", "#F781BF", "#66C2A5", "#FC8D62", "#8DA0CB",
]


def _color(idx: int) -> str:
    return _PALETTE[idx % len(_PALETTE)]


def _lerp_color(t: float) -> str:
    r = int(0xF2 + (0x4E - 0xF2) * t)
    g = int(0x8E + (0x79 - 0x8E) * t)
    b = int(0x2B + (0xA7 - 0x2B) * t)
    return f"#{r:02X}{g:02X}{b:02X}"


def _hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ══════════════════════════════════════════════════════════════════════════════
# §2  Cytoscape element builders
# ══════════════════════════════════════════════════════════════════════════════

def _cfg_id(cfg) -> str:
    """Node id safe per i selettori Cytoscape (niente parentesi/spazi)."""
    return "cfg_" + "_".join(str(int(v)) for v in cfg)


def build_lattice_elements(
        pyramid: Dict,
        types: List[str],
        highlight_cfg: Optional[Tuple] = None,
        level_names: Optional[Dict[str, List[str]]] = None,
        behavior_names: Optional[Dict[int, str]] = None,
        global_ids: Optional[Dict] = None,
        hierarchies: Optional[Dict] = None,
) -> List[Dict]:
    """
    Hasse diagram of level configurations.

    Con `hierarchies` fornito, i livelli non formano più una catena
    0 → 1 → 2 → … → k per ogni tipo, ma un diamante:
      • 0 = id (bottom)
      • 1..k-1 = atomi paralleli (incomparabili)
      • k = type (top)
    Le altezze e gli archi di copertura derivano da
    ``ObjectTypeHierarchy.height`` e ``ObjectTypeHierarchy.covers``.
    Se ``hierarchies`` è None, si usa il comportamento a catena
    (retrocompatibilità).
    """
    # ── altezze verticali nel lattice prodotto ────────────────────────────
    if hierarchies is not None:
        def _height(cfg: Tuple) -> int:
            return sum(
                hierarchies[tau].height(cfg[i])
                for i, tau in enumerate(types)
            )
    else:
        def _height(cfg: Tuple) -> int:
            return sum(cfg)

    cfg_to_total = {cfg: _height(cfg) for cfg in pyramid}
    max_total = max(cfg_to_total.values(), default=0)

    all_n = [d["n_classes"] for d in pyramid.values()]
    mn, mx = min(all_n, default=1), max(all_n, default=1)
    rng = mx - mn if mx > mn else 1

    type_colors = {t: _color(i + 5) for i, t in enumerate(types)}

    by_level: Dict[int, List[Tuple]] = defaultdict(list)
    for cfg in sorted(pyramid.keys()):
        by_level[cfg_to_total[cfg]].append(cfg)

    elements: List[Dict] = []

    for total, cfgs in sorted(by_level.items()):
        n = len(cfgs)
        for i, cfg in enumerate(cfgs):
            data  = pyramid[cfg]
            n_cls = data["n_classes"]
            t_val = (n_cls - mn) / rng

            is_hl = highlight_cfg is not None and tuple(highlight_cfg) == cfg

            short = " ".join(
                f"{tau[0].upper()}{cfg[j]}"
                for j, tau in enumerate(types)
            )

            if level_names:
                cfg_str = " · ".join(
                    f"{tau}={level_names[tau][cfg[j]]}"
                    for j, tau in enumerate(types)
                )
            else:
                cfg_str = " · ".join(
                    f"{tau}={cfg[j]}"
                    for j, tau in enumerate(types)
                )

            x = (i + 0.5) / n * 820 + 40
            y = (max_total - total) * 140 + 70

            elements.append({
                "data": {
                    "id":       _cfg_id(cfg),
                    "label":    f"{short}\n{n_cls} cls",
                    "cfg":      list(cfg),
                    "cfg_str":  cfg_str,
                    "n_classes": n_cls,
                    "color":    _lerp_color(t_val),
                    "border":   "#1a1a2e" if is_hl else "rgba(255,255,255,0.45)",
                    "bw":       4 if is_hl else 1,
                },
                "position": {"x": x, "y": y},
            })

    cfg_set    = set(pyramid.keys())
    seen_edges = set()

    # ── archi di copertura ────────────────────────────────────────────────
    # Per ogni cfg, per ogni tipo τ, consideriamo tutti i livelli che
    # "coprono" direttamente cfg[j] nel lattice del tipo τ.
    # Se hierarchies è assente usiamo il vecchio "+1" (catena).
    for cfg in pyramid:
        for j, tau in enumerate(types):
            if hierarchies is not None:
                next_levels = hierarchies[tau].covers(cfg[j])
            else:
                next_levels = [cfg[j] + 1]

            for nxt in next_levels:
                cfg2     = list(cfg)
                cfg2[j]  = nxt
                cfg2_t   = tuple(cfg2)

                if cfg2_t in cfg_set:
                    key = (_cfg_id(cfg), _cfg_id(cfg2_t))
                    if key not in seen_edges:
                        seen_edges.add(key)
                        elements.append({
                            "data": {
                                "source":     _cfg_id(cfg),
                                "target":     _cfg_id(cfg2_t),
                                "edge_color": type_colors.get(tau, "#adb5bd"),
                                "tau":        tau,
                            }
                        })

    return elements

def _compute_selector_metrics(level_names_by_type: Dict[str, List[str]]) -> Dict[str, float]:
    """
    Calcola una geometria condivisa per TUTTI i mini-lattice laterali.

    Il diametro dei nodi viene deciso guardando il box più 'costoso'
    (quello con più livelli/atomi), così tutti i cerchi restano uguali.
    """
    max_levels = max((len(v) for v in level_names_by_type.values()), default=1)
    max_atoms = max((max(len(v) - 2, 0) for v in level_names_by_type.values()), default=0)

    graph_w = 220  # larghezza logica comune del mini-lattice

    # Più atomi paralleli ci sono nel caso peggiore, più riduco il diametro.
    # Clamp per evitare cerchi troppo piccoli o troppo grossi.
    node_d = max(22, min(36, 34 - max(0, max_atoms - 1) * 3))

    # Se i livelli sono pochi, posso permettermi nodi un po' più grandi
    if max_levels <= 2:
        node_d = min(38, node_d + 2)

    node_r = node_d / 2
    atom_gap = max(node_d + 10, 38)
    line_w = max(2, round(node_d * 0.12))
    label_gap = node_r + 10
    label_w = max(78, int(node_d * 3.8))
    font_size = max(10, min(13, round(node_d * 0.38)))

    return {
        "graph_w": graph_w,
        "node_d": node_d,
        "node_r": node_r,
        "atom_gap": atom_gap,
        "line_w": line_w,
        "label_gap": label_gap,
        "label_w": label_w,
        "font_size": font_size,
        "left_x": 14,
        "mid_x": 50,
        "right_x": 86,
    }


def _pretty_level_label(label: str, max_chars_per_line: int = 16) -> str:
    """
    Spezza etichette lunghe su più righe, soprattutto quelle con underscore.
    """
    text = str(label)
    parts = text.split("_")

    if len(parts) == 1:
        if len(text) <= max_chars_per_line:
            return text
        # fallback semplice
        chunks = [text[i:i + max_chars_per_line] for i in range(0, len(text), max_chars_per_line)]
        return "\n".join(chunks)

    lines = []
    current = parts[0]

    for part in parts[1:]:
        candidate = f"{current}_{part}"
        if len(candidate) <= max_chars_per_line:
            current = candidate
        else:
            lines.append(current)
            current = part

    lines.append(current)
    return "\n".join(lines)


def _build_level_selector(
        tau: str,
        names: List[str],
        palette_idx: int,
        k_type: int,
        shared_metrics: Dict[str, float],
) -> Any:
    """
    Mini-lattice laterale con:
    - cerchi tutti uguali
    - scala condivisa tra tutti i tipi
    - altezza dinamica per il numero di atomi
    - etichette multilinea per evitare overlap
    """
    import math

    type_color = _color(palette_idx + 5)

    graph_w   = shared_metrics["graph_w"]
    node_d    = shared_metrics["node_d"]
    node_r    = shared_metrics["node_r"]
    atom_gap  = shared_metrics["atom_gap"]
    line_w    = shared_metrics["line_w"]
    label_gap = shared_metrics["label_gap"]
    label_w   = shared_metrics["label_w"]
    font_size = shared_metrics["font_size"]

    left_x  = shared_metrics["left_x"]
    mid_x   = shared_metrics["mid_x"]
    right_x = shared_metrics["right_x"]

    display_names = list(names)
    if display_names:
        display_names[0] = tau
        if len(display_names) > 1:
            display_names[-1] = f"{tau}_all"

    display_names = [_pretty_level_label(x) for x in display_names]
    n_levels = len(display_names)

    def _node(lev: int, label: str, x_pct: float, y_px: float):
        return html.Div(
            [
                html.Button(
                    "",
                    id={"type": "level-node", "index": f"{tau}::{lev}"},
                    className="level-node",
                    n_clicks=0,
                    type="button",
                    style={
                        "position": "absolute",
                        "left": f"{x_pct}%",
                        "top": f"{y_px}px",
                        "transform": "translate(-50%, -50%)",
                        "cursor": "pointer",
                        "width": f"{node_d}px",
                        "height": f"{node_d}px",
                        "padding": "0",
                        "borderRadius": "50%",
                        "border": "2px solid #d0d5dd",
                        "background": "#ffffff",
                        "transition": "all 0.15s ease",
                        "outline": "none",
                        "boxShadow": "0 1px 3px rgba(0,0,0,0.06)",
                        "zIndex": 3,
                        "boxSizing": "border-box",
                    },
                ),
                html.Div(
                    label,
                    style={
                        "position": "absolute",
                        "left": f"{x_pct}%",
                        "top": f"{y_px + label_gap}px",
                        "transform": "translateX(-50%)",
                        "width": f"{label_w}px",
                        "fontSize": f"{font_size}px",
                        "lineHeight": "1.05",
                        "fontWeight": 600,
                        "color": type_color,
                        "textAlign": "center",
                        "whiteSpace": "pre-line",
                        "overflowWrap": "anywhere",
                        "zIndex": 3,
                        "pointerEvents": "none",
                    },
                ),
            ]
        )

    def _line(x1_pct: float, y1: float, x2_pct: float, y2: float,
              color: str = "#c9ced6"):
        x1 = graph_w * x1_pct / 100.0
        x2 = graph_w * x2_pct / 100.0
        dx = x2 - x1
        dy = y2 - y1

        raw_length = math.sqrt(dx * dx + dy * dy)
        trimmed_length = max(0.0, raw_length - node_d + 2.0)

        angle = math.degrees(math.atan2(dy, dx))
        mx_pct = (x1_pct + x2_pct) / 2.0
        my = (y1 + y2) / 2.0
        length_pct = (trimmed_length / graph_w) * 100.0

        return html.Div(
            style={
                "position": "absolute",
                "left": f"{mx_pct}%",
                "top": f"{my}px",
                "width": f"{length_pct:.4f}%",
                "height": f"{line_w}px",
                "background": color,
                "transform": f"translate(-50%, -50%) rotate({angle}deg)",
                "transformOrigin": "center center",
                "borderRadius": "999px",
                "zIndex": 1,
                "opacity": 0.95,
            }
        )

    # ── layout geometrico ──────────────────────────────────────────────
    if n_levels <= 1:
        cy = node_r + 10
        positions = [(50, cy)]
        graph_h = cy + label_gap + 28

    elif n_levels == 2:
        cy = node_r + 10
        positions = [
            (24, cy),
            (76, cy),
        ]
        graph_h = cy + label_gap + 28

    elif n_levels == 3:
        cy = node_r + 10
        positions = [
            (16, cy),
            (50, cy),
            (84, cy),
        ]
        graph_h = cy + label_gap + 28

    else:
        n_atoms = n_levels - 2
        first_atom_y = node_r + 10
        atom_ys = [first_atom_y + i * atom_gap for i in range(n_atoms)]
        cy = (atom_ys[0] + atom_ys[-1]) / 2.0

        positions = [(left_x, cy)]
        positions += [(mid_x, y) for y in atom_ys]
        positions += [(right_x, cy)]

        graph_h = atom_ys[-1] + label_gap + 28

    # ── archi ──────────────────────────────────────────────────────────
    edges = []

    if n_levels == 2:
        (x1, y1), (x2, y2) = positions
        edges.append(_line(x1, y1, x2, y2))

    elif n_levels == 3:
        (x1, y1), (x2, y2), (x3, y3) = positions
        edges.extend([
            _line(x1, y1, x2, y2),
            _line(x2, y2, x3, y3),
        ])

    elif n_levels >= 4:
        id_x, id_y = positions[0]
        type_x, type_y = positions[-1]
        atom_positions = positions[1:-1]

        for ax, ay in atom_positions:
            edges.append(_line(id_x, id_y, ax, ay))
            edges.append(_line(ax, ay, type_x, type_y))

    nodes = [
        _node(lev, label, positions[lev][0], positions[lev][1])
        for lev, label in enumerate(display_names)
    ]

    graph = html.Div(
        edges + nodes,
        style={
            "position": "relative",
            "width": "100%",
            "maxWidth": f"{graph_w}px",
            "height": f"{graph_h}px",
            "margin": "0 auto",
            "overflow": "visible",
        },
    )

    return html.Div(
        [
            html.Div(
                tau,
                style={
                    "fontSize": "11px",
                    "color": type_color,
                    "fontWeight": 700,
                    "marginBottom": "8px",
                    "fontFamily": "monospace",
                    "letterSpacing": "-0.2px",
                },
            ),
            graph,
            dcc.Store(id={"type": "level-state", "index": tau}, data=0),
        ],
        className="mb-3",
        style={
            "padding": "6px 4px 10px 4px",
            "borderLeft": f"4px solid {type_color}",
            "borderRadius": "4px",
            "overflow": "visible",
            "minWidth": 0,
        },
    )

def beh_to_cytoscape(beh: BehaviorGraph) -> List[Dict]:
    """Convert BehaviorGraph → Cytoscape elements."""
    if not beh.abstract_nodes:
        return []

    elements: List[Dict] = []
    for n in beh.abstract_nodes:
        obj_parts  = sorted((str(u), c) for u, c in beh.node_objects[n])
        obj_str    = "  ".join(f"{u[:12]}:{c}" for u, c in obj_parts)
        full_label = f"{beh.node_activity[n]}\n{obj_str}" if obj_str else beh.node_activity[n]

        elements.append({"data": {
            "id":        str(n),
            "label":     full_label,
            "activity":  beh.node_activity[n],
            "obj_label": obj_str,
        }})

    for ae in beh.abstract_edges:
        s, t   = beh.edge_endpoints[ae]
        ks, kt = beh.edge_kappa[ae]
        elements.append({"data": {
            "source": str(s),
            "target": str(t),
            "label":  f"{str(beh.edge_label[ae])[:14]} ({ks},{kt})",
        }})

    return elements


# ══════════════════════════════════════════════════════════════════════════════
# §3  Cytoscape stylesheets
# ══════════════════════════════════════════════════════════════════════════════

LATTICE_SS = [
    {"selector": "node", "style": {
        "background-color":   "data(color)",
        "label":              "data(label)",
        "font-size":          "9px",
        "font-family":        "monospace",
        "font-weight":        "500",
        "text-wrap":          "wrap",
        "text-max-width":     "62px",
        "text-halign":        "center",
        "text-valign":        "center",
        "color":              "#fff",
        "text-outline-color": "rgba(0,0,0,0.35)",
        "text-outline-width": "1.5px",
        "width":  58, "height": 58,
        "border-width": "data(bw)",
        "border-color": "data(border)",
        "transition-property": "border-width border-color",
        "transition-duration": "0.15s",
    }},
    {"selector": "node:selected", "style": {
        "overlay-opacity": 0,
        "border-color": "#111827",
        "border-width": 4,
    }},
    {"selector": "edge", "style": {
        "line-color":          "data(edge_color)",
        "target-arrow-color":  "data(edge_color)",
        "target-arrow-shape":  "triangle",
        "curve-style":         "bezier",
        "width":               2,
        "opacity":             0.55,
        "label":               "data(tau)",
        "font-size":           "8px",
        "color":               "data(edge_color)",
        "text-outline-color":  "#fff",
        "text-outline-width":  "1.5px",
        "text-opacity":        0.75,
    }},
]

DETAIL_SS = [
    {"selector": "node", "style": {
        "label":              "data(label)",
        "background-color":   "#4E79A7",
        "color":              "#fff",
        "font-size":          "10px",
        "font-weight":        "500",
        "font-family":        "monospace",
        "text-wrap":          "wrap",
        "text-max-width":     "120px",
        "text-valign":        "center",
        "text-halign":        "center",
        "width":  108,
        "height": 62,
        "shape":  "roundrectangle",
        "text-outline-color": "rgba(0,0,0,0.2)",
        "text-outline-width": "0.5px",
    }},
    {"selector": "edge", "style": {
        "label":               "data(label)",
        "target-arrow-shape":  "triangle",
        "target-arrow-color":  "#6c757d",
        "line-color":          "#6c757d",
        "curve-style":         "bezier",
        "font-size":           "8px",
        "font-family":         "monospace",
        "text-wrap":           "wrap",
        "text-outline-color":  "#fff",
        "text-outline-width":  "2px",
        "color":               "#495057",
        "width":               1.5,
    }},
]


def _selected_lattice_stylesheet(cfg: Tuple) -> List[Dict]:
    node_id = _cfg_id(cfg)
    return LATTICE_SS + [{
        "selector": f'node[id = "{node_id}"]',
        "style": {
            "border-color": "#1a1a2e",
            "border-width": 4,
            "z-index": 10,
        },
    }]


def _group_indices(values: List[int]) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = defaultdict(list)
    for idx, value in enumerate(values):
        grouped[value].append(idx)
    return dict(grouped)


# ══════════════════════════════════════════════════════════════════════════════
# §4  ISO-class panel builder  (shared by slider + click callbacks)
# ══════════════════════════════════════════════════════════════════════════════

def _build_iso_panel(
        cfg: Tuple,
        cfg_str: str,
        pyramid: Dict,
        executions: List,
        gids: Dict,
        behavior_names: Dict[int, str],   # mantenuto per compatibilità
        config_names: Optional[Dict] = None,
) -> Any:
    data = pyramid[cfg]
    iso_ids = data["iso_ids"]
    behs = data["behaviors"]
    classes = sorted(set(iso_ids))
    idxs_by_lid = _group_indices(iso_ids)

    gamma = config_names.get(cfg, "γ?") if config_names else "γ?"

    cards: List = []
    for local_rank, lid in enumerate(classes, start=1):
        exec_indices = idxs_by_lid[lid]
        beh_idx = exec_indices[0]
        beh = behs[beh_idx]
        count = len(exec_indices)
        gid = gids.get((cfg, lid), lid)
        col = _color(gid)
        acts = sorted(set(beh.node_activity.values()))
        act_str = ", ".join(acts[:4]) + ("…" if len(acts) > 4 else "")

        n_events_list = [len(executions[i].events) for i in exec_indices]
        n_abs = len(beh.abstract_nodes)
        avg_ev = round(sum(n_events_list) / len(n_events_list), 1) if n_events_list else 0
        merge_pct = round((1 - n_abs / avg_ev) * 100, 0) if avg_ev > 0 else 0

        btn_index = f"{','.join(map(str, cfg))}__{lid}"

        local_name_html = html.Span(
            [
                "B",
                html.Sup(str(gamma)),
                html.Sub(str(local_rank)),
            ],
            style={
                "fontWeight": 700,
                "color": col,
                "fontSize": "13px",
                "marginRight": 6,
                "letterSpacing": "-0.3px",
                "fontFamily": "monospace",
            },
        )

        card = dbc.Card([
            html.Div(style={
                "height": "4px", "background": col, "borderRadius": "6px 6px 0 0",
            }),
            dbc.CardBody([
                html.Div([
                    local_name_html,
                    dbc.Badge(f"×{count}", color="secondary",
                              style={"fontSize": "10px", "verticalAlign": "middle"}),
                ], className="mb-1"),

                html.Div([
                    dbc.Badge(f"{n_abs}N", color="light", text_color="dark",
                              className="me-1", style={"fontSize": "9px"}),
                    dbc.Badge(f"{len(beh.abstract_edges)}E", color="light",
                              text_color="dark", className="me-1", style={"fontSize": "9px"}),
                ], className="mb-1"),

                html.Div([
                    html.Small(
                        f"merge {merge_pct:.0f}%",
                        style={"fontSize": "9px", "color": "#6c757d", "display": "block"},
                    ),
                    html.Div(
                        html.Div(style={
                            "height": "4px",
                            "width": f"{min(merge_pct, 100)}%",
                            "background": col,
                            "borderRadius": "2px",
                            "transition": "width 0.4s",
                        }),
                        style={"background": "#e9ecef", "borderRadius": "2px",
                               "height": "4px", "marginBottom": "4px"},
                    ),
                ]),

                html.Small(act_str, className="text-muted d-block",
                           style={"fontSize": "10px", "lineHeight": "1.3",
                                  "marginBottom": "6px"}),

                html.Small(
                    "Execs: " + ", ".join(str(i) for i in exec_indices[:8])
                    + (f" +{count - 8}" if count > 8 else ""),
                    style={"fontSize": "9px", "color": "#868e96",
                           "fontFamily": "monospace", "display": "block",
                           "marginBottom": "6px"},
                ),

                dbc.Button("Detail →",
                           id={"type": "iso-btn", "index": btn_index},
                           color="link", size="sm", className="p-0",
                           style={"fontSize": "11px", "color": col}),
            ], style={"padding": "8px 10px"}),
        ], style={
            "border":       f"1px solid {col}40",
            "borderTop":    "none",
            "borderRadius": "6px",
            "minWidth":     "160px",
            "maxWidth":     "200px",
            "boxShadow":    "0 1px 4px rgba(0,0,0,0.06)",
        })
        cards.append(card)

    return html.Div([
        html.Div([
            html.Small("ISO-CLASSES AT",
                       className="text-muted fw-bold text-uppercase",
                       style={"fontSize": "9px", "letterSpacing": "0.8px"}),
            html.Span(f"  configurazione {gamma}:  {cfg_str}",
                      style={"fontSize": "11px", "fontFamily": "monospace",
                             "color": "#495057"}),
        ], className="mb-2"),
        html.Div(cards, style={
            "display": "flex", "flexWrap": "wrap", "gap": "10px",
        }),
    ], style={"borderTop": "1px solid #dee2e6", "paddingTop": "12px"})


# ══════════════════════════════════════════════════════════════════════════════
# §5  Executions table
# ══════════════════════════════════════════════════════════════════════════════
def _sub_digits(x: int) -> str:
    return str(x).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


_EXEC_TABLE_COLUMNS = [
    {"name": "#",           "id": "idx",        "type": "numeric"},
    {"name": "Class",       "id": "iso_local",  "type": "numeric"},
    {"name": "G.Class",     "id": "iso_global", "type": "numeric"},
    {"name": "Behavior",    "id": "behavior",   "type": "text"},
    {"name": "Objects",     "id": "n_objects",  "type": "numeric"},
    {"name": "Events",      "id": "n_events",   "type": "numeric"},
    {"name": "Edges (D_X)", "id": "n_edges",    "type": "numeric"},
    {"name": "Activities",  "id": "activities", "type": "text"},
]


def _build_exec_rows(
        executions: List,
        iso_ids: List[int],
        global_ids: Dict[Tuple, int],
        cfg: Tuple,
        behavior_names: Dict[int, str],
        config_names: Optional[Dict] = None,
) -> List[Dict]:
    gamma = config_names.get(cfg, "γ?") if config_names else "γ?"
    sorted_lids = sorted(set(iso_ids))
    local_rank = {lid: i for i, lid in enumerate(sorted_lids, start=1)}

    rows = []
    for idx, (ex, lid) in enumerate(zip(executions, iso_ids)):
        gid = global_ids.get((cfg, lid), lid)
        local_name = f"B{gamma}{_sub_digits(local_rank[lid])}"
        acts = sorted({info["activity"] for info in ex.event_info.values()})
        rows.append({
            "idx":        idx,
            "iso_local":  lid,
            "iso_global": gid,
            "behavior":   local_name,
            "n_objects":  len(ex.objects),
            "n_events":   len(ex.events),
            "n_edges":    len(ex.edges),
            "activities": ", ".join(acts[:6]) + ("…" if len(acts) > 6 else ""),
        })
    return rows


def _build_exec_style_conditional(iso_ids: List[int]) -> List[Dict]:
    return [
        {
            "if":              {"filter_query": f"{{iso_local}} = {lid}"},
            "backgroundColor": _color(lid) + "18",
            "borderLeft":      f"3px solid {_color(lid)}",
        }
        for lid in sorted(set(iso_ids))
    ]


def _make_exec_table() -> dash_table.DataTable:
    return dash_table.DataTable(
        id="exec-table",
        data=[],
        columns=_EXEC_TABLE_COLUMNS,
        sort_action="native",
        filter_action="native",
        page_action="native",
        page_size=25,
        style_table={"overflowX": "auto", "fontSize": "12px"},
        style_cell={
            "fontSize": "12px",
            "padding":  "5px 10px",
            "fontFamily": "monospace",
            "whiteSpace": "nowrap",
        },
        style_header={
            "fontWeight":    "600",
            "background":    "#f1f3f5",
            "borderBottom":  "2px solid #dee2e6",
            "fontSize":      "11px",
            "textTransform": "uppercase",
            "letterSpacing": "0.5px",
        },
        style_data_conditional=[],
    )


# ══════════════════════════════════════════════════════════════════════════════
# §6  Behavior detail: merge stats + attribute panel
# ══════════════════════════════════════════════════════════════════════════════

def _build_merge_table(rows: List[Dict]) -> Any:
    """Compact DataTable showing per-execution merge statistics."""
    if not rows:
        return html.P("No executions.", className="text-muted small")

    return dash_table.DataTable(
        data=rows,
        columns=[
            {"name": "Exec #",    "id": "exec_idx",    "type": "numeric"},
            {"name": "Events",    "id": "n_events",    "type": "numeric"},
            {"name": "Abs.Nodes", "id": "n_abstract",  "type": "numeric"},
            {"name": "Merge ratio","id": "merge_ratio","type": "numeric"},
            {"name": "Objects",   "id": "n_objects",   "type": "numeric"},
            {"name": "Edges",     "id": "n_edges",     "type": "numeric"},
            {"name": "Abs.Edges", "id": "n_abs_edges", "type": "numeric"},
        ],
        sort_action="native",
        page_action="native",
        page_size=10,
        style_table={"overflowX": "auto", "fontSize": "11px"},
        style_cell={
            "fontSize": "11px",
            "padding":  "4px 8px",
            "fontFamily": "monospace",
        },
        style_header={
            "fontWeight":    "600",
            "background":    "#f8f9fa",
            "borderBottom":  "2px solid #dee2e6",
            "fontSize":      "10px",
            "textTransform": "uppercase",
        },
        style_data_conditional=[
            {
                "if":              {"filter_query": "{merge_ratio} >= 2"},
                "backgroundColor": "#fff3cd",
            },
            {
                "if":              {"filter_query": "{merge_ratio} = 1"},
                "backgroundColor": "#d1ecf1",
            },
        ],
    )


def _build_attr_panel(numeric: Dict, categorical: Dict) -> Any:
    """Compact attribute statistics panel."""
    if not numeric and not categorical:
        return html.P("No extra attributes found in events of this class.",
                      className="text-muted small")

    items = []

    for col, stats in numeric.items():
        bar_sections = []
        rng = stats["max"] - stats["min"]
        if rng > 0:
            q1_pct = (stats["q25"] - stats["min"]) / rng * 100
            iq_pct = (stats["q75"] - stats["q25"]) / rng * 100
        else:
            q1_pct, iq_pct = 0, 100

        items.append(html.Div([
            html.Div([
                html.Span(col, style={"fontWeight": 600, "fontSize": "11px"}),
                html.Span(f"  μ={stats['mean']}  σ={stats['std']}",
                          className="text-muted",
                          style={"fontSize": "10px", "marginLeft": 6}),
            ], className="d-flex justify-content-between align-items-center mb-1"),

            # Mini box-plot bar
            html.Div([
                html.Div(style={
                    "width": f"{q1_pct:.1f}%", "background": "transparent",
                    "display": "inline-block",
                }),
                html.Div(style={
                    "width": f"{iq_pct:.1f}%",
                    "background": "#4E79A7",
                    "height": "8px",
                    "borderRadius": "2px",
                    "display": "inline-block",
                }),
            ], style={
                "background": "#e9ecef", "borderRadius": "2px",
                "height": "8px", "marginBottom": "2px", "width": "100%",
                "overflow": "hidden",
            }),

            html.Small(
                f"min={stats['min']}  Q1={stats['q25']}  Q3={stats['q75']}  max={stats['max']}",
                style={"fontSize": "9px", "color": "#868e96", "fontFamily": "monospace"},
            ),
        ], className="mb-3"))

    for col, stats in categorical.items():
        total = sum(stats["counts"].values())
        top   = sorted(stats["counts"].items(), key=lambda x: -x[1])[:6]
        bars  = []
        for val, cnt in top:
            pct = cnt / total * 100
            bars.append(html.Div([
                html.Div([
                    html.Span(str(val)[:20],
                              style={"fontSize": "10px", "minWidth": "90px",
                                     "display": "inline-block"}),
                    html.Div(
                        html.Div(style={
                            "width": f"{pct:.1f}%",
                            "background": "#59A14F",
                            "height": "100%",
                            "borderRadius": "2px",
                        }),
                        style={"background": "#e9ecef", "borderRadius": "2px",
                               "height": "8px", "flex": 1,
                               "display": "inline-block", "width": "60%",
                               "marginLeft": "6px", "verticalAlign": "middle"},
                    ),
                    html.Span(f" {cnt} ({pct:.0f}%)",
                              style={"fontSize": "9px", "color": "#868e96",
                                     "marginLeft": "4px"}),
                ], style={"display": "flex", "alignItems": "center",
                          "marginBottom": "3px"}),
            ]))

        if stats["n_unique"] > 6:
            bars.append(html.Small(
                f"… +{stats['n_unique'] - 6} more values",
                className="text-muted", style={"fontSize": "9px"},
            ))

        items.append(html.Div([
            html.Span(col,
                      style={"fontWeight": 600, "fontSize": "11px",
                             "display": "block", "marginBottom": "4px"}),
            html.Small(f"{stats['n_unique']} unique values",
                       className="text-muted d-block mb-1",
                       style={"fontSize": "9px"}),
            *bars,
        ], className="mb-3"))

    return html.Div(items)


def _ensure_result_caches(result: AnalysisResult) -> None:
    if not hasattr(result, "iso_panel_cache"):
        result.iso_panel_cache = {}
    if not hasattr(result, "exec_rows_cache"):
        result.exec_rows_cache = {}
    if not hasattr(result, "exec_styles_cache"):
        result.exec_styles_cache = {}


# ══════════════════════════════════════════════════════════════════════════════
# §7  App layout
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# §7  App layout
# ══════════════════════════════════════════════════════════════════════════════

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="OCEL Behavior Explorer",
)

_CACHE: Dict[str, AnalysisResult] = {}


def hierarchies_k(result: AnalysisResult, tau: str) -> int:
    return result.hierarchies[tau].k


def _sidebar() -> dbc.Col:
    return dbc.Col([
        html.Div([
            html.Div(style={
                "width": 8, "height": 8, "borderRadius": "50%",
                "background": "#4E79A7", "display": "inline-block", "marginRight": 6,
            }),
            html.Span("OCEL Behavior Explorer",
                      style={"fontWeight": 700, "fontSize": "13px",
                             "letterSpacing": "-0.3px", "color": "#212529"}),
        ], className="mb-1"),
        html.P("Behavior analysis across abstraction levels",
               className="text-muted mb-3", style={"fontSize": "10px"}),

        html.Label("Log file", className="small fw-bold text-uppercase text-muted mb-1"),
        dbc.Input(
            id="ocel-path",
            placeholder="path/to/file.sqlite",
            size="sm",
            style={"fontFamily": "monospace", "fontSize": "11px"},
            className="mb-2",
        ),

        html.Label(
            [
                "Hierarchy JSON ",
                html.Span(
                    "(optional)",
                    className="text-muted fw-normal",
                    style={"textTransform": "none", "letterSpacing": "0"},
                ),
            ],
            className="small fw-bold text-uppercase text-muted mb-1",
        ),
        dbc.Input(
            id="hier-path",
            placeholder="path/to/hierarchy.json",
            size="sm",
            style={"fontFamily": "monospace", "fontSize": "11px"},
            className="mb-2",
        ),

        dbc.Row(
            [
                dbc.Col(
                    dbc.Button(
                        "Load",
                        id="load-btn",
                        color="primary",
                        size="sm",
                        className="w-100",
                        disabled=False,
                    ),
                    width=6,
                ),
                dbc.Col(
                    dbc.Button(
                        "Unload",
                        id="unload-btn",
                        color="outline-secondary",
                        size="sm",
                        className="w-100",
                        disabled=True,
                    ),
                    width=6,
                ),
            ],
            className="g-2 mb-2",
        ),

        html.Div(id="load-status", className="mb-2", style={"fontSize": "11px"}),

        html.Hr(className="my-2"),

        html.Label("Active configuration", className="small fw-bold text-uppercase text-muted mb-1"),
        html.P("Click on a level (id, atoms or type) for each object type.",
               className="text-muted", style={"fontSize": "10px"}),
        html.Div(id="sliders-div",
                 children=html.P("Load an OCEL first.",
                                 className="text-muted", style={"fontSize": "11px"})),

        html.Hr(className="my-2"),
        html.Div(id="stats-div"),

        html.Hr(className="my-2"),
        html.Label("Edge color = lifted type",
                   className="small text-muted mb-1 d-block"),
        html.Div(id="type-legend-div"),

    ], width=3, style={
        "background":  "#f8f9fa",
        "borderRight": "1px solid #dee2e6",
        "minHeight":   "100vh",
        "padding":     "1rem",
        "fontSize":    "12px",
        "overflowX":   "hidden",
    })


def _main_panel() -> dbc.Col:
    return dbc.Col([
        dbc.Tabs(id="main-tabs", active_tab="tab-lattice", children=[

            # ── ⬡ Lattice ─────────────────────────────────────────────────────
            dbc.Tab(label="Lattice", tab_id="tab-lattice", children=[
                dbc.Alert([
                    html.Strong("Color: "),
                    html.Span("orange = few iso-classes (abstract)  →  ",
                              style={"color": "#F28E2B", "fontWeight": 600}),
                    html.Span("blue = many iso-classes (concrete). ",
                              style={"color": "#4E79A7", "fontWeight": 600}),
                    "Use the ", html.Strong("selector"), " in the sidebar or ",
                    html.Strong("click a node"), " to select a configuration.",
                ], color="light", className="small py-2 mt-2 mb-2"),

                html.Div([
                    cyto.Cytoscape(
                        id="lattice-cyto",
                        elements=[],
                        layout={"name": "preset"},
                        style={
                            "width": "100%", "height": "420px",
                            "border": "1px solid #dee2e6", "borderRadius": "8px",
                            "background": "#fafafa",
                        },
                        stylesheet=LATTICE_SS,
                        userZoomingEnabled=True,
                        userPanningEnabled=True,
                        autounselectify=False,
                    ),
                    dbc.Button(
                        "⟳ Fit",
                        id="reset-zoom-btn",
                        size="sm",
                        color="light",
                        style={
                            "position": "absolute", "top": "10px", "right": "10px",
                            "fontSize": "11px", "padding": "2px 10px",
                            "border": "1px solid #dee2e6",
                            "boxShadow": "0 1px 3px rgba(0,0,0,0.1)",
                        },
                    ),
                ], style={"position": "relative"}),

                # ISO-class panel — driven by BOTH sliders and node clicks
                html.Div(id="iso-class-panel", className="mt-3"),
            ]),

            # ── ◈ Behavior ────────────────────────────────────────────────────
            dbc.Tab(label="Behavior", tab_id="tab-behavior", children=[
                html.Div(id="behavior-header", className="mt-2 mb-2"),
                dbc.Row([
                    dbc.Col([
                        cyto.Cytoscape(
                            id="detail-cyto",
                            elements=[],
                            layout={
                                "name":    "dagre",
                                "rankDir": "TB",
                                "nodeSep": 90,
                                "rankSep": 110,
                                "padding": 28,
                            },
                            style={
                                "width": "100%", "height": "480px",
                                "border": "1px solid #dee2e6", "borderRadius": "8px",
                                "background": "#fff",
                            },
                            stylesheet=DETAIL_SS,
                        ),
                    ], width=7),
                    dbc.Col([html.Div(id="behavior-info")], width=5),
                ]),

                # ── Merge + attribute stats ───────────────────────────────────
                html.Hr(className="my-3"),
                dbc.Row([
                    dbc.Col([
                        html.H6("Merge statistics",
                                className="text-uppercase text-muted fw-bold mb-2",
                                style={"fontSize": "10px", "letterSpacing": "0.6px"}),
                        html.P(
                            "Each row is one process execution in this iso-class. "
                            "Merge ratio = events / abstract nodes: "
                            "1 means no merge, >1 means events were folded together.",
                            className="text-muted", style={"fontSize": "10px"},
                        ),
                        html.Div(id="merge-table-div"),
                    ], width=6),
                    dbc.Col([
                        html.H6("Event attribute distributions",
                                className="text-uppercase text-muted fw-bold mb-2",
                                style={"fontSize": "10px", "letterSpacing": "0.6px"}),
                        html.P(
                            "Distributions computed over all events belonging "
                            "to executions in this iso-class.",
                            className="text-muted", style={"fontSize": "10px"},
                        ),
                        html.Div(id="attr-panel-div"),
                    ], width=6),
                ]),
            ]),

            # ── ⊞ Executions ──────────────────────────────────────────────────
            dbc.Tab(label="Executions", tab_id="tab-executions", children=[
                dbc.Alert([
                    "Fact table of all process executions. "
                    "The ", html.Strong("Behavior"), " column shows the named iso-class. "
                    "Sort by ", html.Code("Class"), " to group similar executions. "
                    "The table updates live with the sidebar selector.",
                ], color="light", className="small py-2 mt-2 mb-2"),
                html.Div(id="exec-config-label",
                         className="text-muted fst-italic mb-2",
                         style={"fontSize": "11px"}),
                html.Div(id="exec-table-div", children=[
                    html.Div(id="exec-table-status",
                             children=html.P("Load an OCEL to see executions.",
                                             className="text-muted small")),
                    _make_exec_table(),
                ]),
            ]),
        ]),
    ], width=9, style={"padding": "1rem"})

app.layout = dbc.Container([
    dbc.Row(dbc.Col(html.Div(style={
        "height": "3px",
        "background": "linear-gradient(90deg,#4E79A7,#76B7B2,#59A14F,#F28E2B,#E15759)",
    }))),
    dbc.Row([_sidebar(), _main_panel()]),
    dcc.Store(id="store-path"),
    dcc.Store(id="store-types"),
    dcc.Store(id="store-level-names"),
    dcc.Store(id="store-selected-cfg"),
    dcc.Store(id="store-selected-iso"),
    dcc.Store(id="store-config-names"),
], fluid=True, style={"padding": 0})


# ══════════════════════════════════════════════════════════════════════════════
# §8  Callbacks
# ══════════════════════════════════════════════════════════════════════════════

# 8.1  Load OCEL ──────────────────────────────────────────────────────────────

@app.callback(
    Output("load-status",       "children"),
    Output("sliders-div",       "children"),
    Output("stats-div",         "children"),
    Output("type-legend-div",   "children"),
    Output("lattice-cyto",      "elements"),
    Output("store-path",        "data"),
    Output("store-types",       "data"),
    Output("store-level-names", "data"),
    Output("exec-table-status", "children"),
    Output("exec-table",        "data"),
    Output("exec-table",        "style_data_conditional"),
    Output("store-config-names","data"),
    Output("lattice-cyto",      "stylesheet"),
    Output("store-selected-cfg","data"),
    Output("iso-class-panel",   "children"),
    Output("exec-config-label", "children"),
    Output("load-btn",          "disabled", allow_duplicate=True),
    Output("unload-btn",        "disabled", allow_duplicate=True),
    Input("load-btn", "n_clicks"),
    State("ocel-path", "value"),
    State("hier-path", "value"),
    prevent_initial_call=True,
)
def load_ocel(_, path: str, hier_path: str):
    noop = (no_update,) * 17

    if not path or not os.path.exists(path):
        return ("❌ File not found.",) + noop

    if hier_path and not os.path.exists(hier_path):
        return ("❌ Hierarchy JSON not found.",) + noop

    try:
        result = analyze_ocel(
            path,
            hierarchy_path=hier_path if hier_path else None,
        )
        unique_gids = sorted(set(result.global_ids.values()))
        result.behavior_names = {
            gid: f"B{i}"
            for i, gid in enumerate(unique_gids, start=1)
        }
        _ensure_result_caches(result)

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return (f"❌ {exc}",) + noop

    _CACHE[path] = result
    pyramid, types, execs, gids, lnames, bnames = (
        result.pyramid,
        result.types,
        result.executions,
        result.global_ids,
        result.level_names,
        result.behavior_names,
    )

    sorted_cfgs = sorted(pyramid.keys(), key=lambda c: (sum(c), list(c)))
    result.config_names = {c: f"γ{i}" for i, c in enumerate(sorted_cfgs)}

    selector_metrics = _compute_selector_metrics(lnames)

    sliders = []
    for i, tau in enumerate(types):
        names = lnames[tau]
        k = len(names) - 1
        sliders.append(_build_level_selector(tau, names, i, k, selector_metrics))

    cfg0 = tuple([0] * len(types))
    cfg_max = tuple([hierarchies_k(result, tau) for tau in types])

    stats = dbc.Table(html.Tbody([
        html.Tr([html.Td("Executions",     className="text-muted"), html.Td(html.Strong(len(execs)))]),
        html.Tr([html.Td("Object types",   className="text-muted"), html.Td(html.Strong(len(types)))]),
        html.Tr([html.Td("Configurations", className="text-muted"), html.Td(html.Strong(len(pyramid)))]),
        html.Tr([html.Td("Classes @ id",   className="text-muted"), html.Td(html.Strong(pyramid[cfg0]["n_classes"]))]),
        html.Tr([html.Td("Classes @ max",  className="text-muted"), html.Td(html.Strong(pyramid[cfg_max]["n_classes"]))]),
        html.Tr([html.Td("Global classes", className="text-muted"), html.Td(html.Strong(len(set(gids.values()))))]),
    ]), size="sm", borderless=True, className="small mb-0")

    legend = html.Div([
        html.Span([
            html.Span(style={
                "display": "inline-block", "width": 10, "height": 10,
                "borderRadius": "50%", "background": _color(i + 5),
                "marginRight": 4,
            }),
            html.Span(tau, style={"fontSize": "10px"}),
        ], style={"marginRight": 10})
        for i, tau in enumerate(types)
    ])

    lat_elements = build_lattice_elements(
        pyramid, types, level_names=lnames,
        behavior_names=bnames, global_ids=gids,
        hierarchies=result.hierarchies,
    )

    cfg0_str = " · ".join(
        f"{tau}={lnames.get(tau, ['?'] * (cfg0[i] + 1))[cfg0[i]]}"
        for i, tau in enumerate(types)
    )
    gamma0 = result.config_names.get(cfg0, "γ?")
    lat_stylesheet = _selected_lattice_stylesheet(cfg0)
    iso_panel = _build_iso_panel(
        cfg0, cfg0_str,
        pyramid, execs,
        gids, bnames,
        config_names=result.config_names,
    )
    exec_rows = _build_exec_rows(
        execs, pyramid[cfg0]["iso_ids"], gids, cfg0, bnames,
        config_names=result.config_names,
    )
    exec_styles = _build_exec_style_conditional(pyramid[cfg0]["iso_ids"])

    result.iso_panel_cache[cfg0] = iso_panel
    result.exec_rows_cache[cfg0] = exec_rows
    result.exec_styles_cache[cfg0] = exec_styles

    return (
        f"✓ {len(execs)} executions · {len(types)} types · {len(pyramid)} configs",
        sliders,
        stats,
        legend,
        lat_elements,
        path,
        json.dumps(types),
        json.dumps(lnames),
        None,
        exec_rows,
        exec_styles,
        json.dumps({str(list(k)): v for k, v in result.config_names.items()}),
        lat_stylesheet,
        list(cfg0),
        iso_panel,
        f"Configurazione {gamma0}: {cfg0_str}",
        True,
        False,
    )

# 8.2  Selettore laterale / click lattice → configurazione attiva ─────────────
@app.callback(
    Output("store-selected-cfg", "data"),
    Input({"type": "level-node", "index": dash.ALL}, "n_clicks"),
    Input("lattice-cyto", "tapNodeData"),
    State("store-selected-cfg", "data"),
    State("store-types", "data"),
    prevent_initial_call=True,
)
def set_selected_cfg(node_clicks_list, lattice_node_data, current_cfg, types_json):
    if not types_json:
        return no_update

    types = json.loads(types_json)
    if isinstance(current_cfg, list) and len(current_cfg) == len(types):
        cfg = [int(v or 0) for v in current_cfg]
    else:
        cfg = [0] * len(types)

    trig = callback_context.triggered_id
    if trig is None:
        return no_update

    if isinstance(trig, dict) and trig.get("type") == "level-node":
        idx_str = trig.get("index", "")
        if "::" not in idx_str:
            return no_update
        tau, lev_str = idx_str.rsplit("::", 1)
        if tau not in types:
            return no_update
        cfg[types.index(tau)] = int(lev_str)
        return cfg

    if trig == "lattice-cyto":
        if not lattice_node_data:
            return no_update
        node_cfg = lattice_node_data.get("cfg")
        if node_cfg is None or len(node_cfg) != len(types):
            return no_update
        return [int(v) for v in node_cfg]

    return no_update


# 8.2b  Evidenzia il livello selezionato nel mini-lattice laterale ───────────
@app.callback(
    Output({"type": "level-node", "index": dash.ALL}, "style"),
    Input("store-selected-cfg", "data"),
    State({"type": "level-node", "index": dash.ALL}, "id"),
    State({"type": "level-node", "index": dash.ALL}, "style"),
    State("store-types", "data"),
    prevent_initial_call=False,
)
def highlight_selected_node(selected_cfg, node_ids, cur_styles, types_json):
    if not node_ids or not cur_styles:
        return []

    types = json.loads(types_json) if types_json else []
    if isinstance(selected_cfg, list) and len(selected_cfg) == len(types):
        cfg = [int(v or 0) for v in selected_cfg]
    else:
        cfg = [0] * len(types)

    sel_by_tau = {tau: cfg[i] for i, tau in enumerate(types)}
    type_color = {tau: _color(i + 5) for i, tau in enumerate(types)}

    result = []
    for node_id, style in zip(node_ids, cur_styles):
        idx_str = node_id["index"]
        tau, lev_str = idx_str.rsplit("::", 1)
        lev = int(lev_str)
        selected = sel_by_tau.get(tau, 0) == lev
        new_style = dict(style or {})
        col = type_color.get(tau, "#4E79A7")
        if selected:
            new_style.update({
                "background":   col,
                "color":        "#fff",
                "borderColor":  col,
                "fontWeight":   600,
            })
        else:
            new_style.update({
                "background":   "#fff",
                "color":        "#212529",
                "borderColor":  "#dee2e6",
                "fontWeight":   400,
            })
        result.append(new_style)
    return result


# 8.3a  Configurazione attiva → focus leggero sul lattice ─────────────────────
@app.callback(
    Output("lattice-cyto", "stylesheet", allow_duplicate=True),
    Input("store-selected-cfg", "data"),
    prevent_initial_call=True,
)
def update_lattice_focus(selected_cfg):
    if not selected_cfg:
        return no_update
    cfg = tuple(int(v or 0) for v in selected_cfg)
    return _selected_lattice_stylesheet(cfg)


# 8.3b  Configurazione attiva → pannello ISO + tabella esecuzioni ─────────────
@app.callback(
    Output("iso-class-panel",   "children"),
    Output("exec-table-status", "children", allow_duplicate=True),
    Output("exec-table",        "data", allow_duplicate=True),
    Output("exec-table",        "style_data_conditional", allow_duplicate=True),
    Output("exec-config-label", "children", allow_duplicate=True),
    Input("store-selected-cfg", "data"),
    State("store-path",         "data"),
    State("store-types",        "data"),
    State("store-level-names",  "data"),
    prevent_initial_call=True,
)
def cfg_trigger_update(selected_cfg, path, types_json, level_names_json):
    if selected_cfg is None or not path or path not in _CACHE or not types_json:
        return no_update, no_update, no_update, no_update, no_update

    cached = _CACHE[path]
    _ensure_result_caches(cached)

    types = json.loads(types_json)
    lnames = json.loads(level_names_json) if level_names_json else {}

    if len(selected_cfg) != len(types):
        return no_update, no_update, no_update, no_update, no_update

    cfg = tuple(int(v or 0) for v in selected_cfg)
    cnames = cached.config_names if hasattr(cached, "config_names") else {}

    if cfg not in cached.pyramid:
        return no_update, no_update, no_update, no_update, no_update

    cfg_str = " · ".join(
        f"{tau}={lnames.get(tau, ['?'] * (v + 1))[v]}"
        for tau, v in zip(types, cfg)
    )
    gamma = cnames.get(cfg, "γ?")

    if cfg not in cached.iso_panel_cache:
        cached.iso_panel_cache[cfg] = _build_iso_panel(
            cfg, cfg_str,
            cached.pyramid, cached.executions,
            cached.global_ids, cached.behavior_names,
            config_names=cnames,
        )

    iso_ids = cached.pyramid[cfg]["iso_ids"]
    if cfg not in cached.exec_rows_cache:
        cached.exec_rows_cache[cfg] = _build_exec_rows(
            cached.executions, iso_ids,
            cached.global_ids, cfg, cached.behavior_names,
            config_names=cnames,
        )
    if cfg not in cached.exec_styles_cache:
        cached.exec_styles_cache[cfg] = _build_exec_style_conditional(iso_ids)

    return (
        cached.iso_panel_cache[cfg],
        None,
        cached.exec_rows_cache[cfg],
        cached.exec_styles_cache[cfg],
        f"Configurazione {gamma}: {cfg_str}",
    )


# 8.4  "Detail →" → store-selected-iso ───────────────────────────────────────

@app.callback(
    Output("store-selected-iso", "data"),
    Input({"type": "iso-btn", "index": dash.ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def track_iso_click(n_clicks_list):
    ctx = callback_context
    if not ctx.triggered or not any(n for n in n_clicks_list if n):
        return no_update
    triggered_id = ctx.triggered_id
    if triggered_id is None:
        return no_update

    index    = triggered_id["index"]
    cfg_part, lid_part = index.rsplit("__", 1)
    cfg_vals = tuple(map(int, cfg_part.split(",")))
    lid      = int(lid_part)
    return {"cfg": list(cfg_vals), "lid": lid}


# 8.5  store-selected-iso → full behavior tab ─────────────────────────────────

@app.callback(
    Output("detail-cyto",    "elements"),
    Output("behavior-header","children"),
    Output("behavior-info",  "children"),
    Output("merge-table-div","children"),
    Output("attr-panel-div", "children"),
    Output("main-tabs",      "active_tab"),
    Input("store-selected-iso", "data"),
    State("store-path",       "data"),
    State("store-types",      "data"),
    State("store-level-names","data"),
    prevent_initial_call=True,
)
def show_behavior(iso_data, path, types_json, level_names_json):
    noup = (no_update,) * 6
    if not iso_data or not path or path not in _CACHE:
        return noup

    cached  = _CACHE[path]
    pyramid = cached.pyramid
    gids    = cached.global_ids
    bnames  = cached.behavior_names
    types   = json.loads(types_json)

    cfg = tuple(iso_data["cfg"])
    lid = iso_data["lid"]

    if cfg not in pyramid:
        return noup

    data = pyramid[cfg]
    behs = data["behaviors"]
    iso_ids = data["iso_ids"]
    idxs_by_lid = _group_indices(iso_ids)
    exec_ids = idxs_by_lid.get(lid, [])
    if not exec_ids:
        return noup
    beh_idx = exec_ids[0]
    beh = behs[beh_idx]
    gid = gids.get((cfg, lid), lid)
    count = len(exec_ids)
    col     = _color(gid)
    bname   = bnames.get(gid, f"G{gid}")

    # ── Local behavior name inside the selected configuration ────────────────
    gamma = cached.config_names.get(cfg, "γ?")
    sorted_lids = sorted(set(iso_ids))
    local_rank = {l: i for i, l in enumerate(sorted_lids, start=1)}
    local_idx = local_rank[lid]

    local_name_html = html.Span(
        [
            "B",
            html.Sup(str(gamma)),
            html.Sub(str(local_idx)),
        ],
        style={
            "fontWeight": 700,
            "fontFamily": "monospace",
            "fontSize": "16px",
            "marginRight": "8px",
            "color": col,
            "verticalAlign": "middle",
        },
    )

    elements = beh_to_cytoscape(beh)
    if not elements:
        elements = [{"data": {"id": "empty", "label": "(empty behavior)"}}]

    level_names = json.loads(level_names_json) if level_names_json else {}
    cfg_str = " · ".join(
        f"{t}={level_names[t][v] if t in level_names else v}"
        for t, v in zip(types, cfg)
    )

    # ── Header ────────────────────────────────────────────────────────────────
    header = dbc.Alert([
        local_name_html,
        #html.Span(
        #    f" ({bname}, global class {gid})",
        #    className="text-muted small me-3",
        #    style={"verticalAlign": "middle"},
        #),
        dbc.Badge(
            f"{count} execution{'s' if count != 1 else ''}",
            color="primary",
            className="me-1",
        ),
        dbc.Badge(
            f"{len(beh.abstract_nodes)} abs.nodes",
            color="secondary",
            className="me-1",
        ),
        dbc.Badge(
            f"{len(beh.abstract_edges)} abs.edges",
            color="secondary",
        ),
        html.Br(),
        html.Small(
            cfg_str,
            className="text-muted",
            style={"fontFamily": "monospace"},
        ),
    ], color="light", className="py-2 mb-0 small")

    # ── Side info panel ───────────────────────────────────────────────────────
    activities = sorted(set(beh.node_activity.values()))
    obj_labels = sorted({str(u) for n in beh.abstract_nodes
                         for u, _ in beh.node_objects[n]})
    kappas     = sorted(set(f"({ks},{kt})" for ks, kt in beh.edge_kappa.values()))

    def _badges(items, color, limit=30):
        out = [dbc.Badge(x, color=color, className="me-1 mb-1",
                         style={"fontSize": "9px"}) for x in items[:limit]]
        if len(items) > limit:
            out.append(html.Small(f"+{len(items) - limit}", className="text-muted"))
        return html.Div(out, className="mb-2")

    info = dbc.Card(dbc.CardBody([
        html.Div(style={"height": "3px", "background": col,
                        "borderRadius": "4px", "marginBottom": "10px"}),

        dbc.Table(
            html.Tbody([
            html.Tr([html.Td("Abs. nodes",   className="text-muted"),
                     html.Td(html.Strong(len(beh.abstract_nodes)))]),
            html.Tr([html.Td("Abs. edges",   className="text-muted"),
                     html.Td(html.Strong(len(beh.abstract_edges)))]),
            html.Tr([html.Td("Activities",   className="text-muted"),
                     html.Td(html.Strong(len(activities)))]),
            html.Tr([html.Td("Obj. labels",  className="text-muted"),
                     html.Td(html.Strong(len(obj_labels)))]),
            html.Tr([html.Td("Executions",   className="text-muted"),
                     html.Td(html.Strong(count))]),
        ]), size="sm", borderless=True, className="small mb-2"),

        html.P("Activities", className="small text-uppercase text-muted fw-bold mb-1"),
        _badges(activities, "primary"),

        html.P("Object labels",
               className="small text-uppercase text-muted fw-bold mb-1"),
        _badges(obj_labels, "secondary"),

        html.P("Cardinalities",
               className="small text-uppercase text-muted fw-bold mb-1"),
        _badges(kappas, "info"),

        html.P("Execution indices",
               className="small text-uppercase text-muted fw-bold mb-1"),
        html.Small(
            ", ".join(str(i) for i in exec_ids[:60])
            + (f"  … ({count} total)" if count > 60 else ""),
            style={"fontFamily": "monospace", "wordBreak": "break-all",
                   "fontSize": "10px", "color": "#6c757d"},
        ),
    ]), className="small", style={"overflowY": "auto", "maxHeight": "480px"})

    # ── Merge table ───────────────────────────────────────────────────────────
    merge_rows = compute_execution_merge_stats(
        cached.executions, behs, iso_ids, lid
    )
    merge_table = _build_merge_table(merge_rows)

    # ── Attribute stats ───────────────────────────────────────────────────────
    all_eids: List[str] = []
    for i in exec_ids:
        all_eids.extend(cached.executions[i].event_info.keys())

    numeric, categorical = compute_attribute_stats(cached.events_df, all_eids)
    attr_panel = _build_attr_panel(numeric, categorical)

    return elements, header, info, merge_table, attr_panel, "tab-behavior"

# 8.6  Unload OCEL ────────────────────────────────────────────────────────────

@app.callback(
    Output("load-status",       "children", allow_duplicate=True),
    Output("sliders-div",       "children", allow_duplicate=True),
    Output("stats-div",         "children", allow_duplicate=True),
    Output("type-legend-div",   "children", allow_duplicate=True),
    Output("lattice-cyto",      "elements", allow_duplicate=True),
    Output("store-path",        "data", allow_duplicate=True),
    Output("store-types",       "data", allow_duplicate=True),
    Output("store-level-names", "data", allow_duplicate=True),
    Output("exec-table-status", "children", allow_duplicate=True),
    Output("exec-table",        "data", allow_duplicate=True),
    Output("exec-table",        "style_data_conditional", allow_duplicate=True),
    Output("store-config-names","data", allow_duplicate=True),
    Output("lattice-cyto",      "stylesheet", allow_duplicate=True),
    Output("store-selected-cfg","data", allow_duplicate=True),
    Output("iso-class-panel",   "children", allow_duplicate=True),
    Output("exec-config-label", "children", allow_duplicate=True),
    Output("load-btn",          "disabled", allow_duplicate=True),
    Output("unload-btn",        "disabled", allow_duplicate=True),
    Input("unload-btn", "n_clicks"),
    State("store-path", "data"),
    prevent_initial_call=True,
)
def unload_ocel(_, path):
    if path and path in _CACHE:
        del _CACHE[path]
    return (
        html.Span("OCEL scaricato.", style={"color": "#6c757d"}),
        html.P("Carica un OCEL per iniziare.",
               className="text-muted", style={"fontSize": "11px"}),
        None,
        None,
        [],
        None,
        None,
        None,
        html.P("Carica un OCEL per vedere le esecuzioni.",
               className="text-muted small"),
        [],
        [],
        None,
        LATTICE_SS,
        None,
        None,
        None,
        False,
        True,
    )


# 8.7  Fit lattice to viewport ────────────────────────────────────────────────
# 8.7  Fit lattice to viewport ────────────────────────────────────────────────
#
# Triggeriamo il fit rilanciando la `layout` preset con `fit: True`.
# Un campo `_trigger` cambia ad ogni click per forzare Dash a riemettere
# la prop anche se clicchiamo più volte di seguito.

@app.callback(
    Output("lattice-cyto", "layout"),
    Input("reset-zoom-btn", "n_clicks"),
    prevent_initial_call=True,
)
def fit_lattice(n_clicks):
    return {
        "name":    "preset",
        "fit":     True,
        "padding": 30,
        "animate": False,
        "_trigger": n_clicks,  # forza diff prop tra click consecutivi
    }


# ══════════════════════════════════════════════════════════════════════════════
# §9  Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8050
    print(f"\n  OCEL Behavior Explorer  →  http://localhost:{port}\n")
    app.run(debug=False, port=port)