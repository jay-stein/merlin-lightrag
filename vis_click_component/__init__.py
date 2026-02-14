import os
import streamlit.components.v1 as components

_COMPONENT = components.declare_component(
    "vis_click",
    path=os.path.join(os.path.dirname(__file__), "frontend"),
)

def vis_click(nodes, edges, height=650, options=None, key=None):
    """
    nodes: list[dict] like {"id": "...", "label": "...", "title": "...", "color": "..."}
    edges: list[dict] like {"id": "...", "from": "...", "to": "...", "label": "...", "arrows": "to"}
    returns: dict like {"selected_node": "...", "selected_edge": "..."} or None
    """
    return _COMPONENT(
        nodes=nodes,
        edges=edges,
        height=height,
        options=options or {},
        key=key,
        default=None,
    )