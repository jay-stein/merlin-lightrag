import { Streamlit } from "streamlit-component-lib"
import { DataSet } from "vis-data"
import { Network } from "vis-network"
import "vis-network/styles/vis-network.css"

let network = null

function safeObj(x) {
  return x && typeof x === "object" ? x : {}
}

function onRender(event) {
  const data = event.detail || {}
  const args = safeObj(data.args)

  const height = args.height != null ? args.height : 650
  const container = document.getElementById("graph")
  container.style.height = String(height) + "px"

  const nodesArr = Array.isArray(args.nodes) ? args.nodes : []
  const edgesArr = Array.isArray(args.edges) ? args.edges : []

  const nodes = new DataSet(nodesArr)
  const edges = new DataSet(edgesArr)

  const defaultOptions = {
    interaction: { hover: true, navigationButtons: true },
    physics: { enabled: true, stabilization: { iterations: 150 } },
    nodes: { shape: "dot", size: 12 },
    edges: { arrows: { to: { enabled: true } }, smooth: { type: "dynamic" } },
  }

  const options = Object.assign({}, defaultOptions, safeObj(args.options))

  if (!network) {
    network = new Network(container, { nodes, edges }, options)

    network.on("click", function (params) {
      const selNode = (params && params.nodes && params.nodes.length) ? params.nodes[0] : null
      const selEdge = (params && params.edges && params.edges.length) ? params.edges[0] : null
      Streamlit.setComponentValue({ selected_node: selNode, selected_edge: selEdge })
    })

    setTimeout(function () {
      try { network.fit({ animation: true }) } catch (e) {}
    }, 50)
  } else {
    network.setData({ nodes, edges })
    network.setOptions(options)
  }

  Streamlit.setFrameHeight(height)
}

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, onRender)
Streamlit.setComponentReady()