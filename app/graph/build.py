from langgraph.graph import END, StateGraph

from app.graph.nodes import (
    claim_verification_node,
    detect_and_track_node,
    driver_state_node,
    event_detection_node,
    ingest_node,
    kinematics_node,
    quality_gate_node,
    report_generation_node,
    segment_node,
    video_llm_reasoning_node,
)
from app.graph.state import InvestigationState
from app.jobs.progress import recorded

# In the order they run. The clip is cut first: the quality gate, detection and
# the model only ever see the 75 s around the accident, never the whole upload.
STAGES = [
    ("ingest", ingest_node),
    ("event_detection", event_detection_node),
    ("segment", segment_node),
    ("quality_gate", quality_gate_node),
    ("detect_and_track", detect_and_track_node),
    ("kinematics", kinematics_node),
    ("video_llm_reasoning", video_llm_reasoning_node),
    ("claim_verification", claim_verification_node),
    ("driver_state", driver_state_node),
    ("report_generation", report_generation_node),
]


def build_graph():
    """Compiles the investigation StateGraph: a straight line through STAGES.

    persist_and_serve is implicit — every node already persists its own output
    to the DB/filesystem as it runs, rather than a final node writing
    everything at once. Each node's start and end is recorded on the job, which
    is what the progress shown to the uploader is made of.
    """
    graph = StateGraph(InvestigationState)
    for name, node in STAGES:
        graph.add_node(name, recorded(name, node))
    names = [name for name, _ in STAGES]
    graph.set_entry_point(names[0])
    for before, after in zip(names, names[1:]):
        graph.add_edge(before, after)
    graph.add_edge(names[-1], END)
    return graph.compile()


compiled_graph = build_graph()
