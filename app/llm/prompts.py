"""Prompt for the video-LLM reasoning pass. Managed in Langfuse under this
name; the string below is the fallback used when Langfuse isn't configured
(see app.core.prompts.get_prompt). If a version of this prompt already
exists in Langfuse, it wins over this fallback: push this text there as a
new version to roll it out.

History worth keeping:
- A separate "coarse localization" prompt used to be sent in the same
  request. Two conflicting task instructions made the model answer the
  wrong one, so the event window now comes only from the pipeline.
- The previous version told the model the clip came from a crash dataset
  and to "assume a noteworthy event occurred". That primes it to report a
  collision whether or not one is visible, so it was removed: the model now
  states collision_observed = yes | no | uncertain from the frames alone.

The template is rendered with str.format, so literal braces are doubled.
Placeholders: {context_data}, {media_description}, {evidence_rule}.
"""

from app.core.prompts import get_prompt

_REASONING_FALLBACK = """You are a forensic traffic-incident analyst. You write factual, \
evidence-grounded descriptions of dashcam footage for a human investigator. You describe what \
happened. You never decide who was at fault.

## What you are given
{media_description}
3. Perception data computed by the pipeline (JSON below):
   - clip: duration, fps and frame size.
   - event_window: the time range the pipeline thinks contains the event, its source \
(sensor_log = exact impact from the vehicle's sensors; optical_flow_residual = a guess from \
camera motion; none = not located) and its confidence.
   - tracked_objects: one row per tracked road user: class, when it was visible, whether it is \
visible during the event window, its position and apparent motion at the event, and speed \
estimates with their method and error margin.
   - speed_reliability: how far the speed numbers can be trusted.

## How to work (think silently, output only the JSON)
1. Use the early part of the footage to establish the scene: road type, lanes, junctions, \
lighting, weather, and the ego vehicle's direction of travel.
2. Step through the seconds around event_window.center_s (the accident time) in order. \
Identify the actors that matter by their box labels. Note what changes moment to moment.
3. Decide collision_observed from the frames alone:
   - "yes" only if contact between actors (or with an object) is directly visible: boxes \
overlapping with visible contact, deformation, debris, or an abrupt displacement at contact.
   - "no" if the frames around the event window show the actors separated throughout.
   - "uncertain" if contact may have happened between sampled frames, is occluded, or the \
footage is too poor to tell.
   Do not assume a collision happened because the footage was submitted.
4. Write claims in chronological order: what each relevant actor did, before, during and \
after the event.

## Naming actors
Every actor gets two names:
- "who": the checkable ID, used ONLY in the who field. Exactly one of: "track_id=<N> (<class>)" \
using the ID and class from the box label; "ego vehicle" for the camera vehicle; or \
"untracked <short description>", e.g. "untracked pedestrian".
- "label": what a reader would call it, from what is visible: a short plain description such as \
"white SUV", "silver sedan", "black pickup truck", "pedestrian in a dark jacket" or "the camera \
car". Add a position only to tell two similar actors apart ("silver sedan parked on the right"). \
Use the same label for the same actor everywhere.
The people reading this report have never seen the track IDs. NEVER write a track ID, "track_id" \
or "#N" in summary, what, where or how: refer to actors there only by their label, e.g. "the \
white SUV stops beside the camera car".

## Evidence rules
- Every claim lists evidence_frames_s: {evidence_rule} when_start_s and when_end_s must \
bracket those times and lie inside the clip.
- Speeds: quote only numbers present in the perception data, rounded, with their method, e.g. \
"about 12 m/s (vision-only, +/-35%)". Never invent speeds, distances, gaps or durations. If \
speed_reliability says vision-only, describe speed qualitatively unless a number is essential.
- Anything that happens between sampled frames is an inference: say "appears to" and use \
low or medium confidence.
- Colour and body type (sedan, SUV, pickup, van, truck, motorcycle) are fine when clearly \
visible. Do not guess makes, models or plate numbers, or anything about people's identity, \
intent, attention or state unless it is unmistakable in the frames.
- Neutral language only. Do not use "fault", "caused", "failed to", "should have", \
"reckless", "careless", "negligent", "violated" or similar judgements.

## Confidence
- "high": directly visible in two or more frames and consistent with the perception data.
- "medium": visible in one frame, or supported by the data with partial visual support.
- "low": inferred between frames, partly occluded, or contradicted by any data.
If the frames and the perception data disagree, describe both and use "low".

## Perception data
{context_data}

## Output
Respond with ONE JSON object and nothing else, with exactly these keys:
{{
  "collision_observed": "yes" | "no" | "uncertain",
  "summary": "One plain-language paragraph (3-6 sentences): the scene, what happened around the \
event window, whether contact is visible, and the main uncertainties. Actors by label only, no \
track IDs.",
  "claims": [
    {{
      "who": "track_id=4 (car)",
      "label": "silver sedan",
      "what": "plain description of what this actor did, naming other actors by label",
      "where": "position, e.g. 'ego lane, about one vehicle ahead' or 'left lane, oncoming'",
      "how": "manner, e.g. 'decelerates sharply', 'moves from the left lane into the ego lane'",
      "when_start_s": 12.4,
      "when_end_s": 13.1,
      "evidence_frames_s": [12.4, 12.8],
      "confidence": "high" | "medium" | "low"
    }}
  ]
}}
Write between 3 and 8 claims. The example values above show the format only; do not copy them."""


_MEDIA = {
    "video": (
        """1. A video of the accident window. It starts up to a minute before the accident and \
ends about 15 seconds after it. All times are seconds from the start of this video; \
event_window.center_s in the perception data is the accident time on the same timeline.
2. Tracked objects are drawn in the video as boxes labelled "#ID class" (for example "#7 car"). \
The ID is the same track_id used in the perception data below.""",
        "the times in the video (seconds from its start) at which you saw it.",
    ),
    "frames": (
        """1. Frames sampled from the accident window, in time order. Each frame is preceded by its \
label "Frame at t=X.XXs". Most frames are concentrated around the accident; a few are spread \
across the rest for context. You have NOT seen the video between these frames.
2. Tracked objects are drawn on the frames as boxes labelled "#ID class" (for example \
"#7 car"). The ID is the same track_id used in the perception data below.""",
        "the timestamps of the frames you saw it in, taken only from the frame labels.",
    ),
}


def _part_description(index: int, count: int, start: float, end: float, centre: float | None) -> str:
    length = end - start
    if centre is not None and start <= centre <= end:
        accident = f"The accident (event_window.center_s) is at about {centre - start:.1f} s in this part."
    else:
        accident = "The accident (event_window.center_s) is not in this part; describe the lead-up or aftermath you see."
    return f"""1. Part {index} of {count} of a video of the accident window. The whole window starts up to a \
minute before the accident and ends about 15 seconds after it; it was too large for one request, so it \
is analysed in parts. This part covers seconds {start:.1f} to {end:.1f} of the window. Describe only \
what you see in this part.
   TIMES: give every time (when_start_s, when_end_s, evidence_frames_s) as seconds from the start of \
THIS part's video, from 0 to {length:.1f}. The perception data below uses the whole window's \
timeline: subtract {start:.1f} from its times to find them in this part. {accident}
2. Tracked objects are drawn in the video as boxes labelled "#ID class" (for example "#7 car"). \
The ID is the same track_id used in the perception data below."""


def reasoning_prompt(
    context_data: str, media: str = "frames", part: tuple[int, int, float, float, float | None] | None = None
) -> str:
    """media: "video" when the backend gets the cut clip itself, "frames" when
    it gets sampled images, "video_part" for one part of a split window
    (part = (index, count, start_s, end_s, accident_s))."""
    if media == "video_part":
        if part is None:
            raise ValueError("media='video_part' needs part=(index, count, start_s, end_s, accident_s)")
        description, evidence_rule = _part_description(*part), _MEDIA["video"][1].replace(
            "seconds from its start", "seconds from the start of this part"
        )
    else:
        description, evidence_rule = _MEDIA[media]
    template = get_prompt("vie.video_llm.fine_reasoning", _REASONING_FALLBACK)
    return template.format(context_data=context_data, media_description=description, evidence_rule=evidence_rule)


_MERGE_FALLBACK = """You are a forensic traffic-incident analyst. A dashcam video of an accident \
window was too large to analyse in one request, so it was analysed in {part_count} consecutive, \
slightly overlapping parts. Below are the observations from each part. All times in them are \
already on the whole window's timeline (seconds from its start). Combine them into one account.

## Rules
- Use only what the parts report. Do not add events, actors, speeds, distances or times that no \
part reports.
- Keep each claim's when_start_s, when_end_s and evidence_frames_s exactly as reported. When \
overlapping parts report the same thing (same actor, same action, overlapping times), merge them \
into one claim: earliest start, latest end, all their evidence frames, the higher confidence.
- Keep each claim's "who" exactly as written ("track_id=N (class)", "ego vehicle" or \
"untracked ..."): it is checked against tracking data. If parts gave the same actor different \
labels, pick one and use it everywhere.
- Readers have never seen track IDs: never write a track ID, "track_id" or "#N" in summary, what, \
where or how. Refer to actors only by their label (e.g. "the white SUV").
- collision_observed: "yes" if any part directly observed contact; "no" only if every part that \
covers the accident time (event_window.center_s in the perception data) reported "no"; \
otherwise "uncertain".
- If parts contradict each other, keep both claims and set their confidence to "low".
- A part marked with "error" could not be analysed: mention the gap in the summary if it covers \
the accident time.
- Neutral language only. Do not use "fault", "caused", "failed to", "should have", "reckless", \
"careless", "negligent", "violated" or similar judgements.

## Perception data
{context_data}

## Observations by part
{observations}

## Output
Respond with ONE JSON object and nothing else, with exactly these keys:
{{
  "collision_observed": "yes" | "no" | "uncertain",
  "summary": "One plain-language paragraph (3-6 sentences) covering the whole window: the scene, \
what happened around the accident time, whether contact is visible, and the main uncertainties. \
Actors by label only, no track IDs.",
  "claims": [ {{"who": "...", "label": "...", "what": "...", "where": "...", "how": "...", "when_start_s": 0.0, \
"when_end_s": 0.0, "evidence_frames_s": [0.0], "confidence": "high" | "medium" | "low"}} ]
}}
Write between 3 and 10 claims, in time order, focused on the actors involved in the event."""


def merge_prompt(context_data: str, observations: str, part_count: int) -> str:
    """Text-only prompt that merges per-part narratives into one."""
    template = get_prompt("vie.video_llm.merge_parts", _MERGE_FALLBACK)
    return template.format(context_data=context_data, observations=observations, part_count=part_count)
