// Page copy, kept apart from layout so the facts about the pipeline live in
// one place. Limits here mirror app/core/config.py — update both together.

export const PIPELINE = [
  {
    title: 'Quality check',
    body: 'Each clip is scored for resolution and sharpness. Weak footage is undistorted, stabilised and upscaled before anything else runs.',
  },
  {
    title: 'Detection and tracking',
    body: 'Every vehicle, pedestrian and two-wheeler gets a persistent track ID that survives occlusion, so each one has a full trajectory.',
  },
  {
    title: 'Kinematics',
    body: 'With a sensor log, ego-motion from OBD, GPS and IMU is fused with vision. Without one, speed is vision-only and marked lower confidence.',
  },
  {
    title: 'Accident window',
    body: 'The impact spike in the sensor log, or the time you enter, marks the accident. The minute before it and 15 seconds after are cut out and analysed.',
  },
  {
    title: 'Narrative',
    body: 'Gemini watches the cut video, with every tracked road user labelled, and describes it using the measured tracks and speeds.',
  },
  {
    title: 'Claim verification',
    body: 'Every sentence is checked against the detected tracks and clip timing. Anything unverifiable is flagged low confidence, never dropped.',
  },
]

export const PRINCIPLES = [
  'It describes what happened. It never decides who was at fault.',
  'Every claim traces back to the pipeline stage that produced it.',
  'Each claim carries a confidence level: high, medium or low.',
  'Vision-only estimates always carry a wider error margin than sensor-fused ones.',
  'Reports are AI-assisted drafts, not certified forensic or legal documents.',
]

export const FAQ = [
  {
    q: 'Which files can I upload?',
    a: 'MP4, MOV, AVI or MKV, up to 500 MB and between half a second and ten minutes long. Add the sensor log as JSON, or enter when the accident happens.',
  },
  {
    q: 'Why do I need a sensor log or an accident time?',
    a: 'Only the minute before the accident and the 15 seconds after are analysed. Analysing a whole clip to find the moment costs too much, so the sensor log’s impact spike, or the time you enter, tells the engine where to cut.',
  },
  {
    q: 'What changes if I add a sensor log?',
    a: 'Speed is measured from OBD, GPS and IMU instead of estimated from video, and the impact timestamp pins the event window exactly. The report shows tighter error margins.',
  },
  {
    q: 'Will the report say who caused the incident?',
    a: 'No. The engine reports what the footage and data support, with a confidence level on every claim. Liability is left to people.',
  },
  {
    q: 'What does the device ID do?',
    a: 'It links the clip to a calibrated camera profile, so lens distortion can be corrected before tracking. Leave it blank if the camera has no profile.',
  },
  {
    q: 'How do I know when a report is ready?',
    a: 'The status panel on the upload page updates while the job runs, and the browser tab title changes to “Report ready” when it finishes. Past reports stay listed below the upload form.',
  },
]
