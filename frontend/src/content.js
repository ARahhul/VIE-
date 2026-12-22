// Page copy, kept apart from layout so the facts about the pipeline live in
// one place. Limits here mirror app/core/config.py: update both together.

export const PIPELINE = [
  {
    title: 'Accident window',
    body: 'The impact in the sensor log, or the time you enter, marks the accident. The minute before it and the 15 seconds after it are cut out. Only that part is analysed.',
  },
  {
    title: 'Clearer picture',
    body: 'The cut is steadied, scored for sharpness, and enlarged if it is poor. If the camera’s lens has been measured, its distortion is taken out first.',
  },
  {
    title: 'Detection and tracking',
    body: 'Every vehicle, pedestrian and two-wheeler is found in each frame and followed through the clip under one number, also while something hides it for a moment.',
  },
  {
    title: 'Speeds and distances',
    body: 'Size and movement in the picture give each road user’s distance and speed against the camera car. With a sensor log the camera car’s own speed is added, which makes them road speeds.',
  },
  {
    title: 'Written account',
    body: 'An AI model watches the cut video, with the tracked road users marked in it, and describes who did what, when and where. It is given the measurements and told not to guess at them.',
  },
  {
    title: 'Claim check',
    body: 'Every statement is checked against the tracks, the times and the measured speeds. One that doesn’t fit is marked “not verified”, with the reason. It isn’t dropped without a word.',
  },
]

export const PRINCIPLES = [
  'It describes what happened. It never decides who was at fault.',
  'Every statement says where it comes from: the video measurement, a sensor or the AI.',
  'Every statement carries a confidence level: high, medium or low.',
  'Every speed carries its possible error. Without a sensor log it only says how fast somebody moved against the camera car.',
  'If the sensor log and the video contradict each other, the report says so instead of picking one.',
  'Reports are AI-assisted drafts, not certified forensic or legal documents.',
]

export const FAQ = [
  {
    q: 'Which files can I upload?',
    a: 'MP4, MOV, AVI or MKV, up to 500 MB and between half a second and ten minutes long. Add the sensor log as JSON, or enter when the accident happens. A second clip from a camera facing the driver is optional.',
  },
  {
    q: 'Why do I need a sensor log or an accident time?',
    a: 'Only the minute before the accident and the 15 seconds after it are analysed. Going through a whole clip to find the moment costs too much, so the impact in the sensor log, or the time you enter, tells the engine where to cut.',
  },
  {
    q: 'What changes if I add a sensor log?',
    a: 'The impact is found automatically. If the log holds the camera car’s speed, other road users get speeds over the road instead of only against the camera car, with a smaller possible error. Shake, switch hits and measured distances are drawn under the video, on the same time line.',
  },
  {
    q: 'What does the device ID do?',
    a: 'It says which camera recorded the clip. Under Cameras you can store its height, tilt and measured lens. The more is known, the smaller the possible error of every speed and distance. Leave it blank if you don’t know.',
  },
  {
    q: 'What is the driver camera for?',
    a: 'It is a second clip, facing the driver, that starts at the same moment as the main one. It plays next to the main video, and the report lists where the driver was looking, the hands on the wheel and the position of the head. These are observations. They are never given as the reason for the accident.',
  },
  {
    q: 'Will the report say who caused the accident?',
    a: 'No. It reports what the footage and the data support, with a confidence level on every statement. Fault is left to people.',
  },
  {
    q: 'How do I know when a report is ready?',
    a: 'After the upload you see each step as it runs, usually for a few minutes. You can close the page: the work goes on, and its address keeps the result. Every report is also listed under Past investigations.',
  },
  {
    q: 'Where does my video go?',
    a: 'The clip stays on the server this website runs on. The part around the accident is also sent to the AI model’s provider, which writes the account. The same goes for 20 seconds of the driver clip. Without an AI model set up, nothing leaves the server.',
  },
]
