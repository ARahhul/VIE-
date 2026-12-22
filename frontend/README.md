# VigilNetra website

React 19 and Vite. The main [README](../README.md) says how to start everything.

```bash
npm install
npm run dev      # http://localhost:5173, talks to the engine on port 8007 (VIE_API sets another address)
npm run lint
npm run build    # into dist/
```

| | |
|---|---|
| `src/App.jsx`, `router.jsx` | navigation, and the pages by address |
| `src/Home.jsx`, `content.js` | the start page and all of its text |
| `src/Investigate.jsx`, `Archives.jsx`, `PiRecordings.jsx` | upload, past investigations, recordings on the Raspberry Pi |
| `src/Cameras.jsx`, `lens.js` | camera profiles and lens files |
| `src/report/` | the report page |
| `src/api.js` | every request to the engine, and what to say when one fails |

The report page (`src/report/`) has one clock. `playhead.js` holds the moment being shown; the video, the boxes, the
event list and every curve read it and can set it. `useInvestigation.js` loads an investigation and keeps asking while it
runs.
