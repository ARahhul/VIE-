import { FAQ, PIPELINE, PRINCIPLES } from './content'
import { PillLink } from './ui'

function Hero() {
  return (
    <section className="hero" id="top">
      <div className="beam" aria-hidden="true" />
      <div className="hero-inner">
        <h1 className="hero-title">
          <span>Dashcam footage in,</span>
          <span className="hero-title-tint">findings you can check</span>
        </h1>
        <p className="hero-lede">
          Upload a clip and VigilNetra follows every road user, measures their speed and writes an investigation report in
          which every statement is checked against the data.
        </p>
        <PillLink to="/investigate">Upload a clip</PillLink>
        <ol className="flow-strip" aria-label="What happens to your clip">
          <li>Track every road user</li>
          <li>Add the sensor data</li>
          <li>Check each statement</li>
          <li>Get the video and the PDF</li>
        </ol>
      </div>
      <a className="scroll-cue" href="#pipeline">
        Scroll down
      </a>
    </section>
  )
}

function Pipeline() {
  return (
    <section className="section" id="pipeline">
      <div className="section-head">
        <h2>How a clip becomes a report</h2>
        <p>Six stages run in order. Each one hands what it measured to the next, so the account stands on numbers.</p>
      </div>
      <ol className="pipeline">
        {PIPELINE.map((step, i) => (
          <li className="card" key={step.title}>
            <span className="card-num">{String(i + 1).padStart(2, '0')}</span>
            <h3>{step.title}</h3>
            <p>{step.body}</p>
          </li>
        ))}
      </ol>
    </section>
  )
}

function Principles() {
  return (
    <section className="section" id="principles">
      <div className="section-head">
        <h2>What the engine will and won’t say</h2>
        <p>These rules hold for every report, whatever the footage shows.</p>
      </div>
      <ul className="principles">
        {PRINCIPLES.map((p) => (
          <li key={p}>{p}</li>
        ))}
      </ul>
    </section>
  )
}

function Faq() {
  return (
    <section className="section" id="faq">
      <div className="section-head">
        <h2>Questions</h2>
      </div>
      <div className="faq">
        {FAQ.map((item) => (
          <details key={item.q}>
            <summary>{item.q}</summary>
            <p>{item.a}</p>
          </details>
        ))}
      </div>
      <div className="closer">
        <h2>Have a clip to look at?</h2>
        <PillLink to="/investigate" className="pill-solid">
          Upload a clip
        </PillLink>
      </div>
    </section>
  )
}

export default function Home() {
  return (
    <>
      <Hero />
      <Pipeline />
      <Principles />
      <Faq />
    </>
  )
}
