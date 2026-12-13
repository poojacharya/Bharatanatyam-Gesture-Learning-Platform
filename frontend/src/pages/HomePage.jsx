import { Link } from 'react-router-dom'
import { ArrowRight, ArrowUpRight, LotusMark } from '../components/Icons.jsx'

function DanceIllustration() {
  return (
    <svg
      aria-label="Illustration inspired by the graceful lines of classical dance"
      className="dancer-art"
      fill="none"
      role="img"
      viewBox="0 0 520 580"
    >
      <circle className="art-halo" cx="265" cy="285" r="205" />
      <circle className="art-orbit" cx="265" cy="285" r="225" />
      <path className="art-sun" d="M408 93a39 39 0 1 1-78 0 39 39 0 0 1 78 0Z" />
      <circle className="art-dancer" cx="251" cy="119" r="23" />
      <path className="art-dancer" d="M240 145c-15 9-20 27-14 45l13 39c3 9 13 14 23 10l13-5c9-4 12-14 8-23l-13-31c5-14 2-29-8-37Z" />
      <path className="art-limb" d="M239 158c-17-2-29-12-40-28l-18-29" />
      <path className="art-limb" d="M260 157c18-4 31-15 45-28l27-28" />
      <path className="art-hand" d="m181 101-10-12m12 11 1-17m3 20 9-13m135 11 8-13m-9 17 17-7m-17 2 10-18" />
      <path className="art-skirt" d="M238 224c-20 11-41 22-69 27 9 34 33 57 70 62 37 5 66-15 88-56-29-7-51-17-67-35Z" />
      <path className="art-limb" d="M220 296c-10 17-27 31-49 44l-30 16m132-60c13 19 36 29 62 31l34 1" />
      <path className="art-waist" d="M235 229c14 6 27 6 41-2" />
      <path className="art-jewels" d="M251 89v-8m-20 17-5-6m45 6 5-6m-30 43v14m-12 92 4 8m26-9-4 8" />
      <path className="art-jewels" d="M251 126v9m0 111v10m-91-69h-9m211 0h-10m-166-65-7-7m153 153-7-7m0-139 7-7m-153 153 7-7" />
      <path className="art-flower" d="M100 432c24-14 42-12 53 7-21 3-39 1-53-7Zm57 11c-2-22 6-37 25-44 2 22-5 37-25 44Zm6 5c20-17 38-20 55-7-17 14-35 17-55 7Z" />
    </svg>
  )
}

const benefits = [
  {
    number: '01',
    title: 'Learn the language',
    text: 'Explore hand gestures and their meanings with clear, beginner-friendly study notes.',
  },
  {
    number: '02',
    title: 'Feel the expression',
    text: 'Discover the nine rasas and reflect on how expression supports a story.',
  },
  {
    number: '03',
    title: 'Make space to practise',
    text: 'Practise at your own pace; only a still image is sent when you request a recognition.',
  },
]

export function HomePage() {
  return (
    <>
      <section className="hero-section">
        <div className="page-shell hero-grid">
          <div className="hero-copy">
            <p className="eyebrow"><span className="eyebrow-line" /> A JOURNEY INTO BHARATANATYAM</p>
            <h1>
              Let every gesture
              <br />
              <em>tell a story.</em>
            </h1>
            <p className="hero-description">
              Discover the language of mudras and the feeling behind the
              Navarasas—one thoughtful lesson at a time.
            </p>
            <div className="hero-actions">
              <Link className="button button-dark" to="/mudras">
                Begin exploring <ArrowUpRight />
              </Link>
              <Link className="text-link" to="/practice">
                Visit the practice studio <ArrowRight />
              </Link>
            </div>
            <div className="hero-footnote">
              <span className="mini-lotus"><LotusMark /></span>
              <span>A gentle companion for your dance-learning journey</span>
            </div>
          </div>
          <div className="hero-visual">
            <div className="hero-visual-note">
              <span className="note-dot" />
              <span>BHAVA · EXPRESSION</span>
            </div>
            <DanceIllustration />
            <div className="hero-caption">
              <span>अभिनय</span>
              <span>Expression in movement</span>
            </div>
            <span aria-hidden="true" className="visual-sparkle sparkle-one">✳</span>
            <span aria-hidden="true" className="visual-sparkle sparkle-two">✳</span>
          </div>
        </div>
        <div className="page-shell hero-bottom">
          <span>01 — STUDY WITH INTENTION</span>
          <span className="hero-bottom-center">A place to learn, observe & return</span>
          <a href="#discover">SCROLL TO DISCOVER <span>↓</span></a>
        </div>
      </section>

      <section className="intro-section section-pad" id="discover">
        <div className="page-shell intro-grid">
          <div>
            <p className="eyebrow">MORE THAN MOVEMENT</p>
            <h2 className="section-heading">
              A tradition carried
              <br />
              <em>through expression.</em>
            </h2>
          </div>
          <div className="intro-text">
            <p>
              Bharatanatyam speaks through precise gestures, expressive eyes,
              rhythm, and feeling. Anjali brings two parts of that language
              into one welcoming place to study.
            </p>
            <p className="fine-note">
              Learning notes are introductory. A teacher brings the nuance,
              correction, and living tradition that a screen cannot.
            </p>
          </div>
        </div>
        <div className="page-shell pillars-grid">
          <article className="pillar-card pillar-card-rose">
            <div className="pillar-top"><span>01 / HASTA</span><span className="pillar-icon">✳</span></div>
            <div className="pillar-word" aria-hidden="true">हस्त</div>
            <h3>The hand speaks</h3>
            <p>Meet the mudras: hand shapes that give form to stories, nature, and ideas.</p>
            <Link className="card-link" to="/mudras">Explore mudras <ArrowRight /></Link>
          </article>
          <article className="pillar-card pillar-card-sand">
            <div className="pillar-top"><span>02 / RASA</span><span className="pillar-icon">✳</span></div>
            <div className="pillar-word" aria-hidden="true">रस</div>
            <h3>Feeling gives it life</h3>
            <p>Explore the Navarasas—the nine emotional flavours that colour a performance.</p>
            <Link className="card-link" to="/navarasas">Meet the Navarasas <ArrowRight /></Link>
          </article>
          <article className="pillar-card pillar-card-sage">
            <div className="pillar-top"><span>03 / ABHYASA</span><span className="pillar-icon">✳</span></div>
            <div className="pillar-word" aria-hidden="true">अभ्यास</div>
            <h3>Practice with presence</h3>
            <p>Your live preview stays in the browser; choose when to send a still image for recognition.</p>
            <Link className="card-link" to="/practice">Open practice studio <ArrowRight /></Link>
          </article>
        </div>
      </section>

      <section className="quote-band">
        <div className="page-shell quote-content">
          <LotusMark />
          <p>“A gesture becomes a language when it carries meaning.”</p>
          <span>A STUDENT'S REMINDER</span>
        </div>
      </section>

      <section className="benefits-section section-pad">
        <div className="page-shell">
          <div className="section-title-row">
            <div>
              <p className="eyebrow">A THOUGHTFUL WAY TO BEGIN</p>
              <h2 className="section-heading">Small steps. <em>Deeper seeing.</em></h2>
            </div>
            <p className="section-aside">Learn at your own pace, return whenever you need.</p>
          </div>
          <div className="benefits-grid">
            {benefits.map((benefit) => (
              <article className="benefit-item" key={benefit.number}>
                <span className="benefit-number">{benefit.number}</span>
                <h3>{benefit.title}</h3>
                <p>{benefit.text}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="cta-section">
        <div className="page-shell cta-card">
          <div className="cta-decoration"><LotusMark /></div>
          <div>
            <p className="eyebrow">YOUR JOURNEY STARTS HERE</p>
            <h2>Come as you are.<br /><em>Begin with one gesture.</em></h2>
          </div>
          <Link className="button button-light" to="/mudras">Explore the lessons <ArrowUpRight /></Link>
        </div>
      </section>
    </>
  )
}
