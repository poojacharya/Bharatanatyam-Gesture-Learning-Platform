import { Link } from 'react-router-dom'
import { ArrowRight, ArrowUpRight, LotusMark } from '../components/Icons.jsx'
import { mudras, navarasas } from '../data/learningContent.js'

function PageIntro({ eyebrow, title, italic, description, count }) {
  return (
    <section className="page-intro">
      <div className="page-shell page-intro-inner">
        <div>
          <p className="eyebrow"><span className="eyebrow-line" />{eyebrow}</p>
          <h1>{title}<br /><em>{italic}</em></h1>
          <p className="page-intro-description">{description}</p>
        </div>
        <div className="intro-count">
          <span>{count}</span>
          <LotusMark />
        </div>
      </div>
    </section>
  )
}

function LearningNote() {
  return (
    <div className="learning-note">
      <span className="note-symbol">i</span>
      <p>
        <strong>Learning note:</strong> These introductory study summaries are
        not expert-verified instruction. Gesture forms, meanings, and
        interpretation can vary by lineage and context; learn technique with a
        qualified Bharatanatyam teacher.
      </p>
    </div>
  )
}

export function MudrasPage() {
  return (
    <>
      <PageIntro
        count="06"
        description="Begin with a few single-hand gestures and notice how meaning shifts with the story around them."
        eyebrow="HASTA · THE LANGUAGE OF THE HAND"
        italic="where meaning takes shape."
        title="A hand can say so much,"
      />
      <section className="catalog-section section-pad">
        <div className="page-shell">
          <LearningNote />
          <div className="catalog-heading">
            <div>
              <p className="eyebrow">A FIRST COLLECTION</p>
              <h2 className="section-heading">Single-hand gestures</h2>
            </div>
            <span className="catalog-count">01 — 06</span>
          </div>
          <div className="mudra-grid">
            {mudras.map((mudra) => (
              <article className="mudra-card" key={mudra.id}>
                <div className={`mudra-art mudra-art-${Number(mudra.code) % 3}`}>
                  <span className="mudra-roman">{mudra.code}</span>
                  <span className="mudra-script" lang="sa">{mudra.transliteration}</span>
                  <span className="mudra-art-caption">STUDY NOTE · NOT A HAND REFERENCE</span>
                </div>
                <div className="mudra-card-body">
                  <div className="card-meta"><span>{mudra.category}</span><span>{mudra.meaning}</span></div>
                  <h3>{mudra.name}</h3>
                  <p>{mudra.description}</p>
                  <details className="detail-disclosure">
                    <summary>Formation & context <span>+</span></summary>
                    <div className="detail-content">
                      <p><strong>Formation</strong>{mudra.formation}</p>
                      <p><strong>Context</strong>{mudra.usage}</p>
                    </div>
                  </details>
                  <Link className="card-link" to={`/practice?type=mudra&target=${mudra.id}`}>
                    Practise this mudra <ArrowRight />
                  </Link>
                </div>
              </article>
            ))}
          </div>
          <div className="catalog-endnote">
            <span className="endnote-mark">✳</span>
            <p>Tradition is learned in relationship. Use these notes as a starting point for a conversation with your teacher.</p>
          </div>
        </div>
      </section>
    </>
  )
}

export function NavarasasPage() {
  return (
    <>
      <PageIntro
        count="09"
        description="The Navarasas offer a vocabulary for the emotional colours of performance. Explore each with curiosity, not as a fixed facial formula."
        eyebrow="RASA · THE FLAVOUR OF EXPERIENCE"
        italic="nine ways to feel a story."
        title="An inner world, expressed,"
      />
      <section className="catalog-section section-pad">
        <div className="page-shell">
          <LearningNote />
          <div className="rasa-grid">
            {navarasas.map((rasa, index) => (
              <article className={`rasa-card rasa-${rasa.color}`} key={rasa.id}>
                <div className="rasa-topline">
                  <span>0{index + 1} / NAVARASA</span>
                  <span aria-hidden="true" className="rasa-flower">✳</span>
                </div>
                <span className="rasa-script" lang="sa">{rasa.transliteration}</span>
                <p className="rasa-meaning">{rasa.meaning}</p>
                <h2>{rasa.name}</h2>
                <p className="rasa-description">{rasa.description}</p>
                <div className="rasa-focus"><span>NOTICE</span><p>{rasa.focus}</p></div>
                <Link className="card-link" to={`/practice?type=navarasa&target=${rasa.id}`}>
                  Reflect in practice <ArrowRight />
                </Link>
              </article>
            ))}
          </div>
          <p className="rasa-footer-note">
            Abhinaya is a living art, not a checklist of facial cues. These prompts are for reflection; they do not assess classical technique.
          </p>
        </div>
      </section>
    </>
  )
}

export function DashboardPage() {
  return (
    <section className="progress-page section-pad">
      <div className="page-shell">
        <p className="eyebrow"><span className="eyebrow-line" /> YOUR LEARNING SPACE</p>
        <div className="progress-welcome">
          <div>
            <h1>A practice that<br /><em>belongs to you.</em></h1>
            <p>Choose a place to begin. Your progress will appear here when accounts and saved lessons are connected.</p>
          </div>
          <span className="progress-welcome-art"><LotusMark /></span>
        </div>
        <div className="progress-status">
          <span className="status-dot" />
          <p><strong>Progress tracking is not connected yet.</strong> Nothing is being saved to an account in this preview.</p>
        </div>
        <div className="quick-start-grid">
          <Link className="quick-start-card" to="/mudras">
            <span className="quick-number">01</span><span className="quick-script">हस्त</span>
            <h2>Study a mudra</h2><p>Explore hand shapes, formation notes, and context.</p>
            <span className="quick-link">Browse the collection <ArrowUpRight /></span>
          </Link>
          <Link className="quick-start-card" to="/navarasas">
            <span className="quick-number">02</span><span className="quick-script">रस</span>
            <h2>Meet the Navarasas</h2><p>Reflect on the emotional colours of performance.</p>
            <span className="quick-link">Explore all nine <ArrowUpRight /></span>
          </Link>
          <Link className="quick-start-card" to="/practice">
            <span className="quick-number">03</span><span className="quick-script">अभ्यास</span>
            <h2>Enter the studio</h2><p>Open your camera preview and optionally request a still-image recognition.</p>
            <span className="quick-link">Begin a practice <ArrowUpRight /></span>
          </Link>
        </div>
        <div className="stats-empty">
          <div>
            <p className="eyebrow">YOUR JOURNEY, WHEN YOU'RE READY</p>
            <h2>Every beginning counts.</h2>
          </div>
          <div>
            <p>Completed lessons, practice history, and personal progress will be available after account and database setup.</p>
            <Link className="text-link profile-link" to="/profile">View profile space <ArrowRight /></Link>
          </div>
        </div>
      </div>
    </section>
  )
}

export function ProfilePage() {
  return (
    <section className="progress-page section-pad">
      <div className="page-shell profile-placeholder">
        <div className="profile-seal"><LotusMark /></div>
        <p className="eyebrow">YOUR PROFILE</p>
        <h1>A space to make<br /><em>your own.</em></h1>
        <p>Profiles and saved practice history will be available once secure account services are implemented.</p>
        <div className="profile-actions">
          <Link className="button button-dark" to="/register">Create an account <ArrowUpRight /></Link>
          <Link className="text-link" to="/dashboard">Back to learning <ArrowRight /></Link>
        </div>
      </div>
    </section>
  )
}

export function NotFoundPage() {
  return (
    <section className="not-found-page section-pad">
      <div className="page-shell profile-placeholder">
        <div className="profile-seal"><LotusMark /></div>
        <p className="eyebrow">PAGE NOT FOUND</p>
        <h1>The path turns,<br /><em>but you are welcome here.</em></h1>
        <p>We could not find that page. Return to the learning space to continue exploring.</p>
        <div className="profile-actions">
          <Link className="button button-dark" to="/">Return home <ArrowUpRight /></Link>
          <Link className="text-link" to="/mudras">Explore mudras <ArrowRight /></Link>
        </div>
      </div>
    </section>
  )
}
