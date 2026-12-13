import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  ArrowUpRight,
  CloseIcon,
  LotusMark,
  MenuIcon,
} from './Icons.jsx'

const navigation = [
  { label: 'Our approach', to: '/' },
  { label: 'Mudras', to: '/mudras' },
  { label: 'Navarasa', to: '/navarasas' },
  { label: 'Practice', to: '/practice' },
]

export default function SiteLayout() {
  const [menuOpen, setMenuOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' })
    const closeMenu = window.setTimeout(() => setMenuOpen(false), 0)
    return () => window.clearTimeout(closeMenu)
  }, [location.pathname, location.search])

  useEffect(() => {
    if (!menuOpen) return undefined

    function closeOnEscape(event) {
      if (event.key === 'Escape') setMenuOpen(false)
    }

    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [menuOpen])

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <header className="site-header">
        <div className="header-inner page-shell">
          <Link aria-label="Anjali home" className="brand" to="/">
            <span className="brand-mark">
              <LotusMark />
            </span>
            <span className="brand-copy">
              <strong>anjali</strong>
              <span>THE ART OF EXPRESSION</span>
            </span>
          </Link>

          <button
            aria-expanded={menuOpen}
            aria-label={menuOpen ? 'Close menu' : 'Open menu'}
            className="menu-toggle"
            onClick={() => setMenuOpen((open) => !open)}
            type="button"
          >
            {menuOpen ? <CloseIcon /> : <MenuIcon />}
          </button>

          <nav
            aria-label="Main navigation"
            className={`main-nav${menuOpen ? ' is-open' : ''}`}
          >
            {navigation.map((item) => (
              <NavLink
                className={({ isActive }) =>
                  `nav-link${isActive && item.to !== '/' ? ' is-active' : ''}`
                }
                end={item.to === '/'}
                key={item.to}
                onClick={() => setMenuOpen(false)}
                to={item.to}
              >
                {item.label}
              </NavLink>
            ))}
            <div className="nav-actions">
              <Link className="nav-signin" to="/login">
                Sign in
              </Link>
              <Link className="button button-small button-dark" to="/dashboard">
                My learning <ArrowUpRight />
              </Link>
            </div>
          </nav>
        </div>
      </header>

      <main id="main-content">
        <Outlet />
      </main>

      <footer className="site-footer">
        <div className="page-shell footer-main">
          <div className="footer-brand">
            <Link aria-label="Anjali home" className="brand" to="/">
              <span className="brand-mark">
                <LotusMark />
              </span>
              <span className="brand-copy">
                <strong>anjali</strong>
                <span>THE ART OF EXPRESSION</span>
              </span>
            </Link>
            <p>
              A thoughtful space to study the language of Bharatanatyam, one
              gesture and expression at a time.
            </p>
          </div>
          <div className="footer-links">
            <span className="eyebrow">EXPLORE</span>
            <Link to="/mudras">Hand gestures</Link>
            <Link to="/navarasas">Nine rasas</Link>
            <Link to="/practice">Practice studio</Link>
          </div>
          <div className="footer-note">
            <span className="eyebrow">A NOTE ON LEARNING</span>
            <p>
              Digital lessons are a companion to—not a replacement for—learning
              with a qualified Bharatanatyam teacher.
            </p>
          </div>
        </div>
        <div className="page-shell footer-bottom">
          <span>© {new Date().getFullYear()} Anjali Learning Studio</span>
          <span>Made for curious students of classical dance</span>
        </div>
      </footer>
    </>
  )
}
