import { useState } from 'react'
import { Link } from 'react-router-dom'
import { LotusMark } from '../components/Icons.jsx'

function AuthForm({ mode }) {
  const isRegister = mode === 'register'
  const [submitted, setSubmitted] = useState(false)
  const [error, setError] = useState('')

  function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setSubmitted(false)

    const form = event.currentTarget
    const data = new FormData(form)
    const name = String(data.get('name') || '').trim()
    const email = String(data.get('email') || '').trim()
    const password = String(data.get('password') || '')

    if (isRegister && name.length < 2) {
      setError('Please enter a name with at least 2 characters.')
      form.elements.name.focus()
      return
    }
    if (!email) {
      setError('Please enter your email address.')
      form.elements.email.focus()
      return
    }
    if (password.length < 8) {
      setError('Your password must contain at least 8 characters.')
      form.elements.password.focus()
      return
    }
    if (isRegister) {
      const confirmation = String(data.get('confirmPassword') || '')
      if (confirmation !== password) {
        setError('The passwords do not match.')
        form.elements.confirmPassword.focus()
        return
      }
    }

    setSubmitted(true)
    form.reset()
  }

  return (
    <section className="auth-page section-pad">
      <div className="auth-card">
        <span className="auth-lotus"><LotusMark /></span>
        <p className="eyebrow">{isRegister ? 'A NEW BEGINNING' : 'WELCOME BACK'}</p>
        <h1>{isRegister ? <>Create your<br /><em>learning space.</em></> : <>Return to your<br /><em>practice.</em></>}</h1>
        <p className="auth-description">
          {isRegister
            ? 'A personal space for your journey through gesture and expression.'
            : 'Continue your journey through gesture and expression.'}
        </p>
        <form className="auth-form" onSubmit={handleSubmit}>
          {isRegister && (
            <label>
              Your name
              <input autoComplete="name" maxLength={80} minLength={2} name="name" placeholder="How should we address you?" required type="text" />
            </label>
          )}
          <label>
            Email address
            <input autoComplete="email" name="email" placeholder="you@example.com" required type="email" />
          </label>
          <label>
            Password
            <input
              autoComplete={isRegister ? 'new-password' : 'current-password'}
              minLength={8}
              name="password"
              placeholder="At least 8 characters"
              required
              type="password"
            />
          </label>
          {isRegister && (
            <label>
              Confirm password
              <input
                autoComplete="new-password"
                minLength={8}
                name="confirmPassword"
                placeholder="Repeat your password"
                required
                type="password"
              />
            </label>
          )}
          {error && <p className="form-error" role="alert">{error}</p>}
          <button className="button button-dark auth-submit" type="submit">
            {isRegister ? 'Create account' : 'Sign in'} <span aria-hidden="true">↗</span>
          </button>
        </form>
        {submitted && (
          <p className="form-notice" role="status">
            Account services are not connected yet. Your form was not sent, and no credentials were saved.
          </p>
        )}
        <p className="auth-switch">
          {isRegister ? 'Already have a space?' : 'New to Anjali?'}{' '}
          <Link to={isRegister ? '/login' : '/register'}>{isRegister ? 'Sign in' : 'Create an account'}</Link>
        </p>
        <p className="auth-security-note">Secure account creation will be available when backend authentication is implemented.</p>
      </div>
    </section>
  )
}

export function LoginPage() {
  return <AuthForm mode="login" />
}

export function RegisterPage() {
  return <AuthForm mode="register" />
}
