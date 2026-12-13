import { BrowserRouter, Route, Routes } from 'react-router-dom'
import SiteLayout from './components/SiteLayout.jsx'
import { HomePage } from './pages/HomePage.jsx'
import {
  DashboardPage,
  MudrasPage,
  NavarasasPage,
  NotFoundPage,
  ProfilePage,
} from './pages/LearningPages.jsx'
import { PracticePage } from './pages/PracticePage.jsx'
import { LoginPage, RegisterPage } from './pages/AuthPages.jsx'
import './App.css'

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<SiteLayout />}>
          <Route path="/" element={<HomePage />} />
          <Route path="/mudras" element={<MudrasPage />} />
          <Route path="/navarasas" element={<NavarasasPage />} />
          <Route path="/practice" element={<PracticePage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/profile" element={<ProfilePage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

export default App
