import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { CameraIcon, LotusMark } from '../components/Icons.jsx'
import { mudras, navarasas } from '../data/learningContent.js'
import api from '../services/api.js'

function captureFrame(video) {
  if (!video.videoWidth || !video.videoHeight || video.readyState < 2) {
    throw new Error('The camera frame is not ready.')
  }

  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  const context = canvas.getContext('2d')
  if (!context) throw new Error('Image capture is unavailable.')

  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('Image capture failed.'))),
      'image/jpeg',
      0.92,
    )
  })
}

function recognitionErrorMessage(error) {
  if (error.code === 'ECONNABORTED') {
    return 'Recognition is taking longer than expected. Please try again.'
  }
  if (!error.response) {
    return 'The recognition service could not be reached. Check that the backend is running.'
  }

  switch (error.response.status) {
    case 400:
      return 'The captured image could not be read. Please capture another image.'
    case 413:
      return 'The captured image is too large. Move closer and try again.'
    case 415:
      return 'This image format is not supported. Please capture another image.'
    case 503:
      return 'The recognition service is unavailable. Check the backend model setup.'
    case 502:
    case 504:
      return 'The recognition service could not be reached. Check that the backend is running.'
    default:
      return 'Recognition could not be completed. Please try again.'
  }
}

function recognitionStatusMessage(result, practiceType) {
  if (result.status === 'ok') {
    return 'This is a model prediction, not verified feedback about your performance.'
  }
  if (result.status === 'no_hand_detected') {
    return 'No hand was detected. Bring one hand clearly into the frame and try again.'
  }
  if (result.status === 'multiple_hands_detected') {
    return 'More than one hand was detected. Show one hand at a time and try again.'
  }
  if (result.status === 'no_face_detected') {
    return 'No face was detected. Face the camera with your face clearly visible.'
  }
  if (result.status === 'multiple_faces_detected') {
    return 'More than one face was detected. Show one face at a time and try again.'
  }
  if (result.status === 'blendshapes_unavailable') {
    return 'A face was found, but the required facial features were unavailable. Try again with your face clearly visible.'
  }
  return practiceType === 'navarasa'
    ? 'Navarasa recognition could not make a prediction for this image.'
    : 'Mudra recognition could not make a prediction for this image.'
}

function formatProbability(value) {
  return `${(value * 100).toFixed(1)}%`
}

export function PracticePage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [cameraState, setCameraState] = useState('idle')
  const [cameraError, setCameraError] = useState('')
  const [recognitionState, setRecognitionState] = useState('idle')
  const [recognitionError, setRecognitionError] = useState('')
  const [prediction, setPrediction] = useState(null)
  const [capturedPreview, setCapturedPreview] = useState('')
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const mountedRef = useRef(true)
  const cameraRequestIdRef = useRef(0)
  const requestIdRef = useRef(0)
  const capturedPreviewRef = useRef('')
  const practiceType = searchParams.get('type') === 'navarasa' ? 'navarasa' : 'mudra'
  const collection = practiceType === 'mudra' ? mudras : navarasas
  const selectedTarget =
    collection.find((item) => item.id === searchParams.get('target')) || collection[0]

  function chooseType(type) {
    clearRecognition()
    setSearchParams({ type, target: (type === 'mudra' ? mudras : navarasas)[0].id })
  }

  function chooseTarget(id) {
    setSearchParams({ type: practiceType, target: id })
  }

  async function startCamera() {
    const requestId = ++cameraRequestIdRef.current
    setCameraError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraState('error')
      setCameraError('Camera access is not available in this browser or page context. Try a current browser over HTTPS or localhost.')
      return
    }

    setCameraState('starting')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: 'user' },
      })
      if (!mountedRef.current || requestId !== cameraRequestIdRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraState('active')
    } catch (error) {
      if (!mountedRef.current || requestId !== cameraRequestIdRef.current) return
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      if (videoRef.current) videoRef.current.srcObject = null
      setCameraState('error')
      if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
        setCameraError('Camera permission was not granted. Allow camera access in your browser settings, then try again.')
      } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
        setCameraError('No camera was found. Connect a camera and try again.')
      } else if (error.name === 'NotReadableError' || error.name === 'TrackStartError') {
        setCameraError('The camera could not be started. It may already be in use by another app.')
      } else {
        setCameraError('The camera could not be started. Check browser permissions and try again.')
      }
    }
  }

  function stopCamera() {
    cameraRequestIdRef.current += 1
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraState('idle')
    setCameraError('')
  }

  function clearRecognition() {
    requestIdRef.current += 1
    setRecognitionState('idle')
    setRecognitionError('')
    setPrediction(null)
    if (capturedPreviewRef.current) {
      URL.revokeObjectURL(capturedPreviewRef.current)
      capturedPreviewRef.current = ''
    }
    setCapturedPreview('')
  }

  async function captureAndRecognize() {
    const requestId = ++requestIdRef.current
    setRecognitionState('capturing')
    setRecognitionError('')
    setPrediction(null)

    let image
    try {
      if (!videoRef.current) throw new Error('Camera preview is unavailable.')
      image = await captureFrame(videoRef.current)
    } catch {
      if (requestId === requestIdRef.current) {
        setRecognitionState('idle')
        setRecognitionError('The image could not be captured. Check the camera preview and try again.')
      }
      return
    }
    if (requestId !== requestIdRef.current) return

    if (capturedPreviewRef.current) {
      URL.revokeObjectURL(capturedPreviewRef.current)
    }
    const previewUrl = URL.createObjectURL(image)
    capturedPreviewRef.current = previewUrl
    setCapturedPreview(previewUrl)
    setRecognitionState('loading')

    const formData = new FormData()
    formData.append('file', image, `${practiceType}-capture.jpg`)
    try {
      const response = await api.post(
        `/api/recognition/${practiceType}`,
        formData,
        { timeout: 45000 },
      )
      if (requestId === requestIdRef.current) setPrediction(response.data)
    } catch (error) {
      if (requestId === requestIdRef.current) {
        setRecognitionError(recognitionErrorMessage(error))
      }
    } finally {
      if (requestId === requestIdRef.current) setRecognitionState('idle')
    }
  }

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      cameraRequestIdRef.current += 1
      requestIdRef.current += 1
      streamRef.current?.getTracks().forEach((track) => track.stop())
      if (capturedPreviewRef.current) {
        URL.revokeObjectURL(capturedPreviewRef.current)
      }
    }
  }, [])

  const probabilityEntries = Object.entries(prediction?.class_probabilities || {})
    .sort((left, right) => right[1] - left[1])
  const visibleProbabilities = practiceType === 'navarasa'
    ? probabilityEntries
    : probabilityEntries.slice(0, 5)

  return (
    <section className="studio-page section-pad">
      <div className="page-shell">
        <div className="studio-heading">
          <div>
            <p className="eyebrow"><span className="eyebrow-line" /> ABHYASA · YOUR PRACTICE SPACE</p>
            <h1>A moment to <em>practise.</em></h1>
            <p>Choose a model, capture one still image, and explore its prediction. Your live camera preview stays in your browser.</p>
          </div>
          <span className="studio-mark"><LotusMark /></span>
        </div>

        <div className="studio-layout">
          <div className="studio-main">
            <div className={`camera-frame${cameraState === 'active' ? ' camera-active' : ''}`}>
              <video aria-label="Live camera preview" autoPlay className="camera-video" muted playsInline ref={videoRef} />
              {cameraState !== 'active' && (
                <div className="camera-placeholder">
                  <span className="camera-emblem"><CameraIcon /></span>
                  <span className="camera-placeholder-title">
                    {cameraState === 'starting' ? 'Opening your camera…' : 'Your practice space'}
                  </span>
                  <span className="camera-placeholder-copy">
                    {cameraState === 'starting'
                      ? 'Please allow access if your browser asks.'
                      : 'Your camera preview stays here in your browser.'}
                  </span>
                </div>
              )}
              <span className={`camera-live-badge${cameraState === 'active' ? ' is-live' : ''}`}>
                <i /> {cameraState === 'active' ? 'CAMERA ON' : 'CAMERA OFF'}
              </span>
              <span className="camera-corner camera-corner-tl" />
              <span className="camera-corner camera-corner-br" />
            </div>
            {cameraError && <p className="camera-error" role="alert">{cameraError}</p>}
            {recognitionError && <p className="camera-error" role="alert">{recognitionError}</p>}
            <div className="camera-controls">
              {cameraState === 'active' ? (
                <>
                  <button
                    className="button button-dark"
                    disabled={recognitionState !== 'idle'}
                    onClick={captureAndRecognize}
                    type="button"
                  >
                    <CameraIcon />
                    {recognitionState === 'capturing'
                      ? 'Capturing…'
                      : recognitionState === 'loading'
                        ? 'Recognizing…'
                        : 'Capture & recognize'}
                  </button>
                  <button className="button button-outline" onClick={stopCamera} type="button">Stop camera</button>
                </>
              ) : (
                <button
                  className="button button-dark"
                  disabled={cameraState === 'starting'}
                  onClick={startCamera}
                  type="button"
                >
                  <CameraIcon /> {cameraState === 'starting' ? 'Connecting…' : 'Start camera'}
                </button>
              )}
              <span className="privacy-caption">Only a still image is sent when you choose “Capture &amp; recognize”. No continuous frames are sent.</span>
            </div>
            {capturedPreview && (
              <figure className="capture-preview">
                <img alt="Captured still image submitted for recognition" src={capturedPreview} />
                <figcaption>Captured still sent for recognition</figcaption>
              </figure>
            )}
          </div>

          <aside className="studio-sidebar">
            <div className="studio-panel">
              <p className="eyebrow">TODAY'S FOCUS</p>
              <div aria-label="Choose a practice focus" className="practice-tabs" role="group">
                <button
                  aria-pressed={practiceType === 'mudra'}
                  className={practiceType === 'mudra' ? 'is-selected' : ''}
                  onClick={() => chooseType('mudra')}
                  type="button"
                >
                  Mudra
                </button>
                <button
                  aria-pressed={practiceType === 'navarasa'}
                  className={practiceType === 'navarasa' ? 'is-selected' : ''}
                  onClick={() => chooseType('navarasa')}
                  type="button"
                >
                  Navarasa
                </button>
              </div>
              <label className="field-label" htmlFor="practice-target">Choose a study focus</label>
              <select id="practice-target" onChange={(event) => chooseTarget(event.target.value)} value={selectedTarget.id}>
                {collection.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
              <div className="focus-card">
                <span className="focus-card-script" lang="sa">{selectedTarget.transliteration}</span>
                <span className="focus-card-label">{practiceType === 'mudra' ? 'HAND GESTURE' : 'EMOTIONAL QUALITY'}</span>
                <h2>{selectedTarget.name}</h2>
                <p>{practiceType === 'mudra' ? selectedTarget.meaning : selectedTarget.description}</p>
                <Link to={practiceType === 'mudra' ? '/mudras' : '/navarasas'}>
                  Read the study notes <span>↗</span>
                </Link>
              </div>
            </div>
            <div className="feedback-panel">
              <p className="eyebrow">
                {practiceType === 'navarasa' ? 'EXPERIMENTAL NAVARASA MODEL' : 'MODEL REFLECTION'}
              </p>
              <p className="feedback-copy">
                {practiceType === 'mudra'
                  ? 'Use the prediction as a reflection prompt, not a judgement of your hand shape.'
                  : 'Navarasa predictions are experimental. A facial image alone does not capture the complete classical rasa.'}
              </p>
              <div aria-live="polite" className="recognition-output">
                {recognitionState !== 'idle' ? (
                  <p className="recognition-progress">
                    {recognitionState === 'capturing' ? 'Capturing a still image…' : 'Sending the still for recognition…'}
                  </p>
                ) : prediction?.status === 'ok' ? (
                  <>
                    <p className="prediction-label">MODEL PREDICTION</p>
                    <h2 className="prediction-name">
                      {practiceType === 'mudra' ? prediction.predicted_mudra : prediction.predicted_navarasa}
                    </h2>
                    <p className="prediction-score">
                      Highest model probability: <strong>{prediction.confidence == null ? 'Unavailable' : formatProbability(prediction.confidence)}</strong>
                    </p>
                    <p className="model-note">{recognitionStatusMessage(prediction, practiceType)}</p>
                    {visibleProbabilities.length > 0 && (
                      <div className="probability-list">
                        <p className="prediction-label">
                          {practiceType === 'navarasa' ? 'CLASS PROBABILITIES' : 'TOP CLASS PROBABILITIES'}
                        </p>
                        {visibleProbabilities.map(([label, probability]) => (
                          <div className="probability-row" key={label}>
                            <div className="probability-heading">
                              <span>{label}</span>
                              <span>{formatProbability(probability)}</span>
                            </div>
                            <div
                              aria-label={`${label}: ${formatProbability(probability)}`}
                              className="probability-track"
                              role="progressbar"
                              aria-valuemax="100"
                              aria-valuemin="0"
                              aria-valuenow={Math.round(probability * 1000) / 10}
                            >
                              <span style={{ width: `${Math.min(100, Math.max(0, probability * 100))}%` }} />
                            </div>
                          </div>
                        ))}
                        {practiceType === 'mudra' && probabilityEntries.length > 5 && (
                          <details className="all-probabilities">
                            <summary>View all {probabilityEntries.length} classes</summary>
                            {probabilityEntries.slice(5).map(([label, probability]) => (
                              <div className="probability-row" key={label}>
                                <div className="probability-heading">
                                  <span>{label}</span>
                                  <span>{formatProbability(probability)}</span>
                                </div>
                                <div
                                  aria-label={`${label}: ${formatProbability(probability)}`}
                                  className="probability-track"
                                  role="progressbar"
                                  aria-valuemax="100"
                                  aria-valuemin="0"
                                  aria-valuenow={Math.round(probability * 1000) / 10}
                                >
                                  <span style={{ width: `${Math.min(100, Math.max(0, probability * 100))}%` }} />
                                </div>
                              </div>
                            ))}
                          </details>
                        )}
                      </div>
                    )}
                  </>
                ) : prediction ? (
                  <div className="recognition-status" role="status">
                    <span className="status-dot status-dot-muted" />
                    <p>{recognitionStatusMessage(prediction, practiceType)}</p>
                  </div>
                ) : (
                  <div className="recognition-status">
                    <span className="status-dot status-dot-muted" />
                    <p>Start the camera, then capture a still when you are ready.</p>
                  </div>
                )}
              </div>
              <p className="model-note">A model score is not guaranteed accuracy or proof that a gesture or expression is correct. Your teacher remains the guide.</p>
            </div>
          </aside>
        </div>
      </div>
    </section>
  )
}
