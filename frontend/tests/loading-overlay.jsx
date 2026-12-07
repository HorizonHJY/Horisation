import React, { StrictMode, useLayoutEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { LoadingProvider, useLoading } from '../src/components/LoadingOverlay'
import Modal from '../src/components/Modal'
import '../src/index.css'

function Fixture() {
  const loading = useLoading()
  const [modal, setModal] = useState(false)
  useLayoutEffect(() => {
    window.loadingTest = { ...loading, setModal }
  }, [loading])
  return (
    <main style={{ minHeight: '200vh' }}>
      <h1>Loading overlay verification</h1>
      <button onClick={() => { window.submits = (window.submits || 0) + 1; loading.show('Saving…') }}>Save</button>
      {modal && <Modal title="Edit listing" onClose={() => setModal(false)}><button>Save listing</button></Modal>}
    </main>
  )
}

const custom = new URLSearchParams(location.search).has('custom')
const root = createRoot(document.getElementById('root'))
window.unmountLoadingTest = () => root.unmount()
root.render(
  <StrictMode>
    <LoadingProvider animation={custom ? <span data-testid="custom-animation">Custom animation</span> : undefined}>
      <Fixture />
    </LoadingProvider>
  </StrictMode>,
)
