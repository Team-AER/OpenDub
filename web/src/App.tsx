import { useEffect } from 'react'
import { useStore } from './state/store'
import { Editor } from './views/Editor'
import { Library } from './views/Library'
import { Settings } from './views/Settings'
import { Toasts } from './components/Toasts'

export function App() {
  const view = useStore((s) => s.view)
  const loadProviders = useStore((s) => s.loadProviders)
  const loadCapabilityMap = useStore((s) => s.loadCapabilityMap)

  useEffect(() => {
    void loadProviders()
    void loadCapabilityMap()
  }, [loadProviders, loadCapabilityMap])

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      {view === 'library' && <Library />}
      {view === 'editor' && <Editor />}
      {view === 'settings' && <Settings />}
      <Toasts />
    </div>
  )
}
