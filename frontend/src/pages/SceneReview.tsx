import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client'
import { toast } from '../components/Toast'
import { useT } from '../i18n'

type State = 'pending_review' | 'active' | 'approved' | 'rejected'
const STATES: State[] = ['pending_review', 'active', 'approved', 'rejected']
const SEVERITIES = ['high', 'medium', 'low', 'minimal', 'sexual_assault'] as const

interface Scene {
  id: number
  plex_guid: string
  title: string
  start_ms: number
  end_ms: number
  confidence: number
  severity: string
  label: string
  state: State
  action: string
  reason: string
  blank_pending: boolean
  signals: Record<string, unknown>
  thumbnails: string[]
}

interface Status { enabled: boolean; llm: boolean; audio: boolean; pending: number }
type Thresholds = Record<string, { auto?: number; review: number }>

function clock(ms: number): string {
  const s = Math.floor(Math.max(0, ms) / 1000)
  const h = Math.floor(s / 3600)
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0')
  return `${h}:${m}:${String(s % 60).padStart(2, '0')}`
}

function signalText(value: unknown): string {
  if (typeof value === 'number') return value.toFixed(2)
  if (Array.isArray(value)) return value.join(', ')
  return String(value)
}

/**
 * Sex-scene detector review: scenes between the review and auto thresholds, and every assault
 * scene, wait here inactive until an admin approves or rejects them. Also edits the per-severity
 * thresholds.
 */
export default function SceneReview() {
  const { t } = useT()
  const [state, setState] = useState<State>('pending_review')
  const [items, setItems] = useState<Scene[] | null>(null)
  const [total, setTotal] = useState(0)
  const [status, setStatus] = useState<Status | null>(null)
  const [thresholds, setThresholds] = useState<Thresholds | null>(null)
  const [busy, setBusy] = useState<number | null>(null)

  const load = useCallback(async () => {
    try {
      const [list, st] = await Promise.all([
        api.get<{ total: number; items: Scene[] }>(`/api/sexscene/review?state=${state}`),
        api.get<Status>('/api/sexscene/status'),
      ])
      setItems(list.items)
      setTotal(list.total)
      setStatus(st)
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }, [state, t])

  useEffect(() => { load() }, [load])

  useEffect(() => {
    api.get<{ thresholds: Thresholds }>('/api/sexscene/settings')
      .then(r => setThresholds(r.thresholds))
      .catch((err: any) => toast.error(err.message || t('common_unknown_error')))
  }, [t])

  const decide = async (scene: Scene, approve: boolean) => {
    setBusy(scene.id)
    try {
      await api.post(`/api/sexscene/review/${scene.id}`, { approve })
      load()
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    } finally {
      setBusy(null)
    }
  }

  const setValue = (sev: string, key: 'auto' | 'review', value: string) => {
    setThresholds(prev => prev && { ...prev, [sev]: { ...prev[sev], [key]: Number(value) } })
  }

  const saveThresholds = async () => {
    if (!thresholds) return
    try {
      const res = await api.put<{ thresholds: Thresholds }>('/api/sexscene/settings', { thresholds })
      setThresholds(res.thresholds)
      toast.success(t('scene_saved'))
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-bold">{t('scene_title')}</h1>
      <p className="text-muted text-sm">{t('scene_intro')}</p>
      {status && !status.enabled && <p className="text-sm text-yellow-400">{t('scene_off')}</p>}

      <div className="flex flex-wrap gap-2" role="tablist">
        {STATES.map(s => (
          <button
            key={s}
            role="tab"
            aria-selected={state === s}
            className={state === s ? 'btn-primary' : 'btn-outline'}
            onClick={() => setState(s)}
          >
            {t(`scene_state_${s}` as any)}
            {s === 'pending_review' && status ? ` (${status.pending})` : ''}
          </button>
        ))}
      </div>

      {items && total === 0 && <p className="text-muted">{t('scene_empty')}</p>}
      <ul className="space-y-3">
        {items?.map(scene => (
          <li key={scene.id} className="bg-plex-card rounded p-3 space-y-2">
            <div className="flex flex-wrap justify-between gap-2">
              <span className="font-medium">{scene.title}</span>
              <span className="text-muted text-sm">
                {clock(scene.start_ms)}–{clock(scene.end_ms)} · {scene.label === 'sexual_assault' ? t('scene_assault') : scene.severity}
                {' · '}{t('scene_confidence', { value: scene.confidence.toFixed(2) })} · {scene.action}
              </span>
            </div>
            {scene.thumbnails.length > 0 && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                {scene.thumbnails.map(src => (
                  <img key={src} src={src} alt="" loading="lazy" className="w-full rounded aspect-video object-cover bg-black" />
                ))}
              </div>
            )}
            <div className="text-sm text-gray-400">
              <span className="text-muted">{t('scene_signals')}: </span>
              {Object.entries(scene.signals).map(([k, v]) => `${k} ${signalText(v)}`).join(' · ')}
            </div>
            {scene.reason && <div className="text-sm text-muted">{scene.reason}</div>}
            {scene.blank_pending && <div className="text-sm text-yellow-400">{t('scene_blank_pending')}</div>}
            {(scene.state === 'pending_review' || scene.state === 'active') && (
              <div className="flex gap-2">
                <button className="btn-primary" disabled={busy === scene.id} onClick={() => decide(scene, true)}>
                  {t('scene_approve')}
                </button>
                <button className="btn-danger" disabled={busy === scene.id} onClick={() => decide(scene, false)}>
                  {t('scene_reject')}
                </button>
              </div>
            )}
          </li>
        ))}
      </ul>

      {thresholds && (
        <section className="bg-plex-card rounded p-3 space-y-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">{t('scene_thresholds')}</h2>
          <p className="text-sm text-muted">{t('scene_thresholds_help')}</p>
          <table className="text-sm">
            <thead>
              <tr className="text-muted">
                <th className="text-start pe-4" />
                <th className="text-start pe-4">{t('scene_auto')}</th>
                <th className="text-start">{t('scene_review')}</th>
              </tr>
            </thead>
            <tbody>
              {SEVERITIES.map(sev => (
                <tr key={sev}>
                  <td className="pe-4 py-1">{sev === 'sexual_assault' ? t('scene_assault') : sev}</td>
                  <td className="pe-4 py-1">
                    {sev !== 'sexual_assault' && (
                      <input
                        type="number" min={0} max={1} step={0.05} aria-label={`${sev} ${t('scene_auto')}`}
                        className="w-24 px-2 py-1 bg-hayaa-darker border border-hayaa-border rounded-lg text-sm text-gray-100 focus:border-hayaa-gold/60" value={thresholds[sev]?.auto ?? ''}
                        onChange={e => setValue(sev, 'auto', e.target.value)}
                      />
                    )}
                  </td>
                  <td className="py-1">
                    <input
                      type="number" min={0} max={1} step={0.05} aria-label={`${sev} ${t('scene_review')}`}
                      className="w-24 px-2 py-1 bg-hayaa-darker border border-hayaa-border rounded-lg text-sm text-gray-100 focus:border-hayaa-gold/60" value={thresholds[sev]?.review ?? ''}
                      onChange={e => setValue(sev, 'review', e.target.value)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <button className="btn-outline" onClick={saveThresholds}>{t('scene_save_thresholds')}</button>
        </section>
      )}
    </div>
  )
}
