import { useState } from 'react'
import { api } from '../api/client'
import { toast } from './Toast'
import { useT } from '../i18n'

interface SweepSample {
  plex_guid: string
  title: string
  content_rating: string
  year: number | null
  excluded: number
  restored: number
}

interface SweepResult {
  dry_run: boolean
  segments_checked: number
  segments_changed: number
  titles_changed: number
  by_state: { rating: number; not_corroborated: number; parents_guide: number; restored: number }
  samples: SweepSample[]
}

const inputCls = 'px-3 py-2 bg-hayaa-darker border border-hayaa-border rounded-lg text-sm text-gray-100 focus:border-hayaa-gold/60 transition-colors'

/**
 * Nudity gate settings: the ratings excluded from nudity scanning and filtering, the year before
 * which PG is still scanned, and the sweep that applies the gate to segments already stored (a dry
 * run first, then the real run; undo puts everything back). The sweep reads the saved settings, so
 * the list and year are saved with the rest of the page first.
 */
export default function NudityGateCard({ excluded, year, onExcluded, onYear }: {
  excluded: string
  year: string
  onExcluded: (json: string) => void
  onYear: (year: string) => void
}) {
  const { t } = useT()
  const [result, setResult] = useState<SweepResult | null>(null)
  const [busy, setBusy] = useState(false)
  const list: string[] = (() => { try { return JSON.parse(excluded) } catch { return [] } })()

  const run = async (dryRun: boolean) => {
    setBusy(true)
    try {
      const res = await api.post<SweepResult>('/api/settings/nudity-gate/sweep', { dry_run: dryRun })
      setResult(res)
      if (!dryRun) toast.success(t('gate_applied', { count: res.segments_changed }))
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    } finally {
      setBusy(false)
    }
  }

  const undo = async () => {
    setBusy(true)
    try {
      const res = await api.post<{ restored: number }>('/api/settings/nudity-gate/undo', {})
      setResult(null)
      toast.success(t('gate_undone', { count: res.restored }))
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      <label className="block text-sm">
        <span className="text-gray-300">{t('gate_excluded_ratings')}</span>
        <input
          className={`${inputCls} w-full mt-1`}
          value={list.join(', ')}
          onChange={e => onExcluded(JSON.stringify(e.target.value.split(',').map(s => s.trim()).filter(Boolean)))}
        />
      </label>
      <label className="block text-sm">
        <span className="text-gray-300">{t('gate_pg_year')}</span>
        <input type="number" min={1900} max={2100} className={`${inputCls} w-32 mt-1 block`} value={year} onChange={e => onYear(e.target.value)} />
      </label>
      <p className="text-xs text-muted">{t('gate_rules')}</p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-outline" disabled={busy} onClick={() => run(true)}>{t('gate_dry_run')}</button>
        <button type="button" className="btn-primary" disabled={busy || !result?.dry_run} onClick={() => run(false)}>{t('gate_apply')}</button>
        <button type="button" className="btn-danger" disabled={busy} onClick={undo}>{t('gate_undo')}</button>
      </div>
      {result && (
        <div className="text-sm space-y-2">
          <p>
            {t(result.dry_run ? 'gate_would_change' : 'gate_changed', {
              count: result.segments_changed, titles: result.titles_changed, checked: result.segments_checked,
            })}
          </p>
          <p className="text-muted">
            {t('gate_by_state', {
              rating: result.by_state.rating, uncorroborated: result.by_state.not_corroborated,
              guide: result.by_state.parents_guide, restored: result.by_state.restored,
            })}
          </p>
          {result.samples.length > 0 && (
            <ul className="text-xs text-gray-400 space-y-0.5">
              {result.samples.map(s => (
                <li key={s.plex_guid}>
                  {s.title}{s.year ? ` (${s.year})` : ''} · {s.content_rating || t('settings_unrated_plex')} · −{s.excluded} / +{s.restored}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
