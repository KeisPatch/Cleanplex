import { useEffect, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { api } from '../api/client'
import { useT } from '../i18n'
import { toast } from './Toast'

interface Sample {
  rating_key: string
  locked: boolean
  before: string
  after: string
}

interface CleanupStatus {
  running: boolean
  dry_run: boolean | null
  checked: number
  total: number
  with_block: number
  changed: number
  failed: number
  samples: Sample[]
  error: string | null
  finished: boolean
}

const POLL_MS = 2000
const MAX_POLL_MS = 3 * 60 * 60 * 1000 // a full library run is minutes, not hours; stop polling after 3 h

/**
 * Removes the scan report Hayaa wrote into Plex descriptions. A check comes first: it counts the
 * titles carrying the block and shows three before/after samples without writing anything.
 */
export default function PlexSummaryCleanup() {
  const { t } = useT()
  const [status, setStatus] = useState<CleanupStatus | null>(null)
  const [starting, setStarting] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const ctl = useRef<AbortController | null>(null)

  const stop = () => {
    if (timer.current) clearTimeout(timer.current)
    ctl.current?.abort()
  }

  const poll = (startedAt: number) => {
    stop()
    const controller = (ctl.current = new AbortController())
    api.get<CleanupStatus>('/api/settings/plex-summary-cleanup', { signal: controller.signal })
      .then(s => {
        setStatus(s)
        if (s.running && Date.now() - startedAt < MAX_POLL_MS) timer.current = setTimeout(() => poll(startedAt), POLL_MS)
      })
      .catch(() => { /* aborted or offline: the next button press polls again */ })
  }

  // Pick up a run already going (started before this page opened); stop polling on unmount.
  useEffect(() => {
    poll(Date.now())
    return stop
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once on mount; poll schedules itself
  }, [])

  const start = async (dryRun: boolean) => {
    setStarting(true)
    try {
      setStatus(await api.post<CleanupStatus>('/api/settings/plex-summary-cleanup', { dry_run: dryRun }))
      poll(Date.now())
    } catch {
      toast.error(t('plex_cleanup_failed'))
    } finally {
      setStarting(false)
    }
  }

  const running = !!status?.running
  const checkedOnce = status?.dry_run === true && status.finished

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={() => start(true)} disabled={running || starting} className="btn-outline text-sm">
          {(starting || (running && status?.dry_run)) && <Loader2 size={13} className="animate-spin" />}
          {t('plex_cleanup_check')}
        </button>
        <button type="button" onClick={() => start(false)} disabled={running || starting || !checkedOnce || !status?.with_block}
          className="btn-danger text-sm">
          {running && status?.dry_run === false && <Loader2 size={13} className="animate-spin" />}
          {t('plex_cleanup_run')}
        </button>
      </div>

      {status && (status.running || status.finished || status.error) && (
        <p className="text-sm text-gray-300" role="status">
          {status.error
            ? t('plex_cleanup_error', { error: status.error })
            : status.dry_run
              ? t('plex_cleanup_check_result', { found: status.with_block, checked: status.checked, total: status.total })
              : t('plex_cleanup_run_result', { changed: status.changed, failed: status.failed, checked: status.checked, total: status.total })}
        </p>
      )}

      {status?.dry_run && status.samples.length > 0 && (
        <div className="space-y-3">
          {status.samples.map(s => (
            <div key={s.rating_key} className="grid md:grid-cols-2 gap-2 text-xs">
              <div>
                <p className="text-muted mb-1">{t('plex_cleanup_before', { key: s.rating_key })}</p>
                <pre className="whitespace-pre-wrap p-2 rounded bg-black/25 border border-hayaa-border text-gray-300">{s.before}</pre>
              </div>
              <div>
                <p className="text-muted mb-1">{t('plex_cleanup_after')}</p>
                <pre className="whitespace-pre-wrap p-2 rounded bg-black/25 border border-hayaa-border text-gray-300">{s.after || t('plex_cleanup_empty')}</pre>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
