import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { toast } from '../components/Toast'
import SegmentPlayer from '../components/SegmentPlayer'
import { useT } from '../i18n'

interface Line {
  id: number
  plex_guid: string
  title: string
  start_ms: number
  end_ms: number
  labels: string
  severity: string
  cue_text: string
}

interface ReviewResponse {
  total: number
  lines: Line[]
  word_timing: boolean
}

// The preview clip starts this long before the line (segments.py PREVIEW_PAD_MS), so a time read
// off the clip's playhead converts back to film time.
const PREVIEW_PAD_MS = 5000

function clock(ms: number): string {
  const s = Math.max(0, ms) / 1000
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const sec = (s % 60).toFixed(1).padStart(4, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`
}

/**
 * Language lines word timing could not place. Each is played (the line plus five seconds either
 * side); the reviewer marks where the word starts and ends from the playhead and saves it, or
 * dismisses the line as not a swear. Until a line is placed or dismissed its title's filtering
 * counts as not available.
 */
export default function LanguageReview() {
  const { t } = useT()
  const [data, setData] = useState<ReviewResponse | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const [marks, setMarks] = useState<{ start?: number; end?: number }>({})
  const holder = useRef<HTMLDivElement>(null)

  const load = useCallback(async () => {
    try {
      setData(await api.get<ReviewResponse>('/api/language/review'))
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }, [t])

  useEffect(() => { load() }, [load])

  const playhead = (line: Line): number | undefined => {
    const video = holder.current?.querySelector('video')
    if (!video) return undefined
    return Math.round(Math.max(line.start_ms - PREVIEW_PAD_MS, 0) + video.currentTime * 1000)
  }

  const save = async (line: Line) => {
    if (marks.start === undefined || marks.end === undefined || marks.end <= marks.start) {
      toast.error(t('review_marks_needed'))
      return
    }
    try {
      await api.post(`/api/language/review/${line.id}/place`, { start_ms: marks.start, end_ms: marks.end })
      toast.success(t('review_saved'))
      setOpen(null)
      setMarks({})
      load()
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }

  const dismiss = async (line: Line) => {
    try {
      await api.post(`/api/segments/${line.id}/false-positive`, { false_positive: true })
      setOpen(null)
      load()
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }

  const retry = async () => {
    try {
      const res = await api.post<{ queued: number }>('/api/language/review/retry', {})
      toast.success(t('review_retry_queued', { count: res.queued }))
      load()
    } catch (err: any) {
      toast.error(err.message || t('common_unknown_error'))
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-4">
        <h1 className="text-2xl font-bold">{t('review_title')}</h1>
        {!!data?.total && <button className="btn-outline" onClick={retry}>{t('review_retry_all')}</button>}
      </div>
      <p className="text-muted text-sm">{t('review_intro')}</p>
      {data && !data.word_timing && <p className="text-sm text-red-400">{t('review_no_whisper')}</p>}
      {data && data.total === 0 && <p className="text-muted">{t('review_empty')}</p>}
      <ul className="space-y-2">
        {data?.lines.map(line => (
          <li key={line.id} className="bg-plex-card rounded p-3 space-y-2">
            <button className="w-full text-left" onClick={() => { setOpen(open === line.id ? null : line.id); setMarks({}) }}>
              <div className="flex justify-between gap-4">
                <span className="font-medium">{line.title}</span>
                <span className="text-muted text-sm">{clock(line.start_ms)} · {line.labels}</span>
              </div>
              <div className="text-sm text-gray-400">“{line.cue_text || line.labels}”</div>
            </button>
            {open === line.id && (
              <div className="space-y-2" ref={holder}>
                <SegmentPlayer segmentId={line.id} autoPlay className="max-h-[50vh]" />
                <div className="flex flex-wrap items-center gap-2 text-sm">
                  <button className="btn-outline" onClick={() => setMarks(m => ({ ...m, start: playhead(line) }))}>
                    {t('review_mark_start')}{marks.start !== undefined ? ` ${clock(marks.start)}` : ''}
                  </button>
                  <button className="btn-outline" onClick={() => setMarks(m => ({ ...m, end: playhead(line) }))}>
                    {t('review_mark_end')}{marks.end !== undefined ? ` ${clock(marks.end)}` : ''}
                  </button>
                  <button className="btn-primary" onClick={() => save(line)}>{t('review_mute_word')}</button>
                  <button className="btn-danger" onClick={() => dismiss(line)}>{t('review_not_swear')}</button>
                </div>
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}
