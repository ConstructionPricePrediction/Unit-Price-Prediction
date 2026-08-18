import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'

type Action = 'estimate' | 'clarify' | 'refuse'
type EstimateBasis = 'model' | 'historical_planning'

interface Slots {
  state: string | null
  item: string | null
  quantity: number | null
  unit: string | null
  location: string | null
  location_label: string | null
  county: string | null
  letting_date: string | null
}

interface Estimate {
  nearby_estimate_id: string | null
  unit_price: number
  low_estimate: number
  high_estimate: number
  unit: string
  quantity: number | null
  total: number | null
  total_low: number | null
  total_high: number | null
  item: string | null
  state: string | null
  location: string | null
  location_label: string | null
  assumption: string | null
  typical_low: number | null
  typical_median: number | null
  typical_high: number | null
  qty_min: number | null
  qty_max: number | null
  warning: string | null
  estimate_basis: EstimateBasis
}

interface NearbyAlternative {
  location: string
  location_label: string
  unit_price: number
  low_estimate: number
  high_estimate: number
  unit: string
  total: number | null
  savings_per_unit: number
  total_savings_before_moving_costs: number | null
  savings_percent: number
}

interface NearbyResponse {
  estimate_id: string
  origin_location: string
  location_label: string
  warning: string
  alternatives: NearbyAlternative[]
}

interface ChatResponse {
  session_id: string
  action: Action
  reply: string
  slots: Slots
  missing: string | null
  estimate?: Estimate
  question?: string
  reason?: string
  help_url?: string
  help_label?: string
}

interface Message {
  id: number
  role: 'user' | 'assistant'
  text: string
  action?: Action
  estimate?: Estimate
  missing?: string | null
  helpUrl?: string
  helpLabel?: string
  nearby?: NearbyResponse
  nearbyLoading?: boolean
  nearbyError?: string
}

type Health = 'loading' | 'ready' | 'error' | 'offline'

const money = (n: number | null | undefined) =>
  n == null
    ? '—'
    : new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: n >= 1000 ? 0 : 2,
      }).format(n)

const SLOT_META: {
  key: keyof Slots
  label: string
  match: string[]
  Icon: () => React.ReactElement
}[] = [
  { key: 'state', label: 'State', match: ['state'], Icon: MapIcon },
  { key: 'item', label: 'Bid item', match: ['item'], Icon: ItemIcon },
  { key: 'quantity', label: 'Quantity', match: ['quantity'], Icon: HashIcon },
  { key: 'unit', label: 'Unit', match: ['unit'], Icon: RulerIcon },
  { key: 'location', label: 'District / region', match: ['district', 'region'], Icon: PinIcon },
  { key: 'letting_date', label: 'Letting month', match: ['letting_date'], Icon: CalendarIcon },
]

const EMPTY_SLOTS: Slots = {
  state: null,
  item: null,
  quantity: null,
  unit: null,
  location: null,
  location_label: null,
  county: null,
  letting_date: null,
}

function newSessionId() {
  return Math.random().toString(36).slice(2) + Date.now().toString(36)
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [slots, setSlots] = useState<Slots>(EMPTY_SLOTS)
  const [asking, setAsking] = useState<string | null>(null)
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [health, setHealth] = useState<Health>('loading')
  const [atBottom, setAtBottom] = useState(true)
  const sessionId = useRef(newSessionId())
  const nextId = useRef(1)
  const scrollRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  function scrollToBottom(behavior: ScrollBehavior = 'smooth') {
    const el = scrollRef.current
    if (el) el.scrollTo({ top: el.scrollHeight, behavior })
    setAtBottom(true)
  }

  function onMessagesScroll() {
    const el = scrollRef.current
    if (!el) return
    setAtBottom(el.scrollHeight - el.scrollTop - el.clientHeight < 80)
  }

  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const res = await fetch('/api/health')
        const data = await res.json()
        if (!active) return
        setHealth(data.status === 'ready' ? 'ready' : data.status === 'error' ? 'error' : 'loading')
        if (data.status === 'ready' || data.status === 'error') return
      } catch {
        if (active) setHealth('offline')
      }
      if (active) setTimeout(poll, 1500)
    }
    poll()
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (atBottom) scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, sending, atBottom])

  const ready = health === 'ready'
  const filledCount = useMemo(
    () => SLOT_META.filter((m) => slots[m.key] != null && slots[m.key] !== '').length,
    [slots],
  )

  async function send(text: string) {
    const trimmed = text.trim()
    if (!trimmed || sending || !ready) return
    setInput('')
    setMessages((prev) => [...prev, { id: nextId.current++, role: 'user', text: trimmed }])
    setAtBottom(true) // sending your own message always jumps to the latest
    setSending(true)
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId.current, message: trimmed }),
      })
      const data: ChatResponse = await res.json()
      if (!res.ok) {
        throw new Error((data as unknown as { error?: string }).error || 'Request failed')
      }
      setSlots(data.slots)
      setAsking(data.action === 'clarify' ? data.missing : null)
      setMessages((prev) => [
        ...prev,
        {
          id: nextId.current++,
          role: 'assistant',
          text: data.reply,
          action: data.action,
          estimate: data.estimate,
          missing: data.missing,
          helpUrl: data.help_url,
          helpLabel: data.help_label,
        },
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: nextId.current++,
          role: 'assistant',
          text:
            err instanceof Error
              ? `Something went wrong: ${err.message}`
              : 'Something went wrong reaching the estimator.',
          action: 'refuse',
        },
      ])
    } finally {
      setSending(false)
      inputRef.current?.focus()
    }
  }

  async function loadNearbyPrices(messageId: number, estimateId: string) {
    setMessages((prev) =>
      prev.map((message) =>
        message.id === messageId
          ? { ...message, nearbyLoading: true, nearbyError: undefined }
          : message,
      ),
    )
    try {
      const res = await fetch('/api/nearby-prices', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId.current, estimate_id: estimateId }),
      })
      const data = (await res.json()) as NearbyResponse & { error?: string }
      if (!res.ok) throw new Error(data.error || 'Nearby price comparison failed')
      setMessages((prev) =>
        prev.map((message) =>
          message.id === messageId
            ? { ...message, nearby: data, nearbyLoading: false, nearbyError: undefined }
            : message,
        ),
      )
    } catch (err) {
      setMessages((prev) =>
        prev.map((message) =>
          message.id === messageId
            ? {
                ...message,
                nearbyLoading: false,
                nearbyError:
                  err instanceof Error ? err.message : 'Nearby price comparison failed',
              }
            : message,
        ),
      )
    }
  }

  async function resetChat() {
    try {
      await fetch('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId.current }),
      })
    } catch {
      /* Continue with local reset. */
    }
    sessionId.current = newSessionId()
    setMessages([])
    setSlots(EMPTY_SLOTS)
    setAsking(null)
    setInput('')
    setAtBottom(true)
    inputRef.current?.focus()
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send(input)
    }
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-row">
            <HardHat />
            <h1>DOT Bid Intelligence</h1>
          </div>
          <p>Data-driven unit-price estimates for highway construction.</p>
        </div>

        <section className="panel">
          <div className="panel-head">
            <h2>What I know so far</h2>
            <span className="progress">{filledCount}/{SLOT_META.length}</span>
          </div>
          <ul className="slots">
            {SLOT_META.map((meta) => {
              const value = slots[meta.key]
              const filled = value != null && value !== ''
              const isAsking = asking != null && meta.match.includes(asking)
              const label =
                meta.key === 'location' && slots.location_label
                  ? slots.location_label.replace(/^\w/, (c) => c.toUpperCase())
                  : meta.label
              return (
                <li
                  key={meta.key}
                  className={`slot${filled ? ' filled' : ''}${isAsking ? ' asking' : ''}`}
                >
                  <span className="slot-icon">
                    <meta.Icon />
                  </span>
                  <span className="slot-label">{label}</span>
                  <span className="slot-value">
                    {filled ? String(value) : isAsking ? 'asking…' : 'not set'}
                  </span>
                </li>
              )
            })}
          </ul>
        </section>

        <div className="sidebar-foot">
          <StatusPill health={health} />
          <button className="ghost-btn" onClick={resetChat}>
            New chat
          </button>
        </div>
      </aside>

      <main className="chat">
        <div className="messages" ref={scrollRef} onScroll={onMessagesScroll}>
          {messages.length === 0 && <EmptyState ready={ready} />}
          {messages.map((m) =>
            m.role === 'user' ? (
              <div key={m.id} className="row user">
                <div className="bubble user-bubble">{m.text}</div>
              </div>
            ) : (
              <div key={m.id} className="row assistant">
                <div className="avatar">
                  <HardHat small />
                </div>
                <div className={`bubble assistant-bubble action-${m.action ?? 'clarify'}`}>
                  <p className="reply-text">{m.text}</p>
                  {m.helpUrl && (
                    <a
                      className="input-help-link"
                      href={m.helpUrl}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {m.helpLabel ?? 'Check source'} ↗
                    </a>
                  )}
                  {m.estimate && (
                    <EstimateCard
                      e={m.estimate}
                      nearby={m.nearby}
                      nearbyLoading={m.nearbyLoading}
                      nearbyError={m.nearbyError}
                      onLoadNearby={() => {
                        if (m.estimate?.nearby_estimate_id) {
                          loadNearbyPrices(m.id, m.estimate.nearby_estimate_id)
                        }
                      }}
                    />
                  )}
                </div>
              </div>
            ),
          )}
          {sending && (
            <div className="row assistant">
              <div className="avatar">
                <HardHat small />
              </div>
              <div className="bubble assistant-bubble typing">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          )}
        </div>

        {messages.length > 0 && !atBottom && (
          <button
            type="button"
            className="scroll-bottom"
            aria-label="Scroll to latest message"
            onClick={() => scrollToBottom('smooth')}
          >
            <ChevronDown />
          </button>
        )}

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            send(input)
          }}
        >
          <textarea
            ref={inputRef}
            value={input}
            rows={1}
            placeholder={
              ready
                ? asking
                  ? 'Answer the question above…'
                  : 'Ask about a state DOT bid-item price…'
                : 'Waiting for the model to warm up…'
            }
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={!ready || sending}
          />
          <button className="send-btn" type="submit" disabled={!ready || sending || !input.trim()}>
            <SendIcon />
          </button>
        </form>
      </main>
    </div>
  )
}

function EstimateCard({
  e,
  nearby,
  nearbyLoading,
  nearbyError,
  onLoadNearby,
}: {
  e: Estimate
  nearby?: NearbyResponse
  nearbyLoading?: boolean
  nearbyError?: string
  onLoadNearby: () => void
}) {
  const isPlanning = e.estimate_basis === 'historical_planning'
  const place = [e.state, e.location && `${e.location_label ?? ''} ${e.location}`.trim()]
    .filter(Boolean)
    .join(' · ')
  return (
    <div
      className={`estimate-card${e.warning ? ' has-warning' : ''}${isPlanning ? ' planning' : ''}`}
    >
      {(e.item || place) && (
        <div className="est-head">
          {e.item && <span className="est-item">{e.item}</span>}
          {place && <span className="est-place">{place}</span>}
        </div>
      )}
      {e.warning && (
        <div className="est-warn">
          <WarnIcon />
          <span>{e.warning}</span>
        </div>
      )}
      <div className="est-price">
        <span className="est-big">{money(e.unit_price)}</span>
        <span className="est-per">per {e.unit}</span>
        {isPlanning ? (
          <span className="est-flag">historical planning midpoint</span>
        ) : (
          e.warning && <span className="est-flag">model estimate · review advised</span>
        )}
      </div>
      <div className="est-range">
        <RangeBar low={e.low_estimate} high={e.high_estimate} mid={e.unit_price} />
        <div className="est-range-labels">
          <span>{money(e.low_estimate)}</span>
          <span className="est-range-tag">
            {isPlanning ? 'historical planning range' : 'likely range'}
          </span>
          <span>{money(e.high_estimate)}</span>
        </div>
      </div>
      {!isPlanning && e.typical_median != null && (
        <div className={`est-typical${e.warning ? ' emphasized' : ''}`}>
          <span className="est-typical-label">Typical awarded</span>
          <span className="est-typical-val">
            {money(e.typical_median)}
            <span className="est-typical-per"> / {e.unit}</span>
          </span>
          {e.typical_low != null && e.typical_high != null && (
            <span className="est-typical-band">
              {money(e.typical_low)}–{money(e.typical_high)}
            </span>
          )}
        </div>
      )}
      {isPlanning && e.total_low != null && e.total_high != null ? (
        <div className="est-total planning-total">
          Planning total range
          <strong>
            {money(e.total_low)}–{money(e.total_high)}
          </strong>
          <span className="est-total-sub">
            midpoint {money(e.total)} for {e.quantity?.toLocaleString()} {e.unit}
          </span>
        </div>
      ) : e.total != null ? (
        <div className="est-total">
          Estimated total
          <strong>{money(e.total)}</strong>
          <span className="est-total-sub">
            for {e.quantity?.toLocaleString()} {e.unit}
          </span>
        </div>
      ) : null}
      {e.assumption && (
        <div className="est-note">
          <InfoIcon />
          <span>{e.assumption}</span>
        </div>
      )}
      {e.nearby_estimate_id && !nearby && (
        <div className="nearby-action">
          <button
            type="button"
            className="nearby-btn"
            onClick={onLoadNearby}
            disabled={nearbyLoading}
          >
            <PinIcon />
            {nearbyLoading ? 'Checking nearby prices…' : 'Show cheaper nearby prices'}
          </button>
          {nearbyError && <span className="nearby-error">{nearbyError}</span>}
        </div>
      )}
      {nearby && <NearbyPrices comparison={nearby} />}
    </div>
  )
}

function NearbyPrices({ comparison }: { comparison: NearbyResponse }) {
  const label = comparison.location_label || 'location'
  return (
    <section className="nearby-results" aria-label="Cheaper nearby price predictions">
      <div className="nearby-head">
        <span>Cheaper nearby predictions</span>
        <span>vs. {comparison.origin_location}</span>
      </div>
      {comparison.alternatives.length > 0 ? (
        <div className="nearby-list">
          {comparison.alternatives.map((alternative) => (
            <div className="nearby-row" key={alternative.location}>
              <div className="nearby-place">
                <span>{label} {alternative.location}</span>
                <small>
                  likely range {money(alternative.low_estimate)}–{money(alternative.high_estimate)}
                </small>
              </div>
              <div className="nearby-price">
                <strong>{money(alternative.unit_price)}</strong>
                <small>per {alternative.unit}</small>
              </div>
              <div className="nearby-saving">
                <strong>{money(alternative.savings_per_unit)} less</strong>
                <small>{alternative.savings_percent}% before moving costs</small>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <p className="nearby-empty">No cheaper prediction was found in the nearby areas checked.</p>
      )}
      <div className="nearby-warning">
        <WarnIcon />
        <span>{comparison.warning}</span>
      </div>
    </section>
  )
}

function RangeBar({ low, high, mid }: { low: number; high: number; mid: number }) {
  const pct = high > low ? Math.min(100, Math.max(0, ((mid - low) / (high - low)) * 100)) : 50
  return (
    <div className="range-bar">
      <div className="range-track" />
      <div className="range-dot" style={{ left: `${pct}%` }} />
    </div>
  )
}

function EmptyState({ ready }: { ready: boolean }) {
  return (
    <div className="empty">
      <div className="empty-mark">
        <HardHat />
      </div>
      <h2>{ready ? 'Ask me for a unit price' : 'Warming up the estimator…'}</h2>
      <p>
        Describe a highway bid item in Texas, Kansas, Minnesota, Oregon, or Washington.
        I&apos;ll estimate its unit price and ask for any missing details.
      </p>
    </div>
  )
}

function StatusPill({ health }: { health: Health }) {
  const label =
    health === 'ready'
      ? 'Model ready'
      : health === 'loading'
        ? 'Warming up…'
        : health === 'offline'
          ? 'API offline'
          : 'Load error'
  return (
    <span className={`status-pill ${health}`}>
      <span className="dot" />
      {label}
    </span>
  )
}

function HardHat({ small }: { small?: boolean }) {
  const s = small ? 20 : 30
  return (
    <svg className="hardhat" width={s} height={s} viewBox="0 0 32 32" aria-hidden="true">
      <path d="M4 22h24v2.6a1.4 1.4 0 0 1-1.4 1.4H5.4A1.4 1.4 0 0 1 4 24.6V22z" fill="currentColor" />
      <path
        d="M16 6.6c-4.9 0-8.6 3.7-8.6 8.3V20.4h17.2V14.9C24.6 10.3 20.9 6.6 16 6.6z"
        fill="currentColor"
      />
      <rect x="14.4" y="4.6" width="3.2" height="6" rx="1.4" fill="currentColor" opacity="0.55" />
    </svg>
  )
}

const LINE = {
  width: 16,
  height: 16,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.6,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
} as const

function MapIcon() {
  return (
    <svg {...LINE}>
      <path d="M9 4L3.5 6.2v13.3L9 17.3l6 2.4 5.5-2.2V4.2L15 6.4 9 4z" />
      <path d="M9 4v13.3M15 6.4v13.3" />
    </svg>
  )
}

function ItemIcon() {
  return (
    <svg {...LINE}>
      <path d="M7.5 3.5l4 6.5h-8l4-6.5z" />
      <circle cx="16.8" cy="7" r="3.4" />
      <rect x="4" y="14" width="7" height="7" rx="1.2" />
      <rect x="13.4" y="14" width="7" height="7" rx="1.2" />
    </svg>
  )
}

function HashIcon() {
  return (
    <svg {...LINE}>
      <path d="M9.5 3.5L7.8 20.5M16.2 3.5l-1.7 17M4 9h16M3.4 15h16" />
    </svg>
  )
}

function RulerIcon() {
  return (
    <svg {...LINE}>
      <rect x="2.5" y="8" width="19" height="8" rx="1.4" />
      <path d="M7 8v3M11 8v4M15 8v3M19 8v4" />
    </svg>
  )
}

function PinIcon() {
  return (
    <svg {...LINE}>
      <path d="M12 21c4-4.4 6-7.6 6-10a6 6 0 1 0-12 0c0 2.4 2 5.6 6 10z" />
      <circle cx="12" cy="10.6" r="2.3" />
    </svg>
  )
}

function CalendarIcon() {
  return (
    <svg {...LINE}>
      <rect x="3.4" y="5" width="17.2" height="16" rx="2" />
      <path d="M3.4 10h17.2M8 3v4M16 3v4" />
    </svg>
  )
}

function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M4 12l15-7-4 7 4 7-15-7zm0 0h9"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  )
}

function InfoIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.7" />
      <path d="M12 11v5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      <circle cx="12" cy="7.6" r="1.1" fill="currentColor" />
    </svg>
  )
}

function ChevronDown() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M6 9l6 6 6-6"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

function WarnIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M12 3.5l9 15.5H3l9-15.5z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="M12 10v4" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      <circle cx="12" cy="16.7" r="1" fill="currentColor" />
    </svg>
  )
}
