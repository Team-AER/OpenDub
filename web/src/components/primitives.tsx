// Shared UI primitives. Keep these tiny, consistent, and dependency-free.
import type { ButtonHTMLAttributes, CSSProperties, ReactNode } from 'react'
import { useId, useLayoutEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { Icon } from './Icon'

export function Button({
  children, onClick, variant = 'default', disabled, title, style, autoFocus, className = '', ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'default' | 'primary' | 'ok' | 'ghost' | 'danger'
}) {
  const colors: Record<string, CSSProperties> = {
    default: { background: 'transparent', border: '1px solid var(--border-strong)', color: 'var(--text)' },
    primary: { background: 'var(--accent)', border: '1px solid var(--accent)', color: 'var(--accent-ink)', fontWeight: 600 },
    ok: { background: 'var(--ok)', border: '1px solid var(--ok)', color: 'var(--ok-ink)', fontWeight: 600 },
    ghost: { background: 'transparent', border: '1px solid transparent', color: 'var(--text-dim)' },
    danger: { background: 'transparent', border: '1px solid var(--border-strong)', color: 'var(--err)' },
  }
  return (
    <button
      type="button"
      {...props}
      className={`od-button od-button--${variant} ${className}`}
      onClick={onClick}
      disabled={disabled}
      title={title}
      autoFocus={autoFocus}
      data-modal-autofocus={autoFocus || undefined}
      style={{
        display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 8,
        minHeight: 36, padding: '0 14px',
        borderRadius: 'var(--r-md)', cursor: disabled ? 'not-allowed' : 'pointer',
        fontSize: 13, fontWeight: 500,
        opacity: disabled ? 0.5 : 1, whiteSpace: 'nowrap', userSelect: 'none',
        ...colors[variant], ...style,
      }}
    >
      {children}
    </button>
  )
}

export function Select({
  value, onChange, options, disabled, style,
}: {
  value: string
  onChange: (v: string) => void
  options: { value: string; label: string; disabled?: boolean }[]
  disabled?: boolean
  style?: CSSProperties
}) {
  return (
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      disabled={disabled}
      style={{
        background: 'var(--bg-raised)', border: '1px solid var(--border-strong)',
        borderRadius: 'var(--r-md)', padding: '0 10px', minHeight: 38, fontSize: 13, cursor: 'pointer',
        width: '100%', ...style,
      }}
    >
      {options.map((o) => (
        <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>
      ))}
    </select>
  )
}

export function Field({ label, help, children }: { label: string; help?: string; children: ReactNode }) {
  return (
    <label style={{ display: 'block', marginBottom: 12 }}>
      <div className="eyebrow" style={{ marginBottom: 6 }}>{label}</div>
      {children}
      {help && <div style={{ fontSize: 12, color: 'var(--text-dim)', marginTop: 5 }}>{help}</div>}
    </label>
  )
}

export function TextInput({
  value, onChange, type = 'text', placeholder, disabled, onBlur, style,
}: {
  value: string
  onChange: (v: string) => void
  type?: string
  placeholder?: string
  disabled?: boolean
  onBlur?: () => void
  style?: CSSProperties
}) {
  return (
    <input
      type={type}
      value={value}
      placeholder={placeholder}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value)}
      onBlur={onBlur}
      style={{
        background: 'var(--bg)', border: '1px solid var(--border-strong)', borderRadius: 'var(--r-md)',
        padding: '0 11px', minHeight: 38, fontSize: 13, width: '100%', ...style,
      }}
    />
  )
}

export function Checkbox({ checked, onChange, label, disabled, title }: {
  checked: boolean
  onChange: (checked: boolean) => void
  label: ReactNode
  disabled?: boolean
  title?: string
}) {
  return (
    <label
      title={title}
      style={{
        display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, padding: '6px 0',
        cursor: disabled ? 'not-allowed' : 'pointer', opacity: disabled ? 0.5 : 1,
      }}
    >
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        style={{ width: 16, height: 16, accentColor: 'var(--accent)', cursor: 'inherit', flexShrink: 0 }}
      />
      <span>{label}</span>
    </label>
  )
}

export function Badge({ children, color = 'var(--text-dim)', bg }: {
  children: ReactNode; color?: string; bg?: string
}) {
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 4, padding: '1px 8px',
      borderRadius: 999, fontSize: 11, fontWeight: 500, color,
      background: bg ?? 'var(--bg-overlay)', border: '1px solid var(--border)',
    }}>
      {children}
    </span>
  )
}

export function ProgressBar({ value, color = 'var(--accent)' }: { value: number; color?: string }) {
  return (
    <div style={{ height: 3, background: 'var(--border)', borderRadius: 2, overflow: 'hidden' }}>
      <div style={{
        height: '100%', borderRadius: 2, width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%`,
        background: color, transition: 'width 300ms ease-out',
      }} />
    </div>
  )
}

export function Spinner({ size = 14 }: { size?: number }) {
  return (
    <div style={{
      width: size, height: size, borderRadius: '50%',
      border: '2px solid var(--border-strong)', borderTopColor: 'var(--accent)',
      animation: 'od-spin 700ms linear infinite',
    }} />
  )
}

const modalStack: HTMLElement[] = []

export function Modal({ title, onClose, children, width = 440 }: {
  title: string; onClose: () => void; children: ReactNode; width?: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const overlayRef = useRef<HTMLDivElement>(null)
  // Capture before React applies a child's autoFocus during commit.
  const returnFocusRef = useRef(document.activeElement instanceof HTMLElement ? document.activeElement : null)
  const closeRef = useRef(onClose)
  closeRef.current = onClose
  const titleId = useId()
  useLayoutEffect(() => {
    const dialog = ref.current
    const overlay = overlayRef.current
    if (!dialog || !overlay) return
    const previous = returnFocusRef.current
    const background = [...document.body.children]
      .filter((element): element is HTMLElement => element instanceof HTMLElement && element !== overlay)
      .map((element) => ({ element, wasInert: element.hasAttribute('inert') }))
    background.forEach(({ element }) => element.setAttribute('inert', ''))
    modalStack.push(dialog)

    const focusable = () => [...dialog.querySelectorAll<HTMLElement>(
      'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])',
    )].filter((element) => !element.closest('[hidden], [inert]')
      && getComputedStyle(element).display !== 'none' && getComputedStyle(element).visibility !== 'hidden')
    const focusStart = () => (dialog.querySelector<HTMLElement>('[data-modal-autofocus]')
      ?? focusable().find((element) => element.matches('input, textarea, select')) ?? focusable()[0] ?? dialog).focus()
    const isTop = () => modalStack[modalStack.length - 1] === dialog
    const onKey = (event: KeyboardEvent) => {
      if (!isTop()) return
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        closeRef.current()
      } else if (event.key === 'Tab') {
        const items = focusable()
        const first = items[0] ?? dialog
        const last = items[items.length - 1] ?? dialog
        if (!dialog.contains(document.activeElement) || (event.shiftKey && document.activeElement === first)
          || (!event.shiftKey && document.activeElement === last) || items.length === 0) {
          event.preventDefault()
          ;(event.shiftKey ? last : first).focus()
        }
        event.stopPropagation()
      }
    }
    const onFocus = (event: FocusEvent) => {
      if (isTop() && event.target instanceof Node && !dialog.contains(event.target)) focusStart()
    }
    document.addEventListener('keydown', onKey, true)
    document.addEventListener('focusin', onFocus, true)
    focusStart()
    return () => {
      document.removeEventListener('keydown', onKey, true)
      document.removeEventListener('focusin', onFocus, true)
      modalStack.splice(modalStack.indexOf(dialog), 1)
      background.forEach(({ element, wasInert }) => { if (!wasInert) element.removeAttribute('inert') })
      if (previous?.isConnected && !previous.closest('[inert]')) previous.focus()
    }
  }, [])
  // Portal to <body>: a transformed ancestor (e.g. a hovered project card) becomes the containing
  // block for `position: fixed` and would trap the overlay inside it. React still bubbles portal
  // events up the component tree, so stop clicks here too — or Cancel also clicks that card.
  return createPortal(
    <div
      ref={overlayRef}
      className="od-modal-backdrop"
      onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      style={{
        position: 'fixed', inset: 0, background: 'rgb(8 4 20 / 0.62)', zIndex: 100,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
      }}
    >
      <div ref={ref} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} className="od-modal" style={{
        width, maxWidth: '92vw', maxHeight: '86vh', overflow: 'auto',
        background: 'var(--bg-raised)', border: '1px solid var(--border-strong)',
        borderRadius: 'var(--r-lg)', boxShadow: 'var(--shadow)',
      }}>
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '14px 18px', borderBottom: '1px solid var(--border)',
        }}>
          <div id={titleId} className="serif" style={{ fontSize: 26, lineHeight: 1.1 }}>{title}</div>
          <Button variant="ghost" onClick={onClose} title="Close" aria-label="Close dialog" style={{ padding: '0 8px' }}><Icon name="close" /></Button>
        </div>
        <div style={{ padding: 18 }}>{children}</div>
      </div>
    </div>,
    document.body,
  )
}
