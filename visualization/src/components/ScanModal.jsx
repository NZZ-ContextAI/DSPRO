import { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';

// Original-Scan als Popup in der Seite. Der PDF-Viewer des Browsers im iframe
// übernimmt Zoomen und Scrollen.
export default function ScanModal({ src, title, th, dark, closeLabel, newTabLabel, onClose }) {
  const closeRef = useRef(null);

  useEffect(() => {
    // Capture-Phase und stopImmediatePropagation: Esc schliesst nur das Popup, nicht auch die Suche (App.jsx).
    const onKey = e => { if (e.key === 'Escape') { e.stopImmediatePropagation(); onClose(); } };
    window.addEventListener('keydown', onKey, true);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();
    return () => {
      window.removeEventListener('keydown', onKey, true);
      document.body.style.overflow = prevOverflow;
    };
  }, [onClose]);

  return createPortal(
    <div
      onClick={onClose}
      style={{ position: 'fixed', inset: 0, zIndex: 1000, background: 'rgba(0,0,0,0.6)', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="fade-up"
        onClick={e => e.stopPropagation()}
        style={{ width: 'min(1100px, 100%)', height: '100%', maxHeight: 'calc(100vh - 48px)', display: 'flex', flexDirection: 'column', background: th.bg ?? (dark ? '#111' : '#fff'), border: `1px solid ${th.border}`, boxShadow: '0 20px 60px rgba(0,0,0,0.35)' }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '10px 14px', borderBottom: `1px solid ${th.border}` }}>
          <span style={{ flex: 1, minWidth: 0, fontSize: 13, fontWeight: 600, color: th.text, fontFamily: 'Inter,sans-serif', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {title}
          </span>
          <a
            href={src}
            target="_blank"
            rel="noopener noreferrer"
            style={{ fontSize: 11, fontWeight: 600, color: th.accent, fontFamily: 'Inter,sans-serif', whiteSpace: 'nowrap' }}
          >
            {newTabLabel} ↗
          </a>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label={closeLabel}
            title={closeLabel}
            style={{ border: `1px solid ${th.border}`, background: 'transparent', color: th.text, width: 30, height: 30, fontSize: 16, lineHeight: 1, cursor: 'pointer' }}
          >
            ✕
          </button>
        </div>
        <iframe
          src={src}
          title={title}
          style={{ flex: 1, width: '100%', border: 0, background: '#525659' }}
        />
      </div>
    </div>,
    document.body
  );
}
