import { useEffect, useRef, type ReactNode } from "react";
import { Icon } from "./Icons";
import type { FitEstimate } from "../types";

export function StatusPill({
  kind = "",
  children,
}: {
  kind?: "" | "ok" | "warn" | "bad" | "accent";
  children: ReactNode;
}) {
  return <span className={`pill ${kind}`}>{children}</span>;
}

export function FitPill({ fit, short = false }: { fit: FitEstimate; short?: boolean }) {
  const kind =
    fit.tier === "great" ? "ok" : fit.tier === "good" ? "accent" : fit.tier === "offload" ? "warn" : "bad";
  return (
    <span className={`pill ${kind}`} title={`${fit.headline ? fit.headline + " — " : ""}${fit.detail ?? ""}`}>
      {short ? fit.label.replace(/^Runs /, "") : fit.label}
    </span>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
}: {
  label: ReactNode;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "warn" | "bad" | "ok";
}) {
  return (
    <div className={`stat${tone ? " " + tone : ""}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub ? <div className="stat-sub">{sub}</div> : null}
    </div>
  );
}

export function Empty({
  icon = "spark",
  title,
  body,
  hint,
  action,
}: {
  icon?: "spark" | "models" | "keys" | "extensions" | "disk" | "chat";
  title: ReactNode;
  body?: ReactNode;
  hint?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon name={icon} size={24} />
      </div>
      <h3>{title}</h3>
      {body || hint ? <p>{body ?? hint}</p> : null}
      {action ? <div style={{ marginTop: 14 }}>{action}</div> : null}
    </div>
  );
}

export function Skeleton({ rows, h }: { rows?: number; h?: number }) {
  if (h !== undefined) {
    return <div className="skeleton" style={{ height: h }} aria-hidden="true" />;
  }
  const n = rows ?? 3;
  return (
    <div className="stack" aria-hidden="true">
      {Array.from({ length: n }).map((_, i) => (
        <div
          className="skeleton"
          key={i}
          style={{ height: i === 0 ? 56 : 34, width: i === 0 ? "100%" : `${70 + ((i * 13) % 25)}%` }}
        />
      ))}
    </div>
  );
}

export function Modal({
  title,
  sub,
  onClose,
  children,
  wide = false,
  narrow = false,
  footer,
}: {
  title: ReactNode;
  sub?: ReactNode;
  onClose: () => void;
  children: ReactNode;
  wide?: boolean;
  narrow?: boolean;
  footer?: ReactNode;
}) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const boxRef = useRef<HTMLDivElement>(null);

  // Escape closes the top-most dialog; focus moves into the dialog so keyboard
  // users start inside it instead of behind the backdrop.
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeRef.current();
      }
    };
    window.addEventListener("keydown", onKey, true);
    const t = window.setTimeout(() => {
      const el = boxRef.current;
      if (el && !el.contains(document.activeElement)) el.focus();
    }, 0);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.clearTimeout(t);
      if (prev && typeof prev.focus === "function" && document.contains(prev)) prev.focus();
    };
  }, []);

  return (
    <div
      className="modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={boxRef}
        className={`modal${wide ? " wide" : ""}${narrow ? " narrow" : ""}`}
        role="dialog"
        aria-modal="true"
        tabIndex={-1}
      >
        <div className="modal-head">
          <div style={{ minWidth: 0 }}>
            <h3>{title}</h3>
            {sub ? (
              <div className="small muted" style={{ marginTop: 2 }}>
                {sub}
              </div>
            ) : null}
          </div>
          <button className="btn ghost icon x" onClick={onClose} aria-label="Close">
            <Icon name="x" />
          </button>
        </div>
        <div className="modal-body">{children}</div>
        {footer ? <div className="modal-foot">{footer}</div> : null}
      </div>
    </div>
  );
}

/**
 * In-app replacement for window.confirm (which blocks the Tauri webview and
 * cannot be styled). Escape and backdrop cancel; the confirm button supports a
 * busy label so destructive actions do not double-fire.
 */
export function ConfirmDialog({
  title,
  body,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  danger = false,
  busy = false,
  onCancel,
  onConfirm,
}: {
  title: ReactNode;
  body?: ReactNode;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return (
    <Modal
      narrow
      title={title}
      onClose={() => {
        if (!busy) onCancel();
      }}
      footer={
        <>
          <button className="btn ghost" onClick={onCancel} disabled={busy}>
            {cancelLabel}
          </button>
          <button className={`btn${danger ? " danger" : " primary"}`} onClick={onConfirm} disabled={busy} autoFocus>
            {busy ? "Working…" : confirmLabel}
          </button>
        </>
      }
    >
      {body ? (
        <p className="small" style={{ margin: 0, color: "var(--text-2)", lineHeight: 1.55 }}>
          {body}
        </p>
      ) : null}
    </Modal>
  );
}

export function SectionTitle({
  title,
  sub,
  children,
  right,
}: {
  title?: ReactNode;
  sub?: ReactNode;
  children?: ReactNode;
  right?: ReactNode;
}) {
  return (
    <div className="row between" style={{ margin: "4px 0 12px", alignItems: "flex-start" }}>
      <div style={{ minWidth: 0 }}>
        <h2 className="section-title">{title ?? children}</h2>
        {sub ? <div className="section-sub">{sub}</div> : null}
      </div>
      {right}
    </div>
  );
}

/**
 * Accessible gradient progress bar with a sheen animation while work is in
 * flight. `value` is a 0–100 percentage; the numeric label is rendered beside
 * the track unless `showPct` is false (for compact contexts).
 */
export function ProgressBar({
  value,
  label,
  size = "md",
  showPct = true,
}: {
  value: number;
  label?: string;
  size?: "sm" | "md";
  showPct?: boolean;
}) {
  const pct = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 0));
  return (
    <div className={`progress ${size}`}>
      <div
        className="progress-track"
        role="progressbar"
        aria-label={label ?? "Progress"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct)}
      >
        <span
          className={`progress-fill${pct >= 100 ? " done" : ""}`}
          style={{ width: `${pct <= 0 ? 0 : Math.max(3, pct)}%` }}
        />
      </div>
      {showPct ? <span className="progress-pct mono">{Math.round(pct)}%</span> : null}
    </div>
  );
}
