import type { ReactNode } from "react";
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
  footer,
}: {
  title: ReactNode;
  sub?: ReactNode;
  onClose: () => void;
  children: ReactNode;
  wide?: boolean;
  footer?: ReactNode;
}) {
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal${wide ? " wide" : ""}`} role="dialog" aria-modal="true">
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
