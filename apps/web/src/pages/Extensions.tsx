import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { Extension } from "../types";
import { cx } from "../lib";
import { ConfirmDialog, Empty, Modal, SectionTitle, Skeleton } from "../components/Ui";
import type { AppCtx } from "../App";
import { errText } from "./Models";

const KINDS: { id: Extension["kind"]; label: string; blurb: string }[] = [
  { id: "feature", label: "Feature", blurb: "Toggles or adds a capability to the workspace (e.g. auto-title, prompt library)." },
  { id: "mcp", label: "MCP server", blurb: "Model Context Protocol server manifest the daemon can hand to agents." },
  { id: "skill", label: "Skill", blurb: "Reusable instruction pack a local agent can load when a task matches." },
  { id: "tool", label: "Tool", blurb: "A local command or HTTP tool description agents may call with approval." },
];

const EMPTY_FORM = {
  id: "",
  kind: "skill" as Extension["kind"],
  name: "",
  description: "",
  source: "local",
  version: "",
  config: "{}",
  enabled: true,
};

export default function ExtensionsPage({ ctx }: { ctx: AppCtx }) {
  const [items, setItems] = useState<Extension[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(false);
  const [form, setForm] = useState({ ...EMPTY_FORM });
  const [formErr, setFormErr] = useState<string | null>(null);
  const [filter, setFilter] = useState<Extension["kind"] | "all">("all");
  const [removeTarget, setRemoveTarget] = useState<Extension | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await api.extensions();
      setItems(res.extensions);
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setLoading(false);
    }
  }, [ctx]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const toggle = async (ext: Extension) => {
    setBusy(ext.id);
    // optimistic
    setItems((prev) => prev.map((e) => (e.id === ext.id ? { ...e, enabled: !e.enabled } : e)));
    try {
      const res = await api.toggleExtension(ext.id, !ext.enabled);
      setItems((prev) => prev.map((e) => (e.id === ext.id ? res.extension : e)));
      window.dispatchEvent(new Event("meowai-tools-changed"));
    } catch (e) {
      setItems((prev) => prev.map((it) => (it.id === ext.id ? ext : it)));
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(null);
    }
  };

  const remove = async (ext: Extension) => {
    setBusy(ext.id);
    try {
      await api.deleteExtension(ext.id);
      setItems((prev) => prev.filter((e) => e.id !== ext.id));
      window.dispatchEvent(new Event("meowai-tools-changed"));
      setRemoveTarget(null);
      ctx.toast("Extension removed.", "ok");
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(null);
    }
  };

  const startAdd = () => {
    setForm({ ...EMPTY_FORM });
    setFormErr(null);
    setFormOpen(true);
  };

  const startEdit = (ext: Extension) => {
    setForm({
      id: ext.id,
      kind: ext.kind,
      name: ext.name,
      description: ext.description,
      source: ext.source,
      version: ext.version ?? "",
      config: safeStringify(ext.config),
      enabled: ext.enabled,
    });
    setFormErr(null);
    setFormOpen(true);
  };

  const submit = async () => {
    const name = form.name.trim();
    if (!name) {
      setFormErr("Give the extension a short, unique name.");
      return;
    }
    let config: unknown = {};
    try {
      config = form.config.trim() ? JSON.parse(form.config) : {};
    } catch {
      setFormErr("Config must be valid JSON (an object, string, or array).");
      return;
    }
    setBusy("form");
    try {
      const res = await api.saveExtension({
        id: form.id || undefined,
        kind: form.kind,
        name,
        description: form.description.trim(),
        source: form.source.trim() || "local",
        version: form.version.trim() || null,
        config,
        enabled: form.enabled,
      });
      setItems((prev) => {
        const exists = prev.some((e) => e.id === res.extension.id);
        return exists ? prev.map((e) => (e.id === res.extension.id ? res.extension : e)) : [...prev, res.extension];
      });
      window.dispatchEvent(new Event("meowai-tools-changed"));
      ctx.toast(form.id ? "Extension updated." : "Extension installed.", "ok");
      setFormOpen(false);
    } catch (e) {
      setFormErr(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const visible = items.filter((e) => filter === "all" || e.kind === filter);
  const enabledCount = items.filter((e) => e.enabled).length;
  const counts = (kind: Extension["kind"]) => items.filter((e) => e.kind === kind).length;

  return (
    <>
      <div className="page-head">
        <div>
          <h2>Extensions</h2>
          <p className="muted">
            One accountable place for features, MCP servers, skills and tools. Definitions are declarative and stay in the
            MeowAI ledger — install, toggle, edit or remove them at any time. Nothing here runs remote code on its own.
          </p>
        </div>
        <div className="actions">
          <button className="btn primary sm" onClick={startAdd}>
            + Add extension
          </button>
        </div>
      </div>

      <section className="section">
        <SectionTitle
          title="Installed definitions"
          sub={
            items.length
              ? `${items.length} total · ${enabledCount} enabled`
              : "Nothing installed yet"
          }
        />
        <div className="filters" role="tablist" aria-label="Filter by kind">
          {(["all", ...KINDS.map((k) => k.id)] as (Extension["kind"] | "all")[]).map((k) => (
            <button
              key={k}
              className={cx("btn sm", filter === k ? "primary" : "ghost")}
              onClick={() => setFilter(k)}
              role="tab"
              aria-selected={filter === k}
            >
              {k === "all" ? `All (${items.length})` : `${KINDS.find((x) => x.id === k)?.label} (${counts(k)})`}
            </button>
          ))}
        </div>

        {loading ? (
          <div className="grid cards">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} h={150} />
            ))}
          </div>
        ) : visible.length === 0 ? (
          <Empty
            title={items.length === 0 ? "No extensions yet" : "Nothing of this kind"}
            hint={
              items.length === 0
                ? "Add a skill pack like “Concise reviewer”, register an MCP server manifest, or declare a local tool. They are stored in db/meowai.db inside your MeowAI home and can be exported or removed cleanly."
                : "Switch the filter to see other kinds, or add one of this kind."
            }
          />
        ) : (
          <div className="grid cards">
            {visible.map((ext) => (
              <article key={ext.id} className="card ext-card">
                <div className="row between" style={{ alignItems: "flex-start", gap: 8 }}>
                  <div className="grow" style={{ minWidth: 0 }}>
                    <div className="kind">{KINDS.find((k) => k.id === ext.kind)?.label ?? ext.kind}</div>
                    <h3 className="ellipsis" title={ext.name} style={{ margin: "2px 0 0" }}>
                      {ext.name}
                    </h3>
                  </div>
                  <button
                    className={cx("toggle", ext.enabled && "on")}
                    role="switch"
                    aria-checked={ext.enabled}
                    aria-label={`${ext.enabled ? "Disable" : "Enable"} ${ext.name}`}
                    disabled={busy === ext.id}
                    onClick={() => void toggle(ext)}
                  />
                </div>
                <p className="small muted" style={{ margin: 0, flex: 1 }}>
                  {ext.description || "No description provided."}
                </p>
                <div className="row" style={{ gap: 5, flexWrap: "wrap" }}>
                  <span className="pill">{ext.source === "builtin" ? "built-in" : ext.source || "local"}</span>
                  {ext.version ? <span className="pill">v{ext.version}</span> : null}
                  <span className="pill">{ext.enabled ? "enabled" : "disabled"}</span>
                </div>
                <details>
                  <summary className="small muted" style={{ cursor: "pointer" }}>
                    Config JSON
                  </summary>
                  <pre className="codeblock" style={{ marginTop: 8, whiteSpace: "pre-wrap", maxHeight: 140 }}>
                    {safeStringify(ext.config)}
                  </pre>
                </details>
                <div className="row between" style={{ marginTop: 6 }}>
                  <span className="tiny muted mono ellipsis" title={ext.id}>
                    {ext.id}
                  </span>
                  <div className="row" style={{ gap: 6 }}>
                    {ext.source === "builtin" ? (
                      <span className="tiny muted">Built-in tool · toggle to enable or disable</span>
                    ) : (
                      <>
                        <button className="btn ghost sm" disabled={busy === ext.id} onClick={() => startEdit(ext)}>
                          Edit
                        </button>
                        <button className="btn ghost danger sm" disabled={busy === ext.id} onClick={() => setRemoveTarget(ext)}>
                          Remove
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="section">
        <SectionTitle title="What the kinds mean" />
        <div className="grid cards">
          {KINDS.map((k) => (
            <div className="card" key={k.id}>
              <div className="card-title">{k.label}</div>
              <div className="small muted" style={{ marginTop: 4 }}>
                {k.blurb}
              </div>
            </div>
          ))}
        </div>
      </section>

      {formOpen ? (
        <Modal
          title={form.id ? "Edit extension" : "Add extension"}
          onClose={() => (busy === "form" ? undefined : setFormOpen(false))}
          footer={
            <>
              <button className="btn ghost" onClick={() => setFormOpen(false)} disabled={busy === "form"}>
                Cancel
              </button>
              <button className="btn primary" onClick={() => void submit()} disabled={busy === "form"}>
                {busy === "form" ? "Saving…" : form.id ? "Save changes" : "Install definition"}
              </button>
            </>
          }
        >
          <div style={{ display: "grid", gap: 12 }}>
            {formErr ? (
              <div className="pill bad" style={{ whiteSpace: "normal" }}>
                {formErr}
              </div>
            ) : null}
            <label className="field">
              <span>Kind</span>
              <select
                className="input"
                value={form.kind}
                onChange={(e) => setForm((f) => ({ ...f, kind: e.target.value as Extension["kind"] }))}
              >
                {KINDS.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Name</span>
              <input
                className="input"
                placeholder="e.g. Concise reviewer, filesystem MCP, run tests"
                value={form.name}
                onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
                autoFocus
              />
            </label>
            <label className="field">
              <span>Description</span>
              <textarea
                className="textarea"
                rows={3}
                placeholder="What does it do? When should an agent use it?"
                value={form.description}
                onChange={(e) => setForm((f) => ({ ...f, description: e.target.value }))}
              />
            </label>
            <div className="row" style={{ gap: 10 }}>
              <label className="field grow">
                <span>Source</span>
                <input
                  className="input"
                  placeholder="local"
                  value={form.source}
                  onChange={(e) => setForm((f) => ({ ...f, source: e.target.value }))}
                />
              </label>
              <label className="field" style={{ width: 140 }}>
                <span>Version</span>
                <input
                  className="input"
                  placeholder="1.0.0"
                  value={form.version}
                  onChange={(e) => setForm((f) => ({ ...f, version: e.target.value }))}
                />
              </label>
            </div>
            <label className="field">
              <span>Config (JSON)</span>
              <textarea
                className="textarea mono"
                rows={6}
                spellCheck={false}
                value={form.config}
                onChange={(e) => setForm((f) => ({ ...f, config: e.target.value }))}
              />
            </label>
            <label className="row" style={{ gap: 9, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.enabled}
                onChange={(e) => setForm((f) => ({ ...f, enabled: e.target.checked }))}
              />
              <span className="small">Enabled right after saving</span>
            </label>
          </div>
        </Modal>
      ) : null}

      {removeTarget ? (
        <ConfirmDialog
          title={`Remove ${removeTarget.name}?`}
          body="The definition is deleted from the ledger and can no longer be used. Nothing else on disk is touched."
          confirmLabel="Remove extension"
          danger
          busy={busy === removeTarget.id}
          onCancel={() => setRemoveTarget(null)}
          onConfirm={() => void remove(removeTarget)}
        />
      ) : null}
    </>
  );
}

function safeStringify(v: unknown): string {
  try {
    return JSON.stringify(v, null, 2) ?? "{}";
  } catch {
    return String(v);
  }
}
