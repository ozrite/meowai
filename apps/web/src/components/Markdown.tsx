import { Fragment, type ReactNode } from "react";

/** Small dependency-free, XSS-safe Markdown renderer (no raw HTML). */
function inline(text: string, keyPrefix: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*]+\*)|(\[[^\]]+\]\((https?:\/\/[^\s)]+)\))|(https?:\/\/[^\s<]+)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const key = `${keyPrefix}-${i++}`;
    const tok = m[0];
    if (m[1]) out.push(<code key={key}>{tok.slice(1, -1)}</code>);
    else if (m[2]) out.push(<strong key={key}>{tok.slice(2, -2)}</strong>);
    else if (m[3]) out.push(<em key={key}>{tok.slice(1, -1)}</em>);
    else if (m[4]) {
      const mm = /^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(tok);
      out.push(
        <a key={key} href={mm?.[2] ?? "#"} target="_blank" rel="noreferrer noopener">
          {mm?.[1] ?? tok}
        </a>,
      );
    } else if (m[6]) {
      out.push(
        <a key={key} href={tok} target="_blank" rel="noreferrer noopener">
          {tok}
        </a>,
      );
    }
    last = re.lastIndex;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

export function Markdown({ text }: { text: string }) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let para: string[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;

  const flushPara = () => {
    if (!para.length) return;
    blocks.push(<p key={`p${blocks.length}`}>{inline(para.join(" "), `p${blocks.length}`)}</p>);
    para = [];
  };
  const flushList = () => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, `li${blocks.length}-${i}`)}</li>);
    blocks.push(list.ordered ? <ol key={`l${blocks.length}`}>{items}</ol> : <ul key={`l${blocks.length}`}>{items}</ul>);
    list = null;
  };

  let idx = 0;
  while (idx < lines.length) {
    const line = lines[idx];
    if (line.trimStart().startsWith("```")) {
      flushPara();
      flushList();
      const lang = line.trim().slice(3).trim();
      const buf: string[] = [];
      idx++;
      while (idx < lines.length && !lines[idx].trimStart().startsWith("```")) {
        buf.push(lines[idx]);
        idx++;
      }
      idx++;
      blocks.push(
        <pre key={`c${blocks.length}`} data-lang={lang}>
          <code>{buf.join("\n")}</code>
        </pre>,
      );
      continue;
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      flushPara();
      flushList();
      const level = Math.min(heading[1].length, 4);
      const content = inline(heading[2], `h${blocks.length}`);
      blocks.push(level === 1 ? <h2 key={blocks.length}>{content}</h2> : level === 2 ? <h3 key={blocks.length}>{content}</h3> : <h4 key={blocks.length}>{content}</h4>);
      idx++;
      continue;
    }
    const bullet = /^\s*[-*+]\s+(.*)$/.exec(line);
    const ordered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (bullet || ordered) {
      flushPara();
      const wantOrdered = !!ordered;
      if (list && list.ordered !== wantOrdered) flushList();
      if (!list) list = { ordered: wantOrdered, items: [] };
      list.items.push((bullet ?? ordered)![1]);
      idx++;
      continue;
    }
    if (/^\s*>\s?/.test(line)) {
      flushPara();
      flushList();
      const buf: string[] = [];
      while (idx < lines.length && /^\s*>\s?/.test(lines[idx])) {
        buf.push(lines[idx].replace(/^\s*>\s?/, ""));
        idx++;
      }
      blocks.push(<blockquote key={`q${blocks.length}`}>{inline(buf.join(" "), `q${blocks.length}`)}</blockquote>);
      continue;
    }
    if (!line.trim()) {
      flushPara();
      flushList();
      idx++;
      continue;
    }
    para.push(line.trim());
    idx++;
  }
  flushPara();
  flushList();
  return <div className="md">{blocks.length ? blocks.map((b, i) => <Fragment key={i}>{b}</Fragment>) : null}</div>;
}
