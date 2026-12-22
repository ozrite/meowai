/* MeowAI landing page scripts: mobile nav, copy buttons, donate config. */
(() => {
  "use strict";
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const year = $("#year");
  if (year) year.textContent = String(new Date().getFullYear());

  // ---- Mobile navigation ----
  const toggle = $("#nav-toggle");
  const links = $("#nav-links");
  if (toggle && links) {
    const setOpen = (open) => {
      links.classList.toggle("open", open);
      toggle.setAttribute("aria-expanded", String(open));
    };
    toggle.addEventListener("click", () => setOpen(!links.classList.contains("open")));
    links.addEventListener("click", (e) => {
      if (e.target.closest("a")) setOpen(false);
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setOpen(false);
    });
    window.addEventListener("resize", () => {
      if (window.innerWidth > 860) setOpen(false);
    });
  }

  // ---- Clipboard helper ----
  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        ta.remove();
        return ok;
      } catch {
        return false;
      }
    }
  };

  // ---- Copy buttons on code blocks ----
  $$("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    if (!code) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = "Copy";
    btn.setAttribute("aria-label", "Copy code to clipboard");
    let timer = 0;
    btn.addEventListener("click", async () => {
      const ok = await copyText(code.innerText);
      btn.textContent = ok ? "Copied" : "Press ⌘C";
      btn.classList.toggle("copied", ok);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        btn.textContent = "Copy";
        btn.classList.remove("copied");
      }, 1600);
    });
    pre.appendChild(btn);
  });

  // ---- Donate section from site/donate.json ----
  // Edit donate.json to add: buymeacoffee, kofi, patreon, paypal URLs and
  // wallets: [{ coin, network, address }]. Only https:// links are used.
  const extra = $("#donate-extra");
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const safeHttps = (u) => (typeof u === "string" && /^https:\/\/[^\s]+$/i.test(u.trim()) ? u.trim() : "");
  const linkButton = (icon, title, url) => {
    const a = el("a", "donate-btn");
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener";
    a.append(el("span", "db-ico", icon));
    const t = el("span", "db-text");
    t.append(el("b", null, title), el("small", null, url.replace(/^https?:\/\//, "").replace(/\/$/, "")));
    a.append(t, el("span", "db-arrow", "→"));
    return a;
  };
  const pending = (icon, title, note) => {
    const d = el("div", "donate-pending");
    d.append(el("span", null, icon));
    const t = el("div");
    t.append(el("b", null, title), el("small", null, note));
    d.append(t);
    return d;
  };
  const walletButton = (w) => {
    const address = String(w.address || "").trim();
    const coin = String(w.coin || "COIN").trim();
    const network = String(w.network || "").trim();
    if (!address) return null;
    const b = el("button", "wallet-btn");
    b.type = "button";
    b.title = `Copy ${coin} address`;
    const badgeText = String(w.badge || coin).slice(0, 6).toUpperCase();
    b.append(el("span", "coin", badgeText));
    const t = el("span", "w-text");
    t.append(el("b", null, network ? `${coin} · ${network}` : coin));
    const c = el("code", null, address);
    t.append(c);
    b.append(t, el("span", "copy-hint", "Copy"));
    let timer = 0;
    b.addEventListener("click", async () => {
      const ok = await copyText(address);
      const hint = b.querySelector(".copy-hint");
      if (hint) hint.textContent = ok ? "Copied ✓" : "Select & copy";
      b.classList.toggle("copied", ok);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        if (hint) hint.textContent = "Copy";
        b.classList.remove("copied");
      }, 1800);
    });
    return b;
  };

  fetch("donate.json", { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null))
    .then((cfg) => {
      if (!cfg || !extra) return;
      const frag = document.createDocumentFragment();
      const links = [
        ["☕", "Buy Me a Coffee", cfg.buymeacoffee],
        ["🎨", "Ko-fi", cfg.kofi],
        ["🧡", "Patreon", cfg.patreon],
        ["💸", "PayPal", cfg.paypal],
      ];
      let hasBmc = false;
      // GitHub Sponsors stays muted until you activate the profile: leave
      // githubSponsors empty in donate.json (pending note only), or paste the
      // https://github.com/sponsors/<account> URL to switch the button on.
      const sponsors = safeHttps(cfg.githubSponsors);
      if (sponsors) {
        frag.append(linkButton("♥", "GitHub Sponsors", sponsors));
      } else {
        frag.append(
          pending("♥", "GitHub Sponsors", "Muted for now — the sponsor profile isn't active yet. Crypto below works today."),
        );
      }
      for (const [icon, title, url] of links) {
        const safe = safeHttps(url);
        if (safe) {
          frag.append(linkButton(icon, title, safe));
          if (title === "Buy Me a Coffee") hasBmc = true;
        }
      }
      if (!hasBmc) {
        frag.append(
          pending("☕", "Buy Me a Coffee", "Link coming soon — buymeacoffee.com/ozrite is not live yet."),
        );
      }
      const wallets = Array.isArray(cfg.wallets) ? cfg.wallets : [];
      const rendered = wallets.map(walletButton).filter(Boolean);
      if (rendered.length) {
        frag.append(el("p", "tiny", "Crypto — coin, network and address are shown together. Click an address to copy it; send only on the listed network."));
        for (const w of rendered) frag.append(w);
      } else {
        frag.append(
          pending("₿", "Crypto (BTC · ETH · SOL)", "Wallet addresses coming soon — coin, network and address will always be shown together."),
        );
      }
      extra.replaceChildren(frag);
    })
    .catch(() => {
      /* Keep the static fallback already in the HTML. */
    });
})();
