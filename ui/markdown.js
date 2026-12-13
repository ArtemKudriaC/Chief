(function (root) {
  "use strict";

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function domainLabel(rawUrl) {
    try {
      const parsed = new URL(rawUrl);
      return parsed.hostname.replace(/^www\./i, "");
    } catch {
      return rawUrl;
    }
  }

  function isSafeHttpUrl(rawUrl) {
    return /^https?:\/\/[^\s<>"']+$/i.test(rawUrl);
  }

  function splitSources(raw) {
    const text = String(raw || "").replace(/\r\n/g, "\n");
    const lines = text.split("\n");
    const urls = [];
    const headerRe = /^\s*(?:\*{0,2})?(?:Sources|Источники)(?:\*{0,2})?:?\s*$/i;
    let cutIndex = -1;

    for (let i = lines.length - 1; i >= 0; i--) {
      if (headerRe.test(lines[i])) {
        const tail = lines.slice(i + 1).map((l) => l.trim()).filter(Boolean);
        const extracted = [];
        let allUrls = tail.length > 0;
        for (const item of tail) {
          const clean = item.replace(/^[-*•\d.)\s]+/, "").trim();
          const mdLink = clean.match(/^\[[^\]]+\]\((https?:\/\/[^\s)]+)\)$/i);
          const candidate = mdLink ? mdLink[1] : clean;
          if (isSafeHttpUrl(candidate)) {
            extracted.push(candidate);
          } else {
            allUrls = false;
            break;
          }
        }
        if (allUrls && extracted.length > 0) {
          cutIndex = i;
          urls.push(...extracted);
          break;
        }
      }
    }

    const body = cutIndex >= 0 ? lines.slice(0, cutIndex).join("\n").trimEnd() : text;
    return { body, urls };
  }

  function renderInline(raw) {
    // 1. Escape all raw HTML first so no untrusted markup can ever be interpreted.
    const escaped = escapeHtml(raw);
    const tokens = [];
    const stash = (html) => {
      const idx = tokens.length;
      tokens.push(html);
      return `\u0000T${idx}\u0000`;
    };

    // 2. Inline code spans (protect contents from bold/italic processing).
    let out = escaped.replace(/`([^`\n]+)`/g, (_, code) => stash(`<code>${code}</code>`));

    // 3. Markdown links [label](https://...) -> safe button/link with data-href.
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, label, href) => {
      const unescapedHref = href.replace(/&amp;/g, "&");
      if (!isSafeHttpUrl(unescapedHref)) return label;
      return stash(
        `<button type="button" class="md-link" data-href="${escapeHtml(unescapedHref)}">${label}</button>`
      );
    });

    // 4. Bold (**text**) then italic (*text*).
    out = out.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^\w*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");

    // 5. Restore stashed inline code & links.
    out = out.replace(/\u0000T(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] || "");
    return out;
  }

  function renderMarkdown(raw) {
    const { body, urls } = splitSources(raw);
    const lines = body.split("\n");
    const blocks = [];
    let para = [];
    let listType = null;
    let listItems = [];

    const flushPara = () => {
      if (!para.length) return;
      blocks.push(`<p class="md-p">${para.map(renderInline).join("<br>")}</p>`);
      para = [];
    };

    const flushList = () => {
      if (!listItems.length) return;
      const tag = listType === "ol" ? "ol" : "ul";
      const itemsHtml = listItems.map((item) => `<li>${renderInline(item)}</li>`).join("");
      blocks.push(`<${tag} class="md-list">${itemsHtml}</${tag}>`);
      listItems = [];
      listType = null;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushPara();
        flushList();
        continue;
      }
      const ulMatch = trimmed.match(/^(?:[-*•])\s+(.+)$/);
      if (ulMatch) {
        flushPara();
        if (listType && listType !== "ul") flushList();
        listType = "ul";
        listItems.push(ulMatch[1]);
        continue;
      }
      const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        flushPara();
        if (listType && listType !== "ol") flushList();
        listType = "ol";
        listItems.push(olMatch[1]);
        continue;
      }
      const headMatch = trimmed.match(/^#{1,3}\s+(.+)$/);
      if (headMatch) {
        flushPara();
        flushList();
        blocks.push(`<p class="md-head">${renderInline(headMatch[1])}</p>`);
        continue;
      }
      flushList();
      para.push(trimmed);
    }
    flushPara();
    flushList();

    return { html: blocks.join(""), urls };
  }

  const api = { escapeHtml, domainLabel, splitSources, renderMarkdown };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.ChiefMarkdown = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
