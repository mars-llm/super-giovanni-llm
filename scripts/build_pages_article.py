# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Zero-dependency Python 3 stdlib renderer that builds the unified GitHub Pages entry page
at <out_dir>/index.html:
  - Editorial article layout from y=0 (zero nav bar, zero theme toggle, zero marketing hero).
  - Crafted interactive 1985 40 KiB NES Cartridge exhibit embedded cleanly as the lead figure
    (./nes/launcher/?embed=inline at crisp integer 2x 512x480 scale with 1-row toolbar and
    matching editorial figcaption, auto-paused via IntersectionObserver when scrolled away).
  - Complete illustrated engineering article with cache-busted (?v=<sha8>) Option C figures
    and zero-clipping responsive tables.
"""
from __future__ import annotations

import hashlib
import html
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGES_ORIGIN = "https://mars-llm.github.io/super-giovanni-llm"


def _file_ver(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def _rewrite_site_url(raw_url: str) -> tuple[str, bool]:
    """Map same-site GitHub Pages links to relative paths so localhost and Pages both work."""
    if raw_url == PAGES_ORIGIN or raw_url == PAGES_ORIGIN + "/":
        return "#demo", False
    if raw_url.startswith(PAGES_ORIGIN + "/"):
        return "./" + raw_url[len(PAGES_ORIGIN) + 1 :], False
    return raw_url, True


def _inline_md(text: str) -> str:
    tokens: list[str] = []

    def _stash(raw_html: str) -> str:
        idx = len(tokens)
        tokens.append(raw_html)
        return f"\x00TOK{idx}\x00"

    def _repl_code(m: re.Match) -> str:
        return _stash(f"<code>{html.escape(m.group(1))}</code>")

    def _repl_link(m: re.Match) -> str:
        raw_label = m.group(1)
        label = html.escape(raw_label)
        label = label.replace(r"\$", "$")
        label = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", label)
        label = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", label)
        href, is_ext = _rewrite_site_url(m.group(2))
        url = html.escape(href, quote=True)
        attrs = ' target="_blank" rel="noopener noreferrer"' if is_ext else ""
        return _stash(f'<a href="{url}"{attrs}>{label}</a>')

    s = re.sub(r"`([^`]+)`", _repl_code, text)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", _repl_link, s)
    s = html.escape(s)
    s = s.replace(r"\$", "$")
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", s)
    for _ in range(4):
        if "\x00TOK" not in s:
            break
        for idx in range(len(tokens) - 1, -1, -1):
            s = s.replace(f"\x00TOK{idx}\x00", tokens[idx])
    assert "\x00TOK" not in s, f"Unexpanded markdown token placeholder in: {s[:160]}"
    return s


def _render_media_static(rel_path: str, caption: str, assets_out: Path) -> str:
    src = (REPO_ROOT / rel_path).resolve()
    src.relative_to(REPO_ROOT.resolve())
    if not src.exists():
        raise FileNotFoundError(f"Missing article media asset: {src}")
    dst = assets_out / src.name
    shutil.copy2(src, dst)
    ver = _file_ver(src)
    short_alt = re.sub(r"[`*]", "", caption.replace(r"\$", "$")).split("—")[0].strip()[:120]
    plain_alt = html.escape(short_alt or src.stem, quote=True)
    is_gif = src.suffix.lower() == ".gif"
    extra_cls = " ges-figure-gif" if is_gif else ""
    return (
        f'<figure class="ges-figure{extra_cls}">'
        f'<button type="button" class="ges-img-btn" aria-label="Zoom {plain_alt}">'
        f'<img src="./assets/{html.escape(src.name)}?v={ver}" alt="{plain_alt}" loading="lazy">'
        f"</button>"
        f"<figcaption>{_inline_md(caption)}</figcaption>"
        "</figure>"
    )


def _render_table(table_lines: list[str]) -> str:
    rows = [[cell.strip() for cell in ln.strip().strip("|").split("|")] for ln in table_lines]
    header = rows[0]
    align_row = rows[1]
    body_rows = rows[2:]

    aligns: list[str] = []
    for cell in align_row:
        c = cell.replace(" ", "")
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")

    parts = ['<div class="ges-table-wrap"><table class="ges-table"><thead><tr>']
    for i, cell in enumerate(header):
        al = aligns[i] if i < len(aligns) else "left"
        parts.append(f'<th style="text-align:{al}">{_inline_md(cell)}</th>')
    parts.append("</tr></thead><tbody>")

    for r in body_rows:
        joined = " ".join(r)
        is_highlight = (
            ("(v2" in joined)
            or ("(LIVE" in joined)
            or ("**Run 3**" in joined)
            or ("**1985 `NROM-256`**" in joined)
        )
        cls = ' class="ges-row-win"' if is_highlight else ""
        parts.append(f"<tr{cls}>")
        for i, cell in enumerate(r):
            al = aligns[i] if i < len(aligns) else "left"
            parts.append(f'<td style="text-align:{al}">{_inline_md(cell)}</td>')
        parts.append("</tr>")

    parts.append("</tbody></table></div>")
    return "".join(parts)


def _md_to_html(md_text: str, assets_out: Path) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append('<hr class="ges-rule">')
            i += 1
            continue

        m_media = re.match(r"^\[MEDIA:\s*`([^`]+)`\s*[—–-]\s*(.+)\]$", stripped)
        if m_media:
            out.append(_render_media_static(m_media.group(1).strip(), m_media.group(2).strip(), assets_out))
            i += 1
            continue

        if stripped.startswith("### "):
            out.append(f"<h3>{_inline_md(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{_inline_md(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{_inline_md(stripped[2:])}</h1>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            tlines = []
            while i < n and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            out.append(_render_table(tlines))
            continue

        m_ul = re.match(r"^- (.+)$", line)
        m_ol = re.match(r"^(\d+)\. (.+)$", line)
        if m_ul or m_ol:
            tag = "ul" if m_ul else "ol"
            items: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and (
                        (tag == "ul" and re.match(r"^- ", lines[j]))
                        or (tag == "ol" and re.match(r"^\d+\. ", lines[j]))
                    ):
                        i = j
                        continue
                    break
                item_m = re.match(r"^- (.+)$", cur) if tag == "ul" else re.match(r"^\d+\. (.+)$", cur)
                if not item_m:
                    break
                body_parts = [_inline_md(item_m.group(1).strip())]
                sub_bullets: list[str] = []
                i += 1
                while i < n and (lines[i].startswith("   ") or lines[i].startswith("  ")):
                    sub_line = lines[i].strip()
                    if sub_line.startswith("- "):
                        sub_bullets.append(f"<li>{_inline_md(sub_line[2:].strip())}</li>")
                    elif sub_line:
                        body_parts.append(f"<br>{_inline_md(sub_line)}")
                    i += 1
                sub_html = f'<ul class="ges-sublist">{"".join(sub_bullets)}</ul>' if sub_bullets else ""
                items.append(f"<li>{''.join(body_parts)}{sub_html}</li>")
            out.append(f'<{tag} class="ges-list">{"".join(items)}</{tag}>')
            continue

        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("[MEDIA:")
                or re.match(r"^- ", lines[i])
                or re.match(r"^\d+\. ", lines[i])
            ):
                break
            p_lines.append(nxt)
            i += 1
        para_text = " ".join(p_lines)
        if para_text.startswith("*") and para_text.endswith("*") and para_text.count("*") == 2:
            out.append(f'<p class="ges-kicker">{_inline_md(para_text[1:-1])}</p>')
        else:
            out.append(f"<p>{_inline_md(para_text)}</p>")

    return "\n".join(out)


def build_pages_article(out_dir: Path) -> None:
    article_md = REPO_ROOT / "docs" / "article" / "endless_super_giovanni_x_article.md"
    assets_out = out_dir / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)

    logo_src = REPO_ROOT / "assets" / "logo.svg"
    shutil.copy2(logo_src, out_dir / "logo.svg")
    logo_ver = _file_ver(logo_src)

    raw_md = article_md.read_text(encoding="utf-8")
    word_count = len(raw_md.split())
    read_min = max(1, round(word_count / 230))

    lines = raw_md.splitlines()
    title_text = "The 1985 Cartridge Challenge: Live Neural Level Generation in a 40 KiB NES ROM"
    subtitle_text = ""
    start_idx = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("# "):
            title_text = s[2:].strip()
            start_idx = idx + 1
            break
    for idx in range(start_idx, len(lines)):
        s = lines[idx].strip()
        if not s:
            continue
        if s.startswith("*") and s.endswith("*") and s.count("*") == 2:
            subtitle_text = s[1:-1].strip()
            start_idx = idx + 1
            if start_idx < len(lines) and lines[start_idx].strip() == "":
                start_idx += 1
            if start_idx < len(lines) and lines[start_idx].strip() == "---":
                start_idx += 1
        break

    body_html = _md_to_html("\n".join(lines[start_idx:]), assets_out)
    img_count = body_html.count("<img ")

    sec_idx = 0

    def _add_h2_id(m: re.Match) -> str:
        nonlocal sec_idx
        sec_idx += 1
        return f'<h2 id="sec-{sec_idx}">{m.group(1)}</h2>'

    body_html = re.sub(r"<h2>(.*?)</h2>", _add_h2_id, body_html)

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title_text)} — Endless Super Giovanni</title>
<meta name="description" content="Play a 1985 40 KiB NROM-256 NES cartridge with a 34k-parameter zero-multiply neural level decoder (0.89 s background forge), then read the full engineering build log.">
<link rel="icon" type="image/svg+xml" href="./logo.svg?v={logo_ver}">
<style>
  :root {{
    --bg: #fffaf0;
    --bg-subtle: #f5efe2;
    --card: #ffffff;
    --ink: #101018;
    --ink-soft: #2e3342;
    --ink-muted: #586070;
    --border: #dfd6c3;
    --orange: #ff7300;
    --cyan-ink: #007d94;
    --code-bg: #f1ebe0;
    --win-bg: #fff3d6;
    --shadow: 0 12px 32px rgba(16, 16, 24, 0.08);
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
    line-height: 1.66;
    border-top: 4px solid var(--orange);
  }}
  a {{ color: var(--cyan-ink); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  a:focus-visible, button:focus-visible {{
    outline: 2.5px solid var(--orange);
    outline-offset: 2px;
  }}

  .x-article {{
    max-width: 760px;
    margin: 0 auto;
    padding: 20px 20px 80px;
    font-size: 18px;
  }}
  .article-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 14px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-muted);
  }}
  .article-brand {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: var(--ink);
    font-weight: 800;
  }}
  .article-brand img {{
    width: 22px;
    height: 22px;
    image-rendering: pixelated;
  }}
  .article-title {{
    margin: 0 0 10px;
    font-size: clamp(26px, 3.6vw, 33px);
    line-height: 1.16;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .article-subtitle {{
    margin: 0 0 22px;
    font-size: 16.5px;
    line-height: 1.52;
    color: var(--ink-muted);
  }}

  .x-article h2 {{
    margin: 40px 0 14px;
    font-size: 25px;
    line-height: 1.24;
    font-weight: 800;
    letter-spacing: -0.015em;
    scroll-margin-top: 20px;
    padding-top: 6px;
  }}
  .x-article h3 {{
    margin: 28px 0 10px;
    font-size: 19px;
    line-height: 1.3;
    font-weight: 700;
  }}
  .x-article p {{
    margin: 0 0 18px;
    color: var(--ink-soft);
  }}
  .x-article p.ges-kicker {{
    font-size: 15px;
    color: var(--ink-muted);
    font-style: italic;
  }}
  .x-article strong {{ color: var(--ink); font-weight: 700; }}
  .x-article code {{
    font-family: var(--mono);
    font-size: 0.85em;
    background: var(--code-bg);
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
  }}
  .ges-rule {{
    border: 0;
    height: 1px;
    background: var(--border);
    margin: 34px 0;
  }}
  .ges-list {{
    margin: 0 0 20px;
    padding-left: 24px;
    color: var(--ink-soft);
  }}
  .ges-list li {{ margin-bottom: 9px; }}
  .ges-sublist {{ margin-top: 6px; padding-left: 20px; }}

  .ges-figure {{
    margin: 28px -24px;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    background: var(--card);
    box-shadow: var(--shadow);
  }}
  .ges-img-btn {{
    display: block;
    width: 100%;
    padding: 0;
    border: 0;
    background: transparent;
    cursor: zoom-in;
  }}
  .ges-img-btn:focus-visible {{
    outline: 3px solid var(--orange);
    outline-offset: -3px;
  }}
  .ges-figure img {{
    display: block;
    width: 100%;
    height: auto;
  }}
  .ges-figure.ges-nes-exhibit {{
    margin-top: 0;
    margin-bottom: 30px;
    background: #101018;
    border-color: #c9bfa9;
  }}
  .inline-nes-frame {{
    display: block;
    width: 100%;
    height: 564px;
    border: 0;
    background: #101018;
  }}
  .ges-figure.ges-figure-gif {{
    max-width: 520px;
    margin-left: auto;
    margin-right: auto;
    background: #101018;
  }}
  .ges-figure.ges-figure-gif img {{
    width: 100%;
    image-rendering: pixelated;
  }}
  .ges-figure figcaption {{
    padding: 11px 16px;
    font-size: 13.5px;
    line-height: 1.48;
    color: var(--ink-muted);
    border-top: 1px solid var(--border);
    background: var(--bg-subtle);
  }}
  .ges-figure.ges-nes-exhibit figcaption {{
    border-top-color: #252a3a;
  }}

  .ges-table-wrap {{
    margin: 24px -24px;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--card);
    box-shadow: var(--shadow);
  }}
  .ges-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    line-height: 1.38;
  }}
  .ges-table thead th {{
    background: var(--bg-subtle);
    color: var(--ink);
    font-weight: 700;
    padding: 9px 8px;
    border-bottom: 1.5px solid var(--border);
    white-space: normal;
  }}
  .ges-table tbody td {{
    padding: 8px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
    overflow-wrap: break-word;
  }}
  .ges-table code {{
    font-size: 0.9em;
    padding: 1px 4px;
  }}
  .ges-table tbody tr:last-child td {{ border-bottom: none; }}
  .ges-table tbody tr.ges-row-win {{ background: var(--win-bg); }}
  .ges-table tbody tr.ges-row-win td:first-child {{
    box-shadow: inset 3px 0 0 var(--orange);
    font-weight: 700;
  }}

  .x-footer {{
    margin-top: 48px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
  }}
  .x-lightbox {{
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(0, 0, 0, 0.9);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    cursor: zoom-out;
  }}
  .x-lightbox.open {{ display: flex; }}
  .x-lightbox img {{
    max-width: 96vw;
    max-height: 92vh;
    border-radius: 10px;
  }}
  .x-lightbox-close {{
    position: fixed;
    top: 16px;
    right: 18px;
    width: 40px;
    height: 40px;
    border-radius: 999px;
    border: 1.5px solid rgba(255, 255, 255, 0.45);
    background: rgba(16, 16, 24, 0.85);
    color: #fff;
    font-size: 20px;
    line-height: 1;
    cursor: pointer;
  }}
  .x-lightbox-close:focus-visible {{
    outline: 3px solid var(--orange);
    outline-offset: 2px;
  }}
  @media (prefers-reduced-motion: reduce) {{
    html {{ scroll-behavior: auto; }}
  }}
  @media (max-width: 780px) {{
    .ges-figure, .ges-table-wrap {{ margin-left: 0; margin-right: 0; }}
    .x-article {{ font-size: 17px; padding: 16px 16px 64px; }}
  }}
</style>
</head>
<body>

<main>
<article id="article" class="x-article">
  <div class="article-top">
    <span class="article-brand">
      <img src="./logo.svg?v={logo_ver}" alt="Endless Super Giovanni">
      <span>ENDLESS SUPER GIOVANNI</span>
    </span>
    <span>By <strong>Marsmensch</strong> &middot; ~{read_min} min read &middot; <a href="https://github.com/mars-llm/super-giovanni-llm" target="_blank" rel="noopener noreferrer">GitHub (MIT) &nearr;</a></span>
  </div>

  <h1 class="article-title">{_inline_md(title_text)}</h1>
  <p class="article-subtitle">{_inline_md(subtitle_text)}</p>

  <figure id="demo" class="ges-figure ges-nes-exhibit">
    <iframe
      id="inline-nes-frame"
      class="inline-nes-frame"
      src="./nes/launcher/?embed=inline"
      title="Live 1985 40 KiB NES Cartridge Emulator"
      loading="eager"
    ></iframe>
    <figcaption>
      <strong>Interactive 1985 Cartridge:</strong> Real compiled <code>40 KiB</code> <code>NROM-256</code> ROM running live in a <code>27.9 KiB</code> 6502 WASM core &mdash; click the screen to play (<code>Arrows</code>/<code>WASD</code> move, <code>Space</code> jump, <code>Enter</code> neural view) or press <strong>AI Demo</strong>.
    </figcaption>
  </figure>

  {body_html}

  <footer class="x-footer">
    <span>Copyright &copy; 2026 Marsmensch &middot; MIT License &middot; {img_count} visuals</span>
    <span>Super Mario Bros. &amp; NES &copy; Nintendo &middot; All shipped code, ROMs, weights, and sprites are original</span>
  </footer>
</article>
</main>

<div id="lightbox" class="x-lightbox" role="dialog" aria-modal="true" aria-label="Zoomed figure">
  <button type="button" id="lightbox-close" class="x-lightbox-close" aria-label="Close zoomed figure">&times;</button>
  <img id="lightbox-img" src="" alt="">
</div>

<script>
  const articleEl = document.getElementById("article");
  const nesFrame = document.getElementById("inline-nes-frame");
  const targetOrigin = location.origin && location.origin !== "null" ? location.origin : "*";
  let lastNesVisible = true;
  function postNesVis(vis) {{
    lastNesVisible = vis;
    try {{ nesFrame?.contentWindow?.postMessage({{ type: "ges-vis", visible: vis }}, targetOrigin); }} catch {{}}
  }}
  window.addEventListener("message", (e) => {{
    if (!nesFrame || e.source !== nesFrame.contentWindow) return;
    if (targetOrigin !== "*" && e.origin !== targetOrigin) return;
    if (e.data && e.data.type === "ges-height" && Number(e.data.height) > 200) {{
      nesFrame.style.height = `${{Math.ceil(Number(e.data.height))}}px`;
    }}
  }});
  if (nesFrame) {{
    nesFrame.addEventListener("load", () => postNesVis(lastNesVisible));
    if ("IntersectionObserver" in window) {{
      const io = new IntersectionObserver((entries) => {{
        postNesVis(entries[0]?.isIntersecting ?? true);
      }}, {{ threshold: 0.05 }});
      io.observe(nesFrame);
    }}
  }}

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbClose = document.getElementById("lightbox-close");
  let lbTrigger = null;
  function openLightbox(btn, img) {{
    lbTrigger = btn;
    lbImg.src = img.src;
    lbImg.alt = img.alt;
    lb.classList.add("open");
    if (articleEl) articleEl.inert = true;
    lbClose.focus();
  }}
  function closeLightbox() {{
    if (!lb.classList.contains("open")) return;
    lb.classList.remove("open");
    if (articleEl) articleEl.inert = false;
    if (lbTrigger) {{
      lbTrigger.focus();
      lbTrigger = null;
    }}
  }}
  document.querySelectorAll(".ges-img-btn").forEach((btn) => {{
    const img = btn.querySelector("img");
    if (img) btn.addEventListener("click", () => openLightbox(btn, img));
  }});
  lbClose.addEventListener("click", (e) => {{ e.stopPropagation(); closeLightbox(); }});
  lb.addEventListener("click", (e) => {{ if (e.target === lb || e.target === lbImg) closeLightbox(); }});
  window.addEventListener("keydown", (e) => {{ if (e.key === "Escape") closeLightbox(); }});
</script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(page_html, encoding="utf-8")
    print(f"Built unified GitHub Pages Article + 2x NES Exhibit -> {out_dir / 'index.html'} ({img_count} visuals, cache-busted)")


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "_site")
    build_pages_article(out_dir)


if __name__ == "__main__":
    main()
