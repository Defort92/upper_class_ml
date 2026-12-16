"""Общие элементы оформления самодостаточных HTML-отчетов лабораторной работы 0."""

from __future__ import annotations

import html
from typing import Literal

PageName = Literal["eda", "results"]


BASE_STYLE = """
:root {
  --page: #f5f8f8;
  --surface: #ffffff;
  --ink: #173234;
  --muted: #607679;
  --line: #dce7e7;
  --brand: #123f43;
  --brand-soft: #e8f2f1;
  --teal: #167f83;
  --orange: #bc6b2c;
  --red: #b94a48;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font: 15px/1.58 Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
}
.site-header { background: var(--brand); color: #fff; }
.site-nav {
  max-width: 1120px;
  min-height: 58px;
  margin: 0 auto;
  padding: 0 24px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.site-title { margin-right: auto; font-size: 17px; font-weight: 700; }
.site-nav a {
  color: #dbeceb;
  padding: 18px 13px;
  text-decoration: none;
  border-bottom: 3px solid transparent;
}
.site-nav a:hover, .site-nav a[aria-current="page"] {
  color: #fff;
  border-bottom-color: #6fd1ca;
}
main { max-width: 1120px; margin: 0 auto; padding: 34px 24px 70px; }
h1 { margin: 0 0 6px; font-size: clamp(29px, 4vw, 39px); line-height: 1.16; }
h2 { margin: 0 0 12px; font-size: 23px; }
h3 { margin: 0 0 8px; font-size: 16px; }
p { margin: 8px 0; }
.subtitle, .muted { color: var(--muted); }
.lead { max-width: 820px; font-size: 16px; }
section {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 22px;
  margin-top: 20px;
  overflow: auto;
}
.callout {
  background: var(--brand-soft);
  border-left: 5px solid var(--teal);
  border-radius: 8px;
  padding: 16px 18px;
  margin-top: 20px;
}
.callout strong { display: block; margin-bottom: 4px; }
.warning {
  background: #fff5e8;
  border-left: 5px solid var(--orange);
  border-radius: 8px;
  padding: 15px 18px;
  margin-top: 20px;
}
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
}
.card { background: #f3f7f7; border-radius: 8px; padding: 14px; }
.card span { display: block; color: var(--muted); font-size: 13px; }
.card b { display: block; margin-top: 3px; color: var(--brand); font-size: 23px; }
.chart-wrap { overflow-x: auto; }
svg.chart {
  display: block;
  width: 100%;
  min-width: 620px;
  max-width: 860px;
  margin: 8px auto 16px;
}
.axis { stroke: #718789; stroke-width: 1; }
.grid { stroke: #e2eaea; stroke-width: 1; }
.tick, .value, .legend { fill: var(--ink); font-size: 12px; }
.axis-title { fill: var(--muted); font-size: 12px; }
.chart-title { fill: var(--ink); font-size: 15px; font-weight: 700; }
.bar-primary, .train-bar { fill: var(--teal); }
.bar-secondary, .test-bar { fill: var(--orange); }
.legend-row { display: flex; gap: 22px; flex-wrap: wrap; color: var(--muted); }
.swatch {
  display: inline-block;
  width: 12px;
  height: 12px;
  margin-right: 6px;
  border-radius: 2px;
  vertical-align: -1px;
}
table { width: 100%; border-collapse: collapse; }
th, td { padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: right; }
th { background: #edf4f3; color: #355456; font-size: 13px; }
th:first-child, td:first-child { text-align: left; }
tbody tr:hover { background: #f7fafa; }
.best-row { background: #e6f4f1; font-weight: 700; }
.best-row:hover { background: #dcefeb; }
.matrix { width: auto; margin: 0 auto; font-size: 12px; }
.matrix th, .matrix td { width: 46px; height: 38px; padding: 3px; text-align: center; }
.matrix th:first-child { min-width: 125px; }
.two-column {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
code { color: #0c686c; }
a { color: #0d7076; }
@media (max-width: 720px) {
  .site-nav { flex-wrap: wrap; padding: 0 16px; }
  .site-title { width: 100%; padding-top: 12px; }
  .site-nav a { padding: 9px 8px 12px; }
  main { padding: 26px 15px 50px; }
  section { padding: 17px; }
  .two-column { grid-template-columns: 1fr; }
}
@media print {
  body { background: #fff; }
  .site-header { display: none; }
  main { max-width: none; padding: 0; }
  section { break-inside: avoid; }
}
"""


def navigation(active: PageName) -> str:
    """Навигация между опубликованными EDA и итоговым отчетом."""

    links = []
    for page, href, label in (
        ("eda", "eda.html", "Анализ данных"),
        ("results", "latest.html", "Результаты"),
    ):
        current = ' aria-current="page"' if page == active else ""
        links.append(f'<a href="{href}"{current}>{html.escape(label)}</a>')
    return (
        '<header class="site-header"><nav class="site-nav" '
        'aria-label="Разделы отчета"><span class="site-title">AV-MNIST · Лабораторная работа 0</span>'
        f'{"".join(links)}</nav></header>'
    )
