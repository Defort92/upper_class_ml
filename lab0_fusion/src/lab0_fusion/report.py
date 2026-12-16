"""Формирование самодостаточного HTML-отчета по лабораторной работе 0."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any, cast

from lab0_fusion.html_style import BASE_STYLE, navigation


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _bar_chart(items: dict[str, float], title: str) -> str:
    if not items:
        return ""
    width, height = 760, 285
    left, top, bottom = 64, 46, 54
    plot_height = height - top - bottom
    step = (width - left - 30) / len(items)
    bar_width = min(82.0, step * 0.62)
    parts = [
        f'<div class="chart-wrap"><svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{width / 2}" y="24" class="chart-title" text-anchor="middle">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        value = tick / 5
        y = top + plot_height * (1 - value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - 18}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{value:.1f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{width - 18}" y2="{height - bottom}" class="axis"/>')
    for index, (label, raw_value) in enumerate(items.items()):
        value = min(max(float(raw_value), 0.0), 1.0)
        x = left + index * step + (step - bar_width) / 2
        y = top + plot_height * (1 - value)
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{plot_height * value:.1f}" class="bar-primary"/>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{y - 7:.1f}" class="value" text-anchor="middle">{raw_value:.3f}</text>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{height - 28}" class="tick" text-anchor="middle">{html.escape(label)}</text>')
    parts.append("</svg></div>")
    return "".join(parts)


def _line_chart(histories: dict[str, list[dict[str, float]]]) -> str:
    series = {name: rows for name, rows in histories.items() if rows}
    if not series:
        return ""
    width, height = 760, 300
    left, right, top, bottom = 64, 24, 46, 48
    values = [float(row["val_loss"]) for rows in series.values() for row in rows]
    minimum, maximum = min(values), max(values)
    if maximum <= minimum:
        maximum = minimum + 1.0
    max_epoch = max(float(row["epoch"]) for rows in series.values() for row in rows)
    colors = ("#167f83", "#bc6b2c", "#6d67a8", "#b94a48")
    parts = [
        f'<div class="chart-wrap"><svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Потери на валидации">',
        f'<text x="{width / 2}" y="24" class="chart-title" text-anchor="middle">Потери на валидации</text>',
    ]
    for tick in range(5):
        ratio = tick / 4
        y = top + (height - top - bottom) * ratio
        value = maximum - (maximum - minimum) * ratio
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{value:.2f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" class="axis"/>')
    for index, (name, rows) in enumerate(series.items()):
        points = []
        for row in rows:
            x = left + float(row["epoch"]) / max(max_epoch, 1.0) * (width - left - right)
            y = top + (maximum - float(row["val_loss"])) / (maximum - minimum) * (height - top - bottom)
            points.append(f"{x:.1f},{y:.1f}")
        color = colors[index % len(colors)]
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<rect x="{left + index * 170}" y="{height - 26}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{left + 18 + index * 170}" y="{height - 16}" class="legend">{html.escape(name)}</text>')
    parts.append("</svg></div>")
    return "".join(parts)


def _confusion_table(matrix: list[list[int]]) -> str:
    if not matrix:
        return ""
    maximum = max(max(row) for row in matrix) or 1
    header = "".join(f"<th>{index}</th>" for index in range(len(matrix)))
    rows = []
    for index, row in enumerate(matrix):
        cells = []
        for value in row:
            opacity = 0.08 + 0.82 * value / maximum
            cells.append(f'<td style="background:rgba(22,127,131,{opacity:.3f})">{value}</td>')
        rows.append(f"<tr><th>{index}</th>{''.join(cells)}</tr>")
    return f'<table class="matrix"><thead><tr><th>истина / прогноз</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _attention_heatmap(matrix: list[list[float]], title: str) -> str:
    if not matrix or not matrix[0]:
        return ""
    rows, columns = len(matrix), len(matrix[0])
    maximum = max(max(row) for row in matrix) or 1.0
    chart_width, chart_height = 720.0, 330.0
    cell_width = chart_width / columns
    cell_height = chart_height / rows
    rectangles = []
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            intensity = min(max(float(value) / maximum, 0.0), 1.0)
            red = round(238 - 210 * intensity)
            green = round(244 - 88 * intensity)
            blue = round(243 - 85 * intensity)
            rectangles.append(
                f'<rect x="{column_index * cell_width:.2f}" y="{row_index * cell_height:.2f}" '
                f'width="{cell_width + 0.2:.2f}" height="{cell_height + 0.2:.2f}" fill="rgb({red},{green},{blue})"/>'
            )
    return (
        f'<figure><figcaption><strong>{html.escape(title)}</strong></figcaption>'
        f'<svg class="chart" viewBox="0 0 {chart_width:.0f} {chart_height:.0f}" role="img" aria-label="{html.escape(title)}">'
        f'{"".join(rectangles)}</svg></figure>'
    )


def generate_report(run_dir: Path) -> Path:
    """Собрать отчет из сохраненных метрик одного запуска."""

    metrics = cast(dict[str, Any], _read_json(run_dir / "metrics.json", {}))
    histories = cast(dict[str, list[dict[str, float]]], _read_json(run_dir / "history.json", {}))
    metadata = cast(dict[str, Any], _read_json(run_dir / "run_metadata.json", {}))
    attention = cast(dict[str, list[list[float]]], _read_json(run_dir / "attention.json", {}))
    models = cast(dict[str, dict[str, Any]], metrics.get("models", {}))

    model_rows = []
    clean_items: dict[str, float] = {}
    for name, result in models.items():
        conditions = cast(dict[str, dict[str, Any]], result.get("conditions", {}))
        clean = conditions.get("clean", {})
        accuracy = float(clean.get("accuracy", 0.0))
        clean_items[name] = accuracy
        model_rows.append(
            f"<tr><td>{html.escape(name)}</td><td>{int(result.get('parameters', 0)):,}</td>"
            f"<td>{accuracy:.4f}</td><td>{float(clean.get('balanced_accuracy', 0.0)):.4f}</td>"
            f"<td>{float(clean.get('macro_f1', 0.0)):.4f}</td><td>{int(result.get('best_epoch', 0))}</td></tr>"
        )

    fusion = models.get("cross_attention", {})
    fusion_conditions = cast(dict[str, dict[str, Any]], fusion.get("conditions", {}))
    robustness_items = {
        name: float(fusion_conditions.get(name, {}).get("accuracy", 0.0))
        for name in ("clean", "zero_image", "zero_audio", "shuffle_audio")
        if name in fusion_conditions
    }
    confusion = cast(list[list[int]], fusion_conditions.get("clean", {}).get("confusion_matrix", []))

    scientific_run = bool(cast(dict[str, Any], metadata.get("data", {})).get("scientific_run", True))
    warning = ""
    if not scientific_run:
        warning = (
            '<div class="warning"><strong>Быстрая проверка:</strong> синтетические данные подтверждают '
            "работоспособность конвейера, но не подходят для научных выводов.</div>"
        )

    attention_html = ""
    if attention:
        attention_html = (
            '<section><h2>Перекрестное внимание между модальностями</h2>'
            '<p class="muted">Строки соответствуют участкам запросов, столбцы участкам ключей и значений. '
            "Значения усреднены по первому тестовому пакету и всем головам внимания.</p>"
            '<div class="two-column">'
            f'{_attention_heatmap(attention.get("image_queries_audio", []), "Запросы изображения к ключам звука")}'
            f'{_attention_heatmap(attention.get("audio_queries_image", []), "Запросы звука к ключам изображения")}'
            "</div></section>"
        )

    git_commit = str(metadata.get("git_commit", "недоступно"))
    if git_commit.lower() == "unavailable":
        git_commit = "недоступно"
    data = cast(dict[str, Any], metadata.get("data", {}))
    page = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Лабораторная работа 0: отчет по объединению данных AV-MNIST</title><style>{BASE_STYLE}</style></head><body>
{navigation("results")}<main>
<h1>Лабораторная работа 0: мультимодальное объединение данных</h1>
<p class="subtitle">AV-MNIST · изображение + аудиоспектрограмма · двунаправленное перекрестное внимание · начальное значение {metadata.get('seed', '?')}</p>
{warning}
<section><h2>Сводка запуска</h2><div class="cards">
<div class="card"><span>Набор данных</span><b>{html.escape(str(data.get('dataset', '?')))}</b></div>
<div class="card"><span>Устройство</span><b>{html.escape(str(metadata.get('device', '?')))}</b></div>
<div class="card"><span>Версия Git</span><b style="font-size:15px">{html.escape(git_commit[:12])}</b></div>
<div class="card"><span>Создано, UTC</span><b style="font-size:15px">{html.escape(str(metadata.get('created_utc', '?')))}</b></div>
</div></section>
<section><h2>Сравнение на чистой тестовой выборке</h2>{_bar_chart(clean_items, 'Точность на тестовой выборке')}
<table><thead><tr><th>Модель</th><th>Параметры</th><th>Точность</th><th>Сбалансированная точность</th><th>Макро-F1</th><th>Лучшая эпоха</th></tr></thead><tbody>{''.join(model_rows)}</tbody></table></section>
<section><h2>Динамика обучения</h2>{_line_chart(histories)}</section>
<section><h2>Устойчивость к изменениям модальностей</h2><p class="muted">Качество успешной модели объединения должно снижаться при разрушении соответствия модальностей. Перемешивание звука служит основной проверкой утечки и правильного соответствия.</p>{_bar_chart(robustness_items, 'Точность перекрестного внимания при искажениях')}</section>
<section><h2>Матрица ошибок перекрестного внимания</h2>{_confusion_table(confusion)}</section>
{attention_html}
<section><h2>Воспроизводимость</h2><p>Итоговые настройки: <a href="resolved_config.yaml">resolved_config.yaml</a> · исходные метрики: <a href="metrics.json">metrics.json</a> · предсказания: <a href="test_predictions.csv">test_predictions.csv</a>.</p>
<p>После двунаправленного перекрестного внимания используется совместное представление <code>LayerNorm(image + audio + image ⊙ audio)</code>. Конкатенация признаков или предсказаний не применяется.</p></section>
</main></body></html>"""
    output = run_dir / "report.html"
    output.write_text(page, encoding="utf-8")
    return output


def _resolve_run_dir(path: Path) -> Path:
    if path.is_dir():
        return path
    pointer = path.parent / "latest_run.txt"
    if path.name == "latest" and pointer.is_file():
        candidate = path.parent / pointer.read_text(encoding="utf-8").strip()
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Каталог запуска не существует: {path}")


def main() -> None:
    """Точка входа CLI для пересборки отчета без повторного обучения."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = _resolve_run_dir(args.run_dir)
    report = generate_report(run_dir)
    published_root = Path("lab0_fusion/reports")
    published_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report, published_root / "latest.html")
    for source_name, target_name in (
        ("metrics.json", "latest_metrics.json"),
        ("metrics.json", "metrics.json"),
        ("resolved_config.yaml", "resolved_config.yaml"),
        ("test_predictions.csv", "test_predictions.csv"),
    ):
        source = run_dir / source_name
        if source.is_file():
            shutil.copy2(source, published_root / target_name)
    print(f"Отчет сохранен в {report}")


if __name__ == "__main__":
    main()
