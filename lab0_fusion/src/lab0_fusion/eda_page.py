"""Отрисовка HTML-страницы EDA без зависимости от NumPy."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, cast

from lab0_fusion.html_style import BASE_STYLE, navigation


def _distribution_chart(train_counts: list[int], test_counts: list[int]) -> str:
    width, height = 820, 340
    left, top, bottom, right = 70, 52, 62, 20
    plot_height = height - top - bottom
    train_total = max(sum(train_counts), 1)
    test_total = max(sum(test_counts), 1)
    train_shares = [value / train_total for value in train_counts]
    test_shares = [value / test_total for value in test_counts]
    maximum = max(train_shares + test_shares, default=0.1) * 1.12
    group_width = (width - left - right) / 10
    elements = [
        '<text x="410" y="23" text-anchor="middle" class="chart-title">'
        "Доля каждого класса внутри разбиения</text>",
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" class="axis"/>',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" '
        f'y2="{height - bottom}" class="axis"/>',
    ]
    for tick in range(4):
        value = maximum * tick / 3
        y = top + plot_height * (1 - value / maximum)
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" class="grid"/>'
        )
        elements.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="tick">{value:.0%}</text>'
        )
    for digit in range(10):
        center = left + group_width * (digit + 0.5)
        for offset, shares, css_class in (
            (-9, train_shares, "train-bar"),
            (9, test_shares, "test-bar"),
        ):
            bar_height = shares[digit] / maximum * plot_height
            elements.append(
                f'<rect x="{center + offset - 7:.1f}" '
                f'y="{top + plot_height - bar_height:.1f}" width="14" '
                f'height="{bar_height:.1f}" rx="2" class="{css_class}"/>'
            )
        elements.append(
            f'<text x="{center:.1f}" y="{height - 34}" text-anchor="middle" '
            f'class="tick">{digit}</text>'
        )
    elements.extend(
        [
            f'<text x="{left + (width - left - right) / 2:.1f}" y="{height - 8}" '
            'text-anchor="middle" class="axis-title">Цифра</text>',
            '<text x="18" y="170" text-anchor="middle" class="axis-title" '
            'transform="rotate(-90 18 170)">Доля объектов</text>',
        ]
    )
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Сравнение долей цифр от нуля до девяти в обучающем и тестовом разбиениях">'
        f'{"".join(elements)}</svg>'
    )


def _class_table(train_counts: list[int], test_counts: list[int]) -> str:
    train_total = max(sum(train_counts), 1)
    test_total = max(sum(test_counts), 1)
    rows = "".join(
        "<tr>"
        f"<td>{digit}</td>"
        f"<td>{train_counts[digit]:,}</td>"
        f"<td>{train_counts[digit] / train_total:.2%}</td>"
        f"<td>{test_counts[digit]:,}</td>"
        f"<td>{test_counts[digit] / test_total:.2%}</td>"
        "</tr>"
        for digit in range(10)
    )
    return (
        "<table><thead><tr><th>Цифра</th><th>Train, объектов</th><th>Train, доля</th>"
        "<th>Test, объектов</th><th>Test, доля</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _summary_table(stats: dict[str, Any]) -> str:
    rows: list[str] = []
    display_names = {
        "train images": "Обучающие изображения",
        "train audio": "Обучающий звук",
        "test images": "Тестовые изображения",
        "test audio": "Тестовый звук",
    }
    for name, values_obj in stats.items():
        values = cast(dict[str, Any], values_obj)
        rows.append(
            "<tr>"
            f"<td>{html.escape(display_names.get(name, name))}</td>"
            f"<td>{html.escape(str(values['shape']))}</td>"
            f"<td>{html.escape(str(values['dtype']))}</td>"
            f"<td>{float(values['min']):.1f}</td>"
            f"<td>{float(values['max']):.1f}</td>"
            f"<td>{float(values['mean']):.2f}</td>"
            f"<td>{float(values['std']):.2f}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Массив</th><th>Форма</th><th>Тип данных</th>"
        "<th>Минимум</th><th>Максимум</th><th>Среднее</th>"
        "<th>Стандартное отклонение</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def render_eda_page(output: Path, payload: dict[str, Any], examples: list[str]) -> Path:
    """Создание EDA HTML по рассчитанной статистике и готовым SVG-примерам."""

    train_counts = cast(list[int], payload["train_class_counts"])
    test_counts = cast(list[int], payload["test_class_counts"])
    stats = cast(dict[str, Any], payload["statistics"])
    train_examples = int(payload["train_examples"])
    test_examples = int(payload["test_examples"])
    train_imbalance = float(payload["train_relative_spread"])
    test_imbalance = float(payload["test_relative_spread"])
    train_image_stats = cast(dict[str, Any], stats["train images"])
    train_audio_stats = cast(dict[str, Any], stats["train audio"])
    sample_size = int(train_image_stats["sampled_examples"])
    most_common = max(range(10), key=train_counts.__getitem__)
    least_common = min(range(10), key=train_counts.__getitem__)
    conclusion = (
        "Число изображений, аудиозаписей и меток совпадает, метки охватывают цифры 0-9. "
        f"Относительный разброс числа объектов по классам равен {train_imbalance:.1%} "
        f"для обучающей и {test_imbalance:.1%} для тестовой выборки. Дисбаланс умеренный. "
        "Изображения хранятся как развернутые зашумленные значения с плавающей точкой "
        f"размера 28 x 28 (от {float(train_image_stats['min']):.1f} до "
        f"{float(train_image_stats['max']):.1f} в проверенной выборке), а звук - как "
        f"спектрограммы 112 x 112 типа {train_audio_stats['dtype']} "
        f"(от {float(train_audio_stats['min']):.0f} до "
        f"{float(train_audio_stats['max']):.0f})."
    )
    page_style = (
        BASE_STYLE
        + """
.examples {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 12px;
}
.example { background: #f3f7f7; border-radius: 8px; padding: 13px; }
.pair { display: flex; gap: 12px; flex-wrap: wrap; }
figure { margin: 0; }
figcaption { color: var(--muted); font-size: 12px; max-width: 126px; margin-bottom: 5px; }
figure svg { width: 112px; height: 112px; background: #101515; }
"""
    )
    examples_section = ""
    if examples:
        examples_section = (
            '<section id="examples"><h2>Примеры пар для каждого класса</h2>'
            '<p class="muted">Слева показана цифра, справа соответствующая '
            "аудиоспектрограмма. Для компактного отображения спектрограмма усреднена "
            "до 28 x 28; модель получает исходный размер 112 x 112.</p>"
            f'<div class="examples">{"".join(examples)}</div></section>'
        )
    page = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Разведочный анализ данных AV-MNIST</title>
<style>{page_style}</style></head><body>
{navigation("eda")}
<main>
<h1>Разведочный анализ данных AV-MNIST</h1>
<p class="subtitle">Проверка размера, соответствия пар, баланса классов, диапазонов значений и примеров перед обучением.</p>
<div class="callout"><strong>Данные готовы к мультимодальному обучению</strong>
<p>Для каждого объекта присутствуют изображение, аудиоспектрограмма и одна метка. Пропущенных пар по структуре массивов нет. Дисбаланс классов умеренный: чаще всего встречается цифра <b>{most_common}</b>, реже всего цифра <b>{least_common}</b>.</p></div>
<section><h2>Краткая сводка</h2><div class="cards">
<div class="card"><span>Обучающие пары</span><b>{train_examples:,}</b></div>
<div class="card"><span>Тестовые пары</span><b>{test_examples:,}</b></div>
<div class="card"><span>Классы</span><b>10 цифр</b></div>
<div class="card"><span>Модальности</span><b>2 источника</b></div>
</div></section>
<section id="classes"><h2>Распределение классов</h2>
<p class="lead">Сравниваются доли внутри обучающей и тестовой выборок, поэтому разный общий размер разбиений не искажает график. Распределения похожи, сильного перекоса к одной цифре нет.</p>
<p class="legend-row"><span><i class="swatch" style="background:var(--teal)"></i>Обучение</span><span><i class="swatch" style="background:var(--orange)"></i>Тест</span></p>
<div class="chart-wrap">{_distribution_chart(train_counts, test_counts)}</div>
{_class_table(train_counts, test_counts)}</section>
<section id="arrays"><h2>Формат и диапазоны значений</h2>
<p class="muted">Статистика значений рассчитана по {sample_size:,} детерминированным примерам каждого разбиения. Формы массивов и числа классов проверены по всем данным.</p>
{_summary_table(stats)}
<p>Изображение хранится как 28 x 28 значений и передается модели как один канал. Звук уже преобразован в спектрограмму 112 x 112. При загрузке обе модальности переводятся в float32 и масштабируются делением на 255.</p></section>
{examples_section}
<section id="conclusion"><h2>Вывод по EDA</h2><p>{html.escape(conclusion)}</p>
<p>Для оценки моделей будем использовать не только точность, но также макро-F1 и сбалансированную точность, чтобы умеренная разница размеров классов не скрывала слабое качество на отдельных цифрах.</p>
<p class="muted">Машиночитаемая сводка сохранена в <code>eda_metrics.json</code>.</p></section>
</main></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output
