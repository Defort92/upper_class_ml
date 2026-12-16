import base64
import html
import json
from pathlib import Path

from PIL import Image
from torch import Tensor


def grid(path: Path, x: Tensor) -> None:
    pixels = x.detach().cpu().clamp(-1, 1).add(1).mul(127.5).byte()
    arr = pixels.reshape(-1, 10, 28, 28).transpose(1, 2).reshape(-1, 280).numpy()
    Image.fromarray(arr).save(path)


def chart(rows: list[dict[str, float]]) -> str:
    peak = max(max(row["train"], row["val"]) for row in rows) or 1
    result = '<svg viewBox="0 0 640 170" role="img" aria-label="MSE">'
    for key, color in (("train", "#007b77"), ("val", "#c44c22")):
        points = " ".join(
            f"{12 + 610 * i / max(1, len(rows) - 1):.2f},{150 - 130 * r[key] / peak:.2f}"
            for i, r in enumerate(rows)
        )
        x, y = points.split()[-1].split(",")
        result += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/><circle cx="{x}" cy="{y}" r="4" fill="{color}"/>'
    return (
        result
        + f'<text x="20" y="15">{peak:.4f}</text><text x="10" y="168">1</text><text x="600" y="168">{len(rows)}</text></svg>'
    )


def render(folder: Path) -> None:
    data = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    rows = data["history"]

    def figure(name: str) -> str:
        encoded = base64.b64encode((folder / (name + ".png")).read_bytes()).decode()
        return f'<img alt="{html.escape(name)}" src="data:image/png;base64,{encoded}">'

    def table(records: list[dict[str, float]]) -> str:
        head = "".join(f"<th>{html.escape(k)}</th>" for k in records[0])
        body = ""
        for record in records:
            body += "<tr>"
            for v in record.values():
                body += (
                    "<td>" + (f"{v:.4f}" if isinstance(v, float) else html.escape(str(v))) + "</td>"
                )
            body += "</tr>"
        return f"<div><table><tr>{head}</tr>{body}</table></div>"

    doc = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ЛР3 · Fashion-MNIST</title>
    <style>body{{margin:40px auto;padding:0 20px;max-width:960px;font:17px/1.5 system-ui;color:#18324a}}
    img,svg{{width:min(100%,620px);display:block;margin:16px auto;background:#f4f7fa}}
    div{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
    td,th{{padding:8px;text-align:right;border-bottom:1px solid #ddd}}th{{background:#ebf3f5}}
    h2{{margin-top:42px}}pre{{white-space:pre-wrap}}</style>
    <h1>Генерация одежды по классу</h1>
    <p>ЛР3 · {data["mode"]} · {len(rows)} эпох · {html.escape(data["device"])}</p>
    <h2>Данные</h2>Fashion-MNIST, 28 × 28, один канал. Обучение / валидация / тест — {data["sizes"]}.
    Число примеров по классам в обучении — {data["counts"]}. Диапазон после нормировки от −1 до 1.
    <p>Столбцы слева направо — футболка, брюки, пуловер, платье, пальто, сандалия, рубашка, кроссовок, сумка, ботинок.</p>
    {figure("real")}<h2>Обучение U-Net</h2>
    Бирюзовая линия показывает MSE предсказания шума при обучении, оранжевая — на валидации с EMA.
    По горизонтали отложены эпохи. {chart(rows)}{table(rows[-5:])}
    <p>Валидационная MSE по последовательным интервалам времени диффузии — {data["bins"]}.</p>
    <h2>Зашумление и обратная цепочка</h2>Время идёт сверху вниз.
    {figure("forward")}{figure("reverse")}
    <h2>Как сила наведения влияет на соответствие классу и разнообразие?</h2>
    <p>Оценочная CNN на выборке {data["split"]} достигла точности {data["judge"]:.1%}.
    В каждом опыте {data["samples"]} изображений. У DDIM одинаковый исходный шум при одном seed.
    Базовая модель независимо генерирует пиксели по среднему и дисперсии класса.</p>
    {table(data["scores"])}
    <p>Accuracy — доля совпадений с заданным классом. FD — расстояние Фреше в признаках нашей CNN, меньше лучше.
    Diversity — среднее расстояние между признаками внутри класса. Nearest RMSE — ошибка до ближайшего обучающего изображения.
    TSTR — точность новой CNN на реальных данных после обучения на синтетических. Seconds учитывает только генерацию.</p>
    <p>{html.escape(data["finding"])}</p>
    <p>Одна обученная сеть. Разные seed генерации характеризуют только случайность выборки.
    Малые выборки смещают FD, высокое разнообразие может быть вызвано шумом.
    Близость к обучающим данным сама по себе не доказывает копирование.</p>"""
    for key in data["grids"]:
        doc += f"<h3>{html.escape(key)}</h3>" + figure(key)
    doc += (
        "<h2>Параметры</h2><pre>"
        + html.escape(json.dumps(data["config"], indent=2))
        + "</pre></html>"
    )
    (folder / "report.html").write_text(doc, encoding="utf8")
