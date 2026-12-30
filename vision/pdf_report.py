"""Server-side museum-grade PDF restoration & loss audit report generator (TZ Section 14.1, P1).

Generates a crisp A4 multi-page PDF offline using Pillow with full Cyrillic support:
- Page 1: Header, project metadata, two captioned illustrations (Archive Reference +
  Confirmed Reconstruction / Loss Audit overlay), scale info, confirmed coverage (% and m²),
  and limitations notice.
- Page 2: Fragment inventory table (codes, states, RANSAC inliers, median error, manual
  adjustment flags, quarantine/unmatched queue) and recent decision audit log.
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from storage.database import utc_now_iso

A4_W, A4_H = 1240, 1754  # 150 DPI A4

_FONT_CANDIDATES_REG = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_CANDIDATES_BOLD = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


STATES = {
    "uploaded": "Завантажено",
    "processing": "Аналіз",
    "proposed": "На перевірці",
    "quarantine": "Карантин",
    "unmatched": "Без місця",
    "confirmed": "Підтверджено",
    "rejected": "Відхилено",
    "error": "Помилка",
}
ORIGINS = {
    "ai_confirmed": "Збіг RANSAC",
    "manual_adjusted": "Уточнено вручну",
    "manual_placed": "Розміщено вручну",
}
ACTIONS = {
    "confirm": "Підтверджено",
    "reject": "Відхилено",
    "reopen": "Повернено на перевірку",
    "undo": "Рішення скасовано",
    "review": "Карантин знято",
}
EN = {
    "Завантажено": "Uploaded",
    "Аналіз": "Analysing",
    "На перевірці": "In review",
    "Карантин": "Quarantine",
    "Без місця": "No position",
    "Підтверджено": "Confirmed",
    "Відхилено": "Rejected",
    "Помилка": "Error",
    "Збіг RANSAC": "RANSAC match",
    "Уточнено вручну": "Adjusted by hand",
    "Розміщено вручну": "Placed by hand",
    "Повернено на перевірку": "Returned to review",
    "Рішення скасовано": "Decision undone",
    "Карантин знято": "Quarantine lifted",
    "Маску змінено": "Mask changed",
    "Карту втрат змінено": "Loss mask changed",
    "Пару підтверджено": "Pair confirmed",
    "Пару відхилено": "Pair rejected",
    "Сусідні уламки, без архіву": "Neighbouring fragments, no archive",
    "Протокол доказової реконструкції": "Evidence-based reconstruction protocol",
    "Будівлі / фасади": "Buildings / facades",
    "Мозаїки / панно": "Mosaics / panels",
    "Режим": "Mode",
    "Ревізія": "Revision",
    "Джерело": "Source",
    "м": "m",
    "мм": "mm",
    "Не проводився": "Not performed",
    "Не задано (розміри в px)": "Not set (sizes in px)",
    "Підтверджене покриття": "Confirmed coverage",
    "Фрагменти (підтв. / усього)": "Fragments (confirmed / total)",
    "ручних": "by hand",
    "Аудит втрат": "Loss audit",
    "Розмір еталона": "Reference size",
    "1. Ілюстрації стану (Архівний оригінал та Поточна доказова збірка)": "1. Illustrations (archive original and current evidence-based assembly)",
    "Іл. 1. Архівний еталон": "Fig. 1. Archive reference",
    "Іл. 2. Підтверджені фрагменти (шар «Факт») та карта втрат (без гіпотетичного шару)": "Fig. 2. Confirmed fragments (“Fact” layer) and the loss mask (without the hypothetical layer)",
    "Обмеження: результати стосуються 2D-зображення й не визначають несучу здатність чи безпечність конструкції. Гіпотетичний шар не входить у підтверджене покриття.": "Limitations: the results describe a 2D image and say nothing about the load-bearing capacity or safety of the structure. The hypothetical layer is not part of the confirmed coverage.",
    "ревізія": "revision",
    "с.": "p.",
    "2. Фрагменти, ручні правки та черга перевірки": "2. Fragments, manual corrections and review queue",
    "Ручні правки": "Manual corrections",
    "Неперевірено або без місця": "Not reviewed or without a position",
    "Код": "Code",
    "Стан": "State",
    "Походження": "Origin",
    "Інлаєри": "Inliers",
    "Похибка": "Error",
    "Метод": "Method",
    "Примітка": "Note",
    "Попередження про накладання (> 5%):": "Overlap warnings (> 5%):",
    "і": "and",
    "3. Журнал рішень оператора": "3. Operator decision log",
    "Рішення ще не фіксувалися.": "No decisions yet.",
    "ред.": "rev.",
    "без коментаря": "no comment",
}
PAIR_ACTIONS = {"pair_confirm": "Пару підтверджено", "pair_reject": "Пару відхилено", "pair_clear": "Рішення скасовано"}
METHODS = {"sift": "SIFT", "disk_lightglue": "DISK+LG"}


def _action_label(decision: dict[str, Any]) -> str:
    if decision["action"] == "loss":
        return "Карту втрат змінено"
    if decision["action"] in PAIR_ACTIONS:
        return PAIR_ACTIONS[decision["action"]]
    if decision["action"] == "review" and decision["origin"] == "manual_adjusted":
        return "Маску змінено"
    return ACTIONS.get(decision["action"], decision["action"])


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: float) -> str:
    """Shorten text to the column width with an ellipsis."""
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text.rstrip() + "…"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _bgr_to_pil_fit(bgr: np.ndarray, max_w: int, max_h: int) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    return img


def _compose_reconstruction_preview(
    ref_bgr: np.ndarray,
    recon_rgba: np.ndarray | None,
    loss_mask: np.ndarray | None,
) -> np.ndarray:
    """Create a clear visual composite on subtle dimmed archive reference for the PDF report."""
    h, w = ref_bgr.shape[:2]
    # Softened archive backdrop so confirmed fragments & loss mask stand out clearly
    out = cv2.addWeighted(ref_bgr, 0.35, np.full_like(ref_bgr, 244), 0.65, 0)

    if loss_mask is not None:
        lm = loss_mask
        if lm.shape[:2] != (h, w):
            lm = cv2.resize(lm, (w, h), interpolation=cv2.INTER_NEAREST)
        amber = np.zeros_like(out)
        amber[:] = (60, 145, 235)  # BGR amber
        sel = lm > 0
        out[sel] = cv2.addWeighted(out, 0.55, amber, 0.45, 0)[sel]

    if recon_rgba is not None and recon_rgba.shape[2] == 4:
        r = recon_rgba
        if r.shape[:2] != (h, w):
            r = cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = r[:, :, 3] > 128
        out[fg] = r[:, :, :3][fg]

    return out


def render_pdf_report(
    project: dict[str, Any],
    coverage: dict[str, Any],
    ref_bgr: np.ndarray,
    recon_rgba: np.ndarray | None = None,
    loss_mask: np.ndarray | None = None,
    lang: str = "uk",
    server_text: Callable[[str], str] | None = None,
) -> bytes:
    """Render a multi-page A4 PDF restoration protocol and return raw PDF bytes.

    `server_text` translates stored reasons; texts typed by the operator stay as they are.
    """

    def t(text: str) -> str:
        return EN[text] if lang == "en" else text

    def num(value: float, spec: str) -> str:
        text = format(value, spec)
        return text if lang == "en" else text.replace(".", ",")

    def stored(text: str | None) -> str:
        text = server_text(text) if text and server_text else text or ""
        return text.removeprefix("ambiguous_repeat: ")

    f_h1 = _load_font(34, bold=True)
    f_h2 = _load_font(22, bold=True)
    f_body = _load_font(17, bold=False)
    f_bold = _load_font(17, bold=True)
    f_small = _load_font(14, bold=False)

    bg_color = (248, 247, 242)
    ink = (22, 26, 25)
    muted = (92, 98, 95)
    accent = (32, 92, 118) if project.get("domain") == "building" else (142, 104, 28)
    border = (212, 210, 202)

    # --- PAGE 1: Executive Summary & Two Captioned Illustrations ---
    page1 = Image.new("RGB", (A4_W, A4_H), bg_color)
    d = ImageDraw.Draw(page1)

    margin = 64
    y = 56
    d.text((margin, y), f"ReMemory AI — {t('Протокол доказової реконструкції')}", fill=accent, font=f_small)
    y += 26
    d.text((margin, y), _fit_text(d, project["title"], f_h1, A4_W - 2 * margin), fill=ink, font=f_h1)
    y += 48

    domain_label = t("Будівлі / фасади" if project.get("domain") == "building" else "Мозаїки / панно")
    meta_line = (
        f"ID: {project['id']}  •  {t('Режим')}: {domain_label}  •  "
        f"{t('Ревізія')}: {project['revision']}  •  UTC: {utc_now_iso()}"
    )
    d.text((margin, y), meta_line, fill=muted, font=f_small)
    y += 26
    if project.get("source_note"):
        d.text((margin, y), _fit_text(d, f"{t('Джерело')}: {project['source_note']}", f_small, A4_W - 2 * margin), fill=muted, font=f_small)
        y += 24
    d.line([(margin, y + 6), (A4_W - margin, y + 6)], fill=border, width=2)
    y += 24

    # Key metrics cards row
    frags = project.get("fragments", [])
    confirmed_cnt = sum(1 for f in frags if f["state"] == "confirmed")
    manual_cnt = sum(
        1
        for f in frags
        if f["state"] == "confirmed" and f.get("confirmed_origin") in ("manual_adjusted", "manual_placed")
    )
    quarantine_cnt = sum(1 for f in frags if f["state"] == "quarantine")
    unmatched_cnt = sum(1 for f in frags if f["state"] in ("unmatched", "uploaded", "proposed"))

    cov_pct = float(coverage.get("confirmed_area_ratio_percent", 0.0))
    scale = project.get("scale")
    ref = project["reference"]
    area_m2 = float(coverage["work_area_px"]) * scale["m_per_px"] ** 2 if scale else None
    # Errors are measured on the working copy; the scale refers to the original photo
    mm_per_work_px = 1000 * scale["m_per_px"] / float(ref["scale_x"]) if scale else None

    def share(pct: float) -> str:
        return f"{num(pct, '.1f')}%" + (f" ({num(area_m2 * pct / 100, '.3g')} {t('м')}²)" if area_m2 else "")

    cov_text = share(cov_pct)

    snaps = project.get("snapshots", [])
    loss_pct = float(snaps[-1]["loss_ratio_percent"]) if snaps else 0.0
    loss_text = share(loss_pct) if snaps else t("Не проводився")

    scale_text = (
        f"{num(ref['width'] * scale['m_per_px'], '.3g')} × {num(ref['height'] * scale['m_per_px'], '.3g')} {t('м')}"
        if scale
        else t("Не задано (розміри в px)")
    )

    cards = [
        ("Підтверджене покриття", cov_text),
        ("Фрагменти (підтв. / усього)", f"{confirmed_cnt} / {len(frags)} ({t('ручних')}: {manual_cnt})"),
        ("Аудит втрат", loss_text),
        ("Розмір еталона", scale_text),
    ]
    card_w = (A4_W - margin * 2 - 30) // 2
    for idx, (label, val) in enumerate(cards):
        cx = margin + (idx % 2) * (card_w + 30)
        cy = y + (idx // 2) * 86
        d.rounded_rectangle([cx, cy, cx + card_w, cy + 72], radius=10, fill=(255, 255, 255), outline=border, width=1)
        d.text((cx + 16, cy + 12), t(label), fill=muted, font=f_small)
        d.text((cx + 16, cy + 36), val, fill=ink, font=f_bold)
    y += 192

    # Two captioned illustrations (TZ Section 14.1)
    d.text((margin, y), t("1. Ілюстрації стану (Архівний оригінал та Поточна доказова збірка)"), fill=ink, font=f_h2)
    y += 38

    box_w = A4_W - margin * 2
    img_max_h = 420
    ref_pil = _bgr_to_pil_fit(ref_bgr, box_w - 24, img_max_h)
    comp_bgr = _compose_reconstruction_preview(ref_bgr, recon_rgba, loss_mask)
    comp_pil = _bgr_to_pil_fit(comp_bgr, box_w - 24, img_max_h)

    for caption, pil_img in [
        (
            f"{t('Іл. 1. Архівний еталон')} ({project['reference']['width']}×{project['reference']['height']} px)",
            ref_pil,
        ),
        (
            t("Іл. 2. Підтверджені фрагменти (шар «Факт») та карта втрат (без гіпотетичного шару)"),
            comp_pil,
        ),
    ]:
        frame_h = pil_img.height + 54
        d.rounded_rectangle([margin, y, margin + box_w, y + frame_h], radius=10, fill=(255, 255, 255), outline=border, width=1)
        ix = margin + (box_w - pil_img.width) // 2
        page1.paste(pil_img, (ix, y + 12))
        d.text((margin + 16, y + pil_img.height + 22), caption, fill=muted, font=f_small)
        y += frame_h + 18

    # Limitations notice (TZ Section 6.2 & 14.1)
    notice = t(
        "Обмеження: результати стосуються 2D-зображення й не визначають несучу здатність чи безпечність конструкції. "
        "Гіпотетичний шар не входить у підтверджене покриття."
    )
    for k, line in enumerate(textwrap.wrap(notice, 130)):
        d.text((margin, A4_H - 74 + 20 * k), line, fill=muted, font=f_small)

    # --- PAGE 2: Fragment Inventory, Uncertain/Quarantine Queue & Decision Audit Log ---
    pages = [page1]

    def new_page() -> tuple[ImageDraw.ImageDraw, int]:
        pages.append(Image.new("RGB", (A4_W, A4_H), bg_color))
        draw = ImageDraw.Draw(pages[-1])
        header = f"ReMemory AI — {project.get('title', '')}, {t('ревізія')} {project['revision']}, {t('с.')} {len(pages)}"
        draw.text((margin, 56), _fit_text(draw, header, f_small, A4_W - 2 * margin), fill=accent, font=f_small)
        return draw, 88

    bottom = A4_H - 70
    d2, y2 = new_page()
    d2.text((margin, y2), t("2. Фрагменти, ручні правки та черга перевірки"), fill=ink, font=f_h2)
    y2 += 36

    summary_q = (
        f"{t('Підтверджено')}: {confirmed_cnt}  •  {t('Ручні правки')}: {manual_cnt}  •  "
        f"{t('Карантин')}: {quarantine_cnt}  •  {t('Неперевірено або без місця')}: {unmatched_cnt}"
    )
    d2.text((margin, y2), summary_q, fill=muted, font=f_body)
    y2 += 32

    cols = [margin + x for x in (0, 80, 220, 385, 480, 665, 765)] + [A4_W - margin]
    headers = ["Код", "Стан", "Походження", "Інлаєри", "Похибка", "Метод", "Примітка"]

    def table_row(values: list[str]) -> None:
        for k, value in enumerate(values):
            text = _fit_text(d2, value, f_small, cols[k + 1] - cols[k] - 12)
            d2.text((cols[k] + 6, y2 + 5), text, fill=ink, font=f_small)

    def table_head() -> None:
        d2.rectangle([margin, y2, A4_W - margin, y2 + 30], fill=(232, 230, 222))
        table_row([t(h) for h in headers])

    table_head()
    y2 += 34
    for f in frags:
        if y2 > bottom:
            d2, y2 = new_page()
            table_head()
            y2 += 34
        lm = f.get("latest_match") or {}
        ld = f.get("latest_decision") or {}
        error = lm.get("median_error_px")
        error_text = "—"
        if error is not None:
            error_text = f"{num(error, '.2f')} px" + (
                f" ≈ {num(error * mm_per_work_px, '.1f')} {t('мм')}" if scale else ""
            )
        table_row(
            [
                f["code"],
                t(STATES[f["state"]]),
                t(ORIGINS[f["confirmed_origin"]]) if f.get("confirmed_origin") in ORIGINS else "—",
                f"{lm['inliers']}/{lm['pairs']}" if lm.get("pairs") else "—",
                error_text,
                METHODS.get(lm.get("method") or "", lm.get("method") or "—"),
                stored(ld.get("reason") or lm.get("reason")),
            ]
        )
        d2.line([(margin, y2 + 28), (A4_W - margin, y2 + 28)], fill=border, width=1)
        y2 += 30

    # Overlap warnings if any
    overlaps = coverage.get("overlap_warnings") or []
    if overlaps:
        if y2 + 60 > bottom:
            d2, y2 = new_page()
        y2 += 12
        d2.text((margin, y2), t("Попередження про накладання (> 5%):"), fill=(175, 85, 20), font=f_bold)
        y2 += 26
        for w in overlaps:
            if y2 > bottom:
                d2, y2 = new_page()
            d2.text(
                (margin + 12, y2),
                f"• {w['fragment_a']} {t('і')} {w['fragment_b']}: {num(w['overlap_ratio_percent'], '.1f')}% ({w['overlap_px']} px²)",
                fill=ink,
                font=f_small,
            )
            y2 += 22

    # Decision log, newest first
    if y2 + 110 > bottom:
        d2, y2 = new_page()
    y2 += 24
    d2.text((margin, y2), t("3. Журнал рішень оператора"), fill=ink, font=f_h2)
    y2 += 36

    codes = {f["id"]: f["code"] for f in frags}
    # Corrections of the loss mask belong to the same log (TZ 6.3)
    loss_edits = [
        {**edit, "action": "loss", "target": snap["label"]}
        for snap in snaps
        for edit in snap.get("loss_mask_edits", [])
    ]
    pairs = [
        {
            **d,
            "action": f"pair_{d['action']}",
            "target": f"{codes[d['fragment_a']]} + {codes[d['fragment_b']]}",
            "reason": t("Сусідні уламки, без архіву"),
        }
        for d in project.get("neighbour_decisions", [])
    ]
    decisions = sorted(
        [*project.get("decisions", []), *loss_edits, *pairs], key=lambda e: e["revision"], reverse=True
    )
    if not decisions:
        d2.text((margin, y2), t("Рішення ще не фіксувалися."), fill=muted, font=f_body)
    for dec in decisions:
        if y2 > bottom:
            d2, y2 = new_page()
        when = dec["created_at"].replace("T", " ").replace("Z", " UTC")
        target = dec.get("target") or codes.get(dec["fragment_id"], dec["fragment_id"])
        line = (
            f"{when} • {t('ред.')} {dec['revision']} • {target} • "
            f"{t(_action_label(dec))}: {stored(dec.get('reason')) or t('без коментаря')}"
        )
        # Reasons and overlap explanations are evidence, so they wrap instead of being cut
        note = stored(dec.get("source_note"))
        for k, part in enumerate(textwrap.wrap(f"{line}. {note}" if note else line, 135)):
            if y2 > bottom:
                d2, y2 = new_page()
            d2.text((margin + (24 if k else 0), y2), part, fill=ink, font=f_small)
            y2 += 20
        y2 += 4

    buf = io.BytesIO()
    page1.save(buf, format="PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return buf.getvalue()
