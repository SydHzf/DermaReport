"""HTML and CSS for the DermaReport screen.

Nothing here computes a score. Every number arrives from app.Screen, and this
file only lays it out: the viewer, the progress list, and a three-page report.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime

import numpy as np
from PIL import Image

from . import config

DISCLAIMER = (
    "This is a course research screen. It is not a medical device "
    "and it does not diagnose melanoma."
)
ACTION_WORDS = {
    "report": "Written report",
    "review": "Clinician review",
    "urgent": "Urgent appointment",
}
# What the reader should do, in plain words: headline, then one sentence.
ADVICE = {
    "report": ("No strong warning sign found",
               "This does not rule out melanoma. Contact a doctor if the spot is new, changing or worrying you."),
    "review": ("Contact a doctor for a skin check",
               "This is not a diagnosis. A doctor needs to look at this spot to find out what it is."),
    "urgent": ("Contact a doctor as soon as you can",
               "This is not a diagnosis, but the spot should be checked soon. Ask for an urgent appointment."),
}
# Used only when training melanomas clearly fall in the same group more often.
SIGNS = {
    "asymmetry": "Its two halves do not match closely",
    "border": "Its edge is uneven",
    "colours": "It has several colours",
    "rel_size": "It fills a large part of the photo",
}
SIGN_RATIO = 1.2
# Plain words for the three training groups, lowest value first.
BANDS = {
    "asymmetry": ("Halves match well", "Halves match partly", "Halves match poorly"),
    "border": ("Smooth edge", "Slightly uneven", "Uneven edge"),
    "rel_size": ("Small part of photo", "Medium part", "Large part of photo"),
}
# (key, waiting text). The keys are yielded by app.Screen.steps in this order.
STEPS = (
    ("outline", "Outline the lesion"),
    ("measure", "Measure shape, border, colour and size"),
    ("opinion", "Score the photo with five image models"),
    ("decide", "Compare both opinions and choose an action"),
)
MEASURES = {
    "asymmetry": ("Asymmetry", "How much of the shape fails to match when it is folded along its long axis. 0 is a perfect match."),
    "border": ("Border", "Outline length compared with a circle of the same area. 1.00 is a circle."),
    "colours": ("Colours", "How many of six reference colours each cover at least 5% of the lesion."),
    "rel_size": ("Relative size", "Share of the photo covered by the lesion. The photo has no ruler, so this is not millimetres."),
}

CSS = """
:root, .dark {
  --dr-ink: #12313a; --dr-soft: #4a656d; --dr-line: #cfdee2; --dr-room: #e9f1f3;
  --dr-paper: #ffffff; --dr-petrol: #0d4a57; --dr-trace: #6fe3e1;
  --dr-report: #1c6b4c; --dr-review: #8a5200; --dr-urgent: #a02330;
  --dr-font: "Segoe UI Variable Text", "Segoe UI", "Helvetica Neue", "Noto Sans", sans-serif;
}
body, body.dark, gradio-app, .gradio-container, .dark .gradio-container {
  background: var(--dr-room) !important; color: var(--dr-ink) !important; font-family: var(--dr-font) !important;
}
.gradio-container {width: 100% !important; max-width: 1280px !important; margin: 0 auto !important;}
.gradio-container main {width: 100% !important;}
.html-container {padding: 0 !important;}
footer {display: none !important;}

/* Gradio wraps custom HTML in .prose, which restyles headings and tables. */
.dr {color: var(--dr-ink); font-family: var(--dr-font); font-size: 15px; line-height: 1.5;}
.dr h1, .dr h2, .dr h3, .dr p, .dr li, .dr td, .dr th, .dr dt, .dr dd, .dr strong {color: inherit; font-family: inherit;}
.dr p, .dr h1, .dr h2, .dr h3, .dr dl, .dr dd, .dr ol, .dr ul {margin: 0; padding: 0;}
.dr .dr-soft {color: var(--dr-soft);}
.dr-num {font-variant-numeric: tabular-nums;}

.dr-head {display: flex; align-items: center; gap: 14px; flex-wrap: wrap; padding: 6px 2px 14px; border-bottom: 2px solid var(--dr-petrol);}
.dr-head svg {width: 42px; height: 42px; flex: none;}
.dr-head h1 {font-size: 25px; font-weight: 650; line-height: 1.15;}
.dr-head .dr-warn {margin-left: auto; max-width: 420px; font-size: 13px; color: var(--dr-soft);}

/* Viewer: the one dark surface, like a lightbox in a reading room. */
.dr-viewer {background: #072a33; border-radius: 6px; padding: 14px; color: #dcecef;}
.dr-stage {position: relative; overflow: hidden; line-height: 0; text-align: center;}
.dr-stage svg {display: block; width: 100%; height: auto; max-height: 520px;}
.dr-trace {fill: none; stroke: var(--dr-trace); stroke-linejoin: round; stroke-dasharray: 1; stroke-dashoffset: 0; animation: dr-draw 1.8s ease-in-out;}
.dr-halo {fill: none; stroke: #04181d; stroke-opacity: .55; stroke-linejoin: round;}
@keyframes dr-draw {from {stroke-dashoffset: 1;} to {stroke-dashoffset: 0;}}
.dr-scan {position: absolute; left: 0; right: 0; top: 0; height: 22%; border-bottom: 2px solid var(--dr-trace);
  background: linear-gradient(to bottom, transparent, rgba(111,227,225,.28)); animation: dr-sweep 2.2s linear infinite;}
@keyframes dr-sweep {from {transform: translateY(-100%);} to {transform: translateY(460%);}}
.dr-viewbar {display: flex; justify-content: space-between; align-items: center; gap: 12px; padding-top: 12px; font-size: 14px;}
.dr-viewbar label {display: inline-flex; align-items: center; gap: 8px; cursor: pointer; color: #dcecef;}
.dr-viewbar input {accent-color: #2aa5a8; width: 17px; height: 17px;}
.dr-viewer:has(.dr-toggle:not(:checked)) .dr-lines {display: none;}

.dr-sheet {background: var(--dr-paper); border: 1px solid var(--dr-line); border-radius: 6px; padding: 26px 30px;}
.dr-sheet h2 {font-size: 21px; font-weight: 650; line-height: 1.25; margin-bottom: 4px;}
.dr-sheet h3 {font-size: 16px; font-weight: 650; margin: 24px 0 6px;}

.dr-steps {list-style: none; margin-top: 18px !important;}
.dr-steps li {display: flex; gap: 12px; align-items: center; padding: 10px 0; color: var(--dr-soft);}
.dr-steps i {width: 20px; height: 20px; border-radius: 50%; border: 2px solid var(--dr-line); flex: none; box-sizing: border-box;}
.dr-steps .on {color: var(--dr-ink); font-weight: 600;}
.dr-steps .on i {border-color: var(--dr-line); border-top-color: var(--dr-petrol); animation: dr-spin .9s linear infinite;}
.dr-steps .ok {color: var(--dr-ink);}
.dr-steps .ok i {border-color: var(--dr-petrol); background: var(--dr-petrol) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M4 8.5l2.5 2.5L12 5.5' fill='none' stroke='white' stroke-width='2'/%3E%3C/svg%3E") center/16px no-repeat;}
@keyframes dr-spin {to {transform: rotate(360deg);}}

/* Report pages. Radio inputs switch them, so no script is needed. */
.dr-report > input {position: absolute; opacity: 0; pointer-events: none;}
.dr-tabs {display: flex; gap: 4px;}
.dr-tabs label {padding: 10px 18px; cursor: pointer; border: 1px solid transparent; border-bottom: 0; border-radius: 6px 6px 0 0; color: var(--dr-soft); font-weight: 600;}
.dr-tabs label:hover {color: var(--dr-ink); background: #dbe8eb;}
.dr-report .dr-sheet {border-top-left-radius: 0; display: none;}
#dr-p1:checked ~ .dr-tabs label[for=dr-p1], #dr-p2:checked ~ .dr-tabs label[for=dr-p2], #dr-p3:checked ~ .dr-tabs label[for=dr-p3] {
  background: var(--dr-paper); border-color: var(--dr-line); color: var(--dr-ink); box-shadow: inset 0 3px var(--dr-petrol);}
#dr-p1:focus-visible ~ .dr-tabs label[for=dr-p1], #dr-p2:focus-visible ~ .dr-tabs label[for=dr-p2], #dr-p3:focus-visible ~ .dr-tabs label[for=dr-p3] {outline: 3px solid #2aa5a8; outline-offset: 2px;}
#dr-p1:checked ~ .dr-s1, #dr-p2:checked ~ .dr-s2, #dr-p3:checked ~ .dr-s3 {display: block;}
.dr-foot {display: flex; justify-content: space-between; gap: 20px; margin-top: 26px; padding-top: 12px; border-top: 1px solid var(--dr-line); font-size: 13px; color: var(--dr-soft);}
.dr-foot span:last-child {white-space: nowrap;}

.dr-action {margin: 0 0 22px; padding: 18px 20px; border-radius: 4px; color: #fff; background: var(--tone);}
.dr-action strong {display: block; font-size: 30px; line-height: 1.15; font-weight: 650; color: #fff;}
.dr-action p {color: #fff; margin-top: 6px;}
.dr-scale {display: grid; grid-template-columns: 170px 1fr 62px; gap: 14px; align-items: center; padding: 8px 0;}
.dr-bar {height: 10px; background: #dfeaed; border-radius: 5px; overflow: hidden;}
.dr-bar b {display: block; height: 100%; background: var(--dr-petrol); border-radius: 5px; min-width: 3px;}
.dr-scale .dr-num {text-align: right; font-weight: 650;}
.dr-main {font-weight: 650;}
.dr-main .dr-bar {height: 16px; border-radius: 8px;}

.dr-measure {display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.1fr); gap: 8px 28px; padding: 18px 0; border-top: 1px solid var(--dr-line);}
.dr-measure h3 {margin: 0; display: flex; justify-content: space-between; align-items: baseline;}
.dr-measure h3 span {font-size: 23px;}
.dr-measure p {font-size: 14px;}
.dr-track {position: relative; display: flex; gap: 3px; margin: 9px 0 5px;}
.dr-track span {flex: 1; height: 10px; background: #dfeaed;}
.dr-track span.in {background: #8fc3cb;}
.dr-track em {position: absolute; top: -5px; width: 4px; height: 20px; margin-left: -2px; background: var(--dr-ink); border-radius: 2px;}
.dr-pinned {position: relative; height: 30px; margin-top: 10px;}
.dr-pin {position: absolute; top: 0; width: 0;}
.dr-pin span {position: absolute; left: 0; white-space: nowrap; padding: 2px 9px; border-radius: 4px; background: var(--dr-ink); color: #fff; font-size: 13px; font-weight: 650; line-height: 1.5; font-variant-numeric: tabular-nums;}
.dr-pinned + .dr-track, .dr-pinned + .dr-gauge {margin-top: 0;}
.dr-ends {display: flex; font-size: 13px; color: var(--dr-soft); margin-bottom: 6px;}
.dr-ends span {flex: 1; text-align: center; line-height: 1.35; padding: 3px 2px 0;}

.dr-gauge {position: relative; height: 14px; margin: 14px 0 34px; background: #dfeaed; border-radius: 7px;}
.dr-gauge b {position: absolute; inset: 0 auto 0 0; background: var(--dr-petrol); border-radius: 7px;}
.dr-gauge i {position: absolute; top: -5px; height: 24px; width: 2px; background: var(--dr-ink);}
.dr-gauge small {position: absolute; top: 21px; transform: translateX(-50%); white-space: nowrap; font-size: 13px; color: var(--dr-soft);}
.dr table.dr-costs, .dr table.dr-costs tr {border: 0 !important;}
.dr table.dr-costs {width: 100%; border-collapse: collapse; margin: 6px 0 8px; font-size: 15px;}
.dr table.dr-costs th, .dr table.dr-costs td {border: 0; border-bottom: 1px solid var(--dr-line); padding: 9px 4px; text-align: left; background: none;}
.dr table.dr-costs th:last-child, .dr table.dr-costs td:last-child {text-align: right;}
.dr table.dr-costs .pick td {font-weight: 650; border-bottom: 2px solid var(--dr-petrol);}
.dr ul.dr-notes {padding-left: 18px; list-style: disc;}
.dr ul.dr-notes li {margin: 5px 0;}
.dr-paper-fig {display: none;}
.dr ul.dr-why {list-style: none;}
.dr ul.dr-why li {padding: 9px 0; border-bottom: 1px solid var(--dr-line);}
.dr ul.dr-why b {display: block; font-weight: 650;}
.dr-zones span {height: 14px;}
.dr-zones em {top: -6px; height: 26px; width: 5px;}
.dr-ends .here {color: var(--dr-ink); font-weight: 650;}
.dr ol.dr-next {padding-left: 22px; list-style: decimal; margin-bottom: 16px;}
.dr ol.dr-next li {margin: 7px 0; padding-left: 4px;}

button.primary, button.primary:hover {background: var(--dr-petrol) !important; color: #fff !important; border: 0 !important;}
button.primary:hover {background: #0a3a45 !important;}
button:focus-visible {outline: 3px solid #2aa5a8 !important; outline-offset: 2px;}

@media (max-width: 720px) {
  .dr-sheet {padding: 20px 16px;}
  .dr-head .dr-warn {margin-left: 0;}
  .dr-tabs {gap: 0;}
  .dr-tabs label {padding: 10px 8px; font-size: 13px; white-space: nowrap;}
  .dr-foot {flex-direction: column; gap: 6px;}
  .dr-measure {grid-template-columns: 1fr;}
  .dr-scale {grid-template-columns: 1fr 60px;}
  .dr-scale > :first-child {grid-column: 1 / -1; margin-bottom: -10px;}
}
@media (prefers-reduced-motion: reduce) {
  .dr-trace, .dr-steps .on i, .dr-scan {animation: none !important;}
  .dr-scan {display: none;}
}
"""

# Loaded through the page head. Gradio rewrites the selectors in custom CSS, and
# its own wrappers clip a printout after one screen unless these rules stay as written.
HEAD = """<style>
@page {size: A4; margin: 14mm;}
@media print {
  html, body, gradio-app, .gradio-container, .gradio-container :has(.dr-report), .dr-report, .dr-report .dr-sheet {
    display: block !important; height: auto !important; min-height: 0 !important; max-width: none !important;
    padding: 0 !important; margin: 0 !important; overflow: visible !important; background: #fff !important;}
  .dr-noprint, .dr-tabs, .dr-report > input {display: none !important;}
  * {-webkit-print-color-adjust: exact; print-color-adjust: exact;}
  .dr-report .dr-sheet {border: 0 !important; break-after: page; zoom: 0.84;}
  .dr-report .dr-s3 {break-after: auto;}
  .dr-measure, .dr-action, .dr-costs {break-inside: avoid;}
  .dr-paper-fig {display: block !important; margin: 14px 0;}
  .dr-paper-fig svg {display: block; width: 100%; height: auto; max-height: 42mm;}
  .dr ul.dr-why li {padding: 6px 0 !important;}
  .dr-trace {animation: none !important;}
}
</style>"""


def header() -> str:
    return (
        "<div class='dr dr-head dr-noprint'>"
        "<svg viewBox='0 0 42 42' aria-hidden='true'><circle cx='21' cy='21' r='19' fill='#0d4a57'/>"
        "<circle cx='21' cy='21' r='14' fill='none' stroke='#6fe3e1' stroke-width='1.5' stroke-dasharray='1.5 4'/>"
        "<path d='M15 20c0-5 5-7 9-5s6 6 3 10-12 3-12-5z' fill='#e9f1f3'/></svg>"
        "<div><h1>DermaReport</h1><p class='dr-soft'>Dermoscopic photo screening</p></div>"
        f"<p class='dr-warn'>{html.escape(DISCLAIMER)} Do not use it to decide care.</p></div>"
    )


def _photo_svg(photo: np.ndarray, contours: list | None, title: str) -> str:
    """The photo with its outline in one drawing, so the two cannot drift apart."""
    height, width = photo.shape[:2]
    buf = io.BytesIO()
    Image.fromarray(photo).save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    stroke = max(width, height) / 220
    lines = []
    for contour in contours or []:
        path = "M" + "L".join(f"{x * width:.1f} {y * height:.1f}" for x, y in contour) + "Z"
        lines.append(f"<path class='dr-halo' d='{path}' stroke-width='{stroke * 2.2:.2f}'/>")
        lines.append(f"<path class='dr-trace' pathLength='1' d='{path}' stroke-width='{stroke:.2f}'/>")
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title, quote=True)}'>"
        f"<image href='data:image/jpeg;base64,{encoded}' width='{width}' height='{height}'/>"
        f"<g class='dr-lines'>{''.join(lines)}</g></svg>"
    )


def viewer(photo: np.ndarray, contours: list | None = None, scanning: bool = False) -> str:
    title = "Submitted photo with the lesion outline" if contours else "Submitted photo"
    if scanning:
        bar = "<span>Finding the lesion edge</span>"
    elif contours:
        bar = "<label><input type='checkbox' class='dr-toggle' checked>Show lesion outline</label>"
    else:
        bar = "<span>No outline found</span>"
    return (
        "<div class='dr dr-viewer dr-noprint'><div class='dr-stage'>"
        f"{_photo_svg(photo, contours, title)}{'<div class=dr-scan></div>' if scanning else ''}"
        f"</div><div class='dr-viewbar'>{bar}</div></div>"
    )


def idle() -> str:
    return (
        "<div class='dr dr-sheet dr-noprint'><h2>Add a photo to start</h2>"
        "<p class='dr-soft'>Use a close-up taken through a dermatoscope, with the whole lesion in view. "
        "Ordinary phone photos will not give a meaningful result.</p>"
        "<h3>The report has three pages</h3><ul class='dr-notes'>"
        "<li>What to do: whether to contact a doctor, and why</li>"
        "<li>Measurements: asymmetry, border, colours and size</li>"
        "<li>Details: the scores and how the advice was chosen</li></ul></div>"
    )


def progress(current: str) -> str:
    keys = [key for key, _text in STEPS]
    at = keys.index(current)
    items = []
    for i, (_key, text) in enumerate(STEPS):
        state = "ok" if i < at else "on" if i == at else ""
        spoken = " (done)" if i < at else ""
        items.append(f"<li class='{state}'><i></i><span>{text}{spoken}</span></li>")
    return (
        "<div class='dr dr-sheet dr-noprint' role='status'><h2>Reading the photo</h2>"
        "<p class='dr-soft'>This usually takes about ten seconds on a laptop.</p>"
        f"<ol class='dr-steps'>{''.join(items)}</ol></div>"
    )


def problem(message: str) -> str:
    return (
        "<div class='dr dr-sheet dr-noprint' role='alert'><h2>No result for this photo</h2>"
        f"<p>{html.escape(message)}</p>"
        "<p class='dr-soft'>Try a sharper close-up with the whole lesion in view.</p></div>"
    )


def _percent(p: float) -> str:
    return f"{p:.1%}"


def _scale(name: str, p: float, main: bool = False) -> str:
    return (
        f"<div class='dr-scale{' dr-main' if main else ''}'><span>{name}</span>"
        f"<div class='dr-bar'><b style='width:{100 * p:.1f}%'></b></div>"
        f"<span class='dr-num'>{_percent(p)}</span></div>"
    )


def _foot(page: int, stamp: str) -> str:
    return (
        f"<div class='dr-foot'><span>{html.escape(DISCLAIMER)}</span>"
        f"<span>{stamp}, page {page} of 3</span></div>"
    )


def _marker(place: float, text: str) -> tuple[str, str]:
    """A pin at `place` percent. Its label slides inward so it never leaves the scale."""
    return (
        f"<div class='dr-pin' style='left:{place:.1f}%'><span style='transform: translateX(-{place:.1f}%)'>{text}</span></div>",
        f"<em style='left:{place:.1f}%'></em>",
    )


def _track(name: str, value: float, shown: str, band: int, edges: list | None) -> tuple[str, str]:
    """Bands of the training images, with a marker at this lesion's value."""
    if name == "colours":
        cap = config.BN_COLOUR_CAP
        labels = [str(i) for i in range(1, cap)] + [f"{cap} or more"]
        spot = 0.5
    else:
        low, high = edges
        a, b = (f"{low:.1%}", f"{high:.1%}") if name == "rel_size" else (f"{low:.2f}", f"{high:.2f}")
        labels = [f"below {a}", f"{a} to {b}", f"{b} and up"]
        # Fixed ends for drawing only: a circle scores 1 on border, the others start at 0.
        ends = [1.0 if name == "border" else 0.0, low, high, 1.8 if name == "border" else 1.0]
        spot = float(np.clip((value - ends[band]) / (ends[band + 1] - ends[band]), 0.03, 0.97))
    count = len(labels)
    cells = "".join(f"<span class='{'in' if i == band else ''}'></span>" for i in range(count))
    pin, line = _marker(100 * (band + spot) / count, f"This spot: {shown}")
    words = BANDS.get(name)
    ends = "".join(
        f"<span class='{'here' if i == band else ''}'>{words[i] + '<br>' if words else ''}{label}</span>"
        for i, label in enumerate(labels)
    )
    track = f"<div class='dr-pinned'>{pin}</div><div class='dr-track'>{cells}{line}</div><div class='dr-ends dr-num'>{ends}</div>"
    if name == "colours":
        where = ""
    else:
        where = f"In the {('lowest', 'middle', 'highest')[band]} third of the training images."
    return track, where


def _measure(name: str, info: dict) -> str:
    title, meaning = MEASURES[name]
    value = info["value"]
    if name == "colours":
        shown = str(int(value))
    elif name == "rel_size":
        shown = _percent(value)
    else:
        shown = f"{value:.2f}"
    track, where = _track(name, value, shown, info["band"], info["edges"])
    ratio = info["ratio"]
    group = "have this many colours" if name == "colours" else "fall in this range"
    if 0.95 <= ratio <= 1.05:
        lean = f"Melanomas and other lesions {group} about equally often."
    else:
        lean = f"Training melanomas {group} {ratio:.1f} times as often as other lesions."
    return (
        f"<div class='dr-measure'><div><h3>{title}<span class='dr-num'>{shown}</span></h3>"
        f"<p class='dr-soft'>{meaning}</p></div>"
        f"<div>{track}<p>{where} {lean}</p></div></div>"
    )


def score_limits() -> tuple[float, float]:
    """Average scores at which the cost rule moves to review, then to urgent.

    These follow from the costs in config.py when the self-check weight is 0.
    """
    report_rise = config.COST_REPORT_MELANOMA - config.COST_REPORT_BENIGN
    review_rise = config.COST_REVIEW_MELANOMA - config.COST_REVIEW_BENIGN
    review = (config.COST_REVIEW_BENIGN - config.COST_REPORT_BENIGN) / (report_rise - review_rise)
    urgent = (config.COST_URGENT - config.COST_REVIEW_BENIGN) / review_rise
    return review, urgent


def _reasons(result: dict, average: float) -> list[str]:
    """Why this advice was given, taken only from this photo's own results."""
    action = result["action"]
    out = []
    if result["lam"] == 0:
        review, urgent = score_limits()
        rule = {
            "report": f"That is below {review:.0%}, the level where this tool suggests a doctor's check.",
            "review": f"This tool suggests a doctor's check for any score of {review:.0%} or more, because missing a melanoma is far worse than an extra visit.",
            "urgent": f"This tool suggests an urgent check for any score of {urgent:.0%} or more.",
        }[action]
    else:
        rule = "Page 3 shows how this led to the advice."
    out.append(f"<b>The melanoma score is {_percent(average)}.</b> {rule}")
    signs = [(name, info["ratio"]) for name, info in result["measures"].items() if info["ratio"] >= SIGN_RATIO]
    for name, ratio in signs:
        out.append(f"<b>{SIGNS[name]}.</b> In the training photos, this was {ratio:.1f} times as common in melanomas as in other spots.")
    if not signs:
        out.append("<b>Its shape, edge, colours and size did not stand out.</b> Some melanomas look ordinary, so this is not an all-clear.")
    if result["score"] >= result["f_ref"]:
        out.append("<b>The tool is less sure than usual.</b> Its two scores disagree, or this spot has an unusual mix of features.")
    return out


def _next_steps(action: str) -> list[str]:
    first = {
        "report": "Keep an eye on the spot, and take a new photo if it changes.",
        "review": "Book an appointment with a doctor or skin specialist.",
        "urgent": "Call a doctor or skin specialist and ask for an urgent appointment.",
    }[action]
    return [
        first,
        "At any appointment, say when you first noticed it, and whether it has grown, changed colour, itched or bled.",
        "If it bleeds, grows or changes quickly, contact a doctor straight away, whatever this page says.",
    ]


def _zones(average: float) -> str:
    """The three advice levels, with a marker at this photo's score."""
    review, urgent = score_limits()
    ends = [0.0, review, urgent, 1.0]
    band = int(np.digitize(average, [review, urgent]))
    spot = float(np.clip((average - ends[band]) / (ends[band + 1] - ends[band]), 0.03, 0.97))
    names = (("report", "No strong sign", f"below {review:.0%}"), ("review", "Doctor's check", f"{review:.0%} to {urgent:.0%}"),
             ("urgent", "Urgent check", f"{urgent:.0%} and up"))
    cells = "".join(
        f"<span style='background: var(--dr-{key}); opacity: {1 if i == band else 0.28}'></span>"
        for i, (key, _name, _range) in enumerate(names)
    )
    labels = "".join(
        f"<span class='{'here' if i == band else ''}'>{name}<br>{span}</span>" for i, (_key, name, span) in enumerate(names)
    )
    pin, line = _marker(100 * (band + spot) / 3, f"This photo: {_percent(average)}")
    meaning = (
        "The marker is in the green part, the lowest of three levels. Further right means a stronger reason to see a doctor.",
        "The marker is in the orange part, the middle of three levels. Further right means a stronger reason to see a doctor.",
        "The marker is in the red part, the highest of three levels. Further right means a stronger reason to see a doctor.",
    )[band] + " The parts are drawn the same width to make them easy to read."
    return (
        "<h3>What the scale says</h3>"
        f"<div class='dr-pinned'>{pin}</div><div class='dr-track dr-zones'>{cells}{line}</div><div class='dr-ends'>{labels}</div>"
        f"<p>{meaning}</p>"
    )


def report(result: dict, photo: np.ndarray, contours: list) -> str:
    action = result["action"]
    p_img, p_feat = result["p_img"], result["p_feat"]
    average = 0.5 * (p_img + p_feat)
    score, f_ref = result["score"], result["f_ref"]
    high = score >= f_ref
    stamp = datetime.now().strftime("%d %b %Y, %H:%M")
    headline, advice = ADVICE[action]
    reasons = "".join(f"<li>{text}</li>" for text in _reasons(result, average))
    steps = "".join(f"<li>{text}</li>" for text in _next_steps(action))
    # With a self-check weight the levels are no longer fixed, so they are not drawn.
    zones = _zones(average) if result["lam"] == 0 else ""
    check = (
        "Higher than usual. The two opinions disagree, or the measurements are an unusual combination, so rely on this result less."
        if high else
        "Within the usual range for the validation photos."
    )
    top = max(score, f_ref) * 1.25
    gauge_pin, _line = _marker(100 * score / top, f"This photo: {score:.2f}")
    rows = "".join(
        f"<tr class='{'pick' if name == action else ''}'><td>{ACTION_WORDS[name]}{' (chosen)' if name == action else ''}</td>"
        f"<td class='dr-num'>{result['values'][name]:.2f}</td></tr>"
        for name in ("report", "review", "urgent")
    )
    measures = "".join(_measure(name, info) for name, info in result["measures"].items())
    if result["lam"] == 0:
        weight = "The self-check does not change the action. Its weight was set to 0 on the validation photos."
    else:
        weight = f"The self-check adds {result['lam']:.3g} cost units per nat to a report or an urgent appointment."
    return f"""
<div class="dr dr-report">
  <input type="radio" name="dr-page" id="dr-p1" checked aria-label="Page 1, what to do">
  <input type="radio" name="dr-page" id="dr-p2" aria-label="Page 2, measurements">
  <input type="radio" name="dr-page" id="dr-p3" aria-label="Page 3, details">
  <div class="dr-tabs"><label for="dr-p1">1. What to do</label><label for="dr-p2">2. Measurements</label><label for="dr-p3">3. Details</label></div>

  <section class="dr-sheet dr-s1">
    <div class="dr-action" style="--tone: var(--dr-{action})">
      <strong>{headline}</strong><p>{advice}</p>
    </div>
    <div class="dr-paper-fig">{_photo_svg(photo, contours, "Submitted photo with the lesion outline")}</div>
    <h3>Why you are seeing this</h3>
    <ul class="dr-why">{reasons}</ul>
    {zones}
    <h3>What to do now</h3>
    <ol class="dr-next">{steps}</ol>
    <p class="dr-soft">The score comes from a computer model. It is not your chance of having melanoma. If the drawn outline is not around the spot, ignore this result and use a clearer photo.</p>
    {_foot(1, stamp)}
  </section>

  <section class="dr-sheet dr-s2">
    <h2>Lesion measurements</h2>
    <p class="dr-soft" style="margin-bottom:8px">Taken from the outline the software drew. If the outline looks wrong, these numbers are wrong too. </p>
    <p style="margin-bottom:16px"><b>How to read the scales:</b> the marker is this spot, and the shaded part is the group it falls in. Each scale runs from low to high. Further right does not always mean more risk, so read the sentence under it.</p>
    {measures}
    {_foot(2, stamp)}
  </section>

  <section class="dr-sheet dr-s3">
    <h2>How the action was chosen</h2>
    <h3>Melanoma scores</h3>
    {_scale("Average, used to decide", average, main=True)}
    {_scale("From the photo", p_img)}
    {_scale("From measurements", p_feat)}
    <h3>Cost of each action</h3>
    <p class="dr-soft">Each action has an expected cost, based on the average score of {_percent(average)}. The lowest cost is chosen.</p>
    <table class="dr-costs"><thead><tr><th>Action</th><th>Expected cost</th></tr></thead><tbody>{rows}</tbody></table>
    <p class="dr-soft">1.00 is the cost of one routine review of a harmless lesion. A written report on a melanoma costs {config.COST_REPORT_MELANOMA:.0f}, so the rule leans strongly towards having someone look.</p>
    <h3>Self-check score: {score:.2f} nats</h3>
    <p>{check} {config.F_REF_PERCENTILE}% of validation photos scored below {f_ref:.2f}.</p>
    <div class="dr-pinned">{gauge_pin}</div>
    <div class="dr-gauge"><b style="width:{100 * score / top:.1f}%"></b><i style="left:{100 * f_ref / top:.1f}%"></i><small style="left:{100 * f_ref / top:.1f}%">Usual up to {f_ref:.2f}, less sure beyond</small></div>
    <p>{weight}</p>
    <h3>Agreement between image models</h3>
    <p>The five models differ by {100 * result['ensemble_std']:.1f} percentage points (standard deviation). Repeated passes of the same model differ by {100 * result['mc_std']:.1f}.</p>
    <h3>Limits</h3>
    <ul class="dr-notes">
      <li>Trained on ISIC 2017 dermoscopic photos. Results on other cameras and clinics can be worse.</li>
      <li>It sees one photo. It does not know age, history, symptoms or change over time.</li>
      <li>A changing, bleeding or worrying lesion needs a clinician, whatever this report says.</li>
    </ul>
    {_foot(3, stamp)}
  </section>
</div>"""
