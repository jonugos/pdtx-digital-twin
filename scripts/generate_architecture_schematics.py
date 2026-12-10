# Data Source: Conceptual Clinical Pathway Topologies and CarePath Bi-Directional Architecture
"""Generate pure-vector publication clinical workflow and digital twin schematics (SVG -> PDF + 320-DPI PNG)."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import fitz


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMATIC_FIG_DIR = REPO_ROOT / "outputs" / "figures" / "schematics"

C_CYAN = "#E5F4F7"
C_CREAM = "#FCF6DF"
C_ROSE = "#F8E3E6"
C_MINT = "#EAF7F0"
C_QUEUE = "#D1D5DB"
C_MIT = "#D1D5DB"
C_WHITE = "#FFFFFF"
C_DARK = "#111111"
C_SUB = "#334155"
C_BLUE_BORDER = "#1D4ED8"

FONT = "Arial, Helvetica, sans-serif"


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


class SvgCanvas:
    """Pure-vector SVG diagram helper compatible with PyMuPDF SVG rasterizer."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.els: List[str] = []

    def defs(self) -> None:
        self.els.append(
            f"""<defs>
  <marker id="arr-solid" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
    <path d="M0,0.5 L8.5,3.5 L0,6.5 Z" fill="{C_DARK}"/>
  </marker>
</defs>"""
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = C_WHITE,
        stroke: str = C_DARK,
        sw: float = 2.0,
        rx: float = 12,
        ry: Optional[float] = None,
    ) -> None:
        ry_val = rx if ry is None else ry
        self.els.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" ry="{ry_val:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'
        )

    def cap_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = C_WHITE,
        stroke: str = "none",
        sw: float = 0.0,
        rx_top: float = 0.0,
        rx_bot: float = 0.0,
    ) -> None:
        rt = max(0.0, min(rx_top, w / 2.0, h / 2.0))
        rb = max(0.0, min(rx_bot, w / 2.0, h / 2.0))
        x2, y2 = x + w, y + h
        d = " ".join([
            f"M {x + rt:.1f} {y:.1f}",
            f"L {x2 - rt:.1f} {y:.1f}",
            f"A {rt:.1f} {rt:.1f} 0 0 1 {x2:.1f} {y + rt:.1f}" if rt > 0 else f"L {x2:.1f} {y:.1f}",
            f"L {x2:.1f} {y2 - rb:.1f}",
            f"A {rb:.1f} {rb:.1f} 0 0 1 {x2 - rb:.1f} {y2:.1f}" if rb > 0 else f"L {x2:.1f} {y2:.1f}",
            f"L {x + rb:.1f} {y2:.1f}",
            f"A {rb:.1f} {rb:.1f} 0 0 1 {x:.1f} {y2 - rb:.1f}" if rb > 0 else f"L {x:.1f} {y2:.1f}",
            f"L {x:.1f} {y + rt:.1f}",
            f"A {rt:.1f} {rt:.1f} 0 0 1 {x + rt:.1f} {y:.1f}" if rt > 0 else f"L {x:.1f} {y:.1f}",
            "Z",
        ])
        self.els.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>')

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = C_DARK,
        sw: float = 1.9,
        dashed: bool = False,
    ) -> None:
        if not dashed:
            self.els.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{stroke}" stroke-width="{sw:.1f}"/>'
            )
        else:
            self.polyline([(x1, y1), (x2, y2)], dashed=True, stroke=stroke, sw=sw, arrow=False)

    def text_lines(
        self,
        cx: float,
        cy: float,
        lines: Sequence[str],
        *,
        size: float = 13.0,
        weight: str = "normal",
        fill: str = C_DARK,
        line_gap: float = 16.5,
        anchor: str = "middle",
        bold_first: bool = False,
        sub_fill: Optional[str] = None,
    ) -> None:
        n = len(lines)
        start_y = cy - ((n - 1) * line_gap) / 2.0 + size * 0.35
        for idx, line in enumerate(lines):
            fw = "bold" if (bold_first and idx == 0) else weight
            col = sub_fill if (sub_fill and bold_first and idx > 0) else fill
            fs = size if (idx == 0 or not bold_first) else max(10.2, size - 1.2)
            self.els.append(
                f'<text x="{cx:.1f}" y="{start_y + idx * line_gap:.1f}" '
                f'font-family="{FONT}" font-size="{fs:.1f}" font-weight="{fw}" '
                f'fill="{col}" text-anchor="{anchor}">{_esc(line)}</text>'
            )

    def badge(
        self,
        cx: float,
        cy: float,
        label: str,
        *,
        r: float = 14.0,
        fill: str = C_DARK,
        text_fill: str = C_WHITE,
        font_size: float = 11.5,
    ) -> None:
        if len(label) >= 4:
            pw = max(38.0, len(label) * (font_size * 0.62) + 12.0)
            ph = r * 1.75
            self.els.append(
                f'<rect x="{cx - pw/2:.1f}" y="{cy - ph/2:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
                f'rx="{ph/2:.1f}" fill="{fill}" stroke="{C_WHITE}" stroke-width="1.4"/>'
            )
            self.els.append(
                f'<text x="{cx:.1f}" y="{cy + font_size * 0.35:.1f}" font-family="{FONT}" '
                f'font-size="{font_size - 0.8:.1f}" font-weight="bold" fill="{text_fill}" text-anchor="middle">{_esc(label)}</text>'
            )
        else:
            self.els.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{C_WHITE}" stroke-width="1.4"/>'
            )
            self.els.append(
                f'<text x="{cx:.1f}" y="{cy + font_size * 0.36:.1f}" font-family="{FONT}" '
                f'font-size="{font_size:.1f}" font-weight="bold" fill="{text_fill}" text-anchor="middle">{_esc(label)}</text>'
            )

    def entry_node(
        self, cx: float, cy: float, w: float, h: float, badge: str, lines: Sequence[str],
        *, fs: float = 12.0, badge_r: float = 14.0, badge_fs: float = 11.5
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        self.rect(x, y, w, h, fill=C_WHITE, stroke=C_DARK, sw=2.1, rx=h / 2)
        if any(lines):
            self.text_lines(cx, cy, lines, size=fs, weight="bold" if len(lines) == 1 else "normal", line_gap=14.5)
        self.badge(cx - w * 0.35, y + 2, badge, r=badge_r, font_size=badge_fs)

    def terminal_node(
        self, cx: float, cy: float, w: float, h: float, badge: str, lines: Sequence[str],
        *, fs: float = 11.5, fill: str = C_WHITE, badge_r: float = 14.0, badge_fs: float = 11.5
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        self.rect(x, y, w, h, fill=fill, stroke=C_DARK, sw=2.1, rx=h / 2)
        if any(lines):
            self.text_lines(cx, cy, lines, size=fs, line_gap=14.0, bold_first=True, sub_fill=C_SUB)
        self.badge(x + w - 12, y + 3, badge, r=badge_r, font_size=badge_fs)

    def queue_node(
        self, cx: float, cy: float, w: float, h: float, badge: str, lines: Sequence[str], strip_fill: str,
        *, fs: float = 11.5, badge_r: float = 14.0, badge_fs: float = 11.5
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        strip_w = min(22.0, w * 0.32)
        self.rect(x, y, w, h, fill=C_QUEUE, stroke=C_DARK, sw=2.1, rx=min(13.0, h * 0.35))
        rad = min(13.0, h * 0.35)
        self.els.append(
            f'<path d="M{x+rad:.1f},{y:.1f} H{x+strip_w:.1f} V{y+h:.1f} H{x+rad:.1f} '
            f'A{rad:.1f},{rad:.1f} 0 0 1 {x:.1f},{y+h-rad:.1f} V{y+rad:.1f} A{rad:.1f},{rad:.1f} 0 0 1 {x+rad:.1f},{y:.1f} Z" '
            f'fill="{strip_fill}" stroke="{C_DARK}" stroke-width="1.6"/>'
        )
        for k in range(4):
            dy = y + h * (0.24 + 0.173 * k)
            self.els.append(f'<circle cx="{x + strip_w / 2:.1f}" cy="{dy:.1f}" r="{max(1.8, h * 0.038):.1f}" fill="{C_DARK}"/>')
        if any(lines):
            self.text_lines(x + strip_w + (w - strip_w) / 2, cy, lines, size=fs, line_gap=14.2, bold_first=True, sub_fill=C_SUB)
        self.badge(x + w - 10, y + 2, badge, r=badge_r, font_size=badge_fs)

    def process_node(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        badge: str,
        lines: Sequence[str],
        *,
        fill: str = C_WHITE,
        stroke: str = C_DARK,
        fs: float = 11.6,
        line_gap: float = 14.5,
        badge_pos: str = "tr",
        badge_r: float = 14.0,
        badge_fs: float = 11.5,
    ) -> None:
        x, y = cx - w / 2, cy - h / 2
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=2.1, rx=min(13.0, h * 0.32))
        if any(lines):
            self.text_lines(cx, cy, lines, size=fs, line_gap=line_gap, bold_first=True, sub_fill=C_SUB)
        bx = x + w - 10 if badge_pos == "tr" else x + 10
        self.badge(bx, y + 2, badge, r=badge_r, font_size=badge_fs)

    def diamond_node(
        self, cx: float, cy: float, w: float, h: float, badge: str, lines: Sequence[str],
        *, fs: float = 11.2, badge_r: float = 14.0, badge_fs: float = 11.5
    ) -> None:
        d_path = (
            f"M {cx:.1f} {cy - h/2:.1f} "
            f"L {cx + w/2:.1f} {cy:.1f} "
            f"L {cx:.1f} {cy + h/2:.1f} "
            f"L {cx - w/2:.1f} {cy:.1f} "
            f"L {cx:.1f} {cy - h/2:.1f} Z"
        )
        self.els.append(
            f'<path d="{d_path}" fill="{C_WHITE}" stroke="{C_DARK}" stroke-width="2.1" stroke-linejoin="round"/>'
        )
        if any(lines):
            self.text_lines(cx, cy, lines, size=fs, line_gap=13.5, bold_first=True, sub_fill=C_SUB)
        self.badge(cx + w * 0.28, cy - h * 0.34, badge, r=badge_r, font_size=badge_fs)

    def polyline(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        dashed: bool = False,
        stroke: str = C_DARK,
        sw: float = 2.0,
        arrow: bool = True,
    ) -> None:
        if not dashed:
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            mk = ' marker-end="url(#arr-solid)"' if arrow else ""
            self.els.append(
                f'<polyline points="{p_str}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" '
                f'stroke-linejoin="round"{mk}/>'
            )
            return

        # Explicit crisp dash segments (guarantees sharp dashes inside PyMuPDF vector conversion)
        dash_len, gap_len = 8.0, 5.5
        n_segs = len(pts) - 1
        for i in range(n_segs):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy)
            if dist < 1e-3:
                continue
            ux, uy = dx / dist, dy / dist
            is_last = i == n_segs - 1
            pos = 0.0
            while pos < dist:
                seg_end = min(dist, pos + dash_len)
                if is_last and arrow and dist - pos <= dash_len + gap_len:
                    # Final visible dash carries arrowhead to vertex
                    self.els.append(
                        f'<line x1="{x1 + ux*pos:.1f}" y1="{y1 + uy*pos:.1f}" '
                        f'x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw:.1f}" '
                        f'marker-end="url(#arr-solid)"/>'
                    )
                    break
                self.els.append(
                    f'<line x1="{x1 + ux*pos:.1f}" y1="{y1 + uy*pos:.1f}" '
                    f'x2="{x1 + ux*seg_end:.1f}" y2="{y1 + uy*seg_end:.1f}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'
                )
                pos += dash_len + gap_len

    def edge_label(self, x: float, y: float, text: str, *, fs: float = 10.6, bg: str = C_WHITE, pad_x: float = 5.0) -> None:
        w = max(24.0, len(text) * (fs * 0.54) + 2 * pad_x)
        h = fs + 5.5
        if bg != "none":
            self.els.append(
                f'<rect x="{x - w/2:.1f}" y="{y - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{bg}" opacity="0.94"/>'
            )
        self.els.append(
            f'<text x="{x:.1f}" y="{y + fs * 0.34:.1f}" font-family="{FONT}" font-size="{fs:.1f}" '
            f'font-weight="bold" fill="{C_SUB}" text-anchor="middle">{_esc(text)}</text>'
        )

    def render_svg(self) -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f'<rect width="100%" height="100%" fill="{C_WHITE}"/>'
        )
        return "\n".join([header, *self.els, "</svg>"])


def _export_svg_variants(svg_text: str, basename: str, out_dirs: Iterable[Path]) -> None:
    svg_bytes = svg_text.encode("utf-8")
    doc_svg = fitz.open(stream=svg_bytes, filetype="svg")
    pdf_bytes = doc_svg.convert_to_pdf()
    doc_pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    pix = doc_pdf[0].get_pixmap(dpi=320, alpha=False)
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{basename}.svg").write_bytes(svg_bytes)
        (d / f"{basename}.pdf").write_bytes(pdf_bytes)
        pix.save(str(d / f"{basename}.png"))
    doc_pdf.close()
    doc_svg.close()


def build_stepped_care_schematic() -> None:
    """Closed-loop stepped psychological care and CECR cyber-physical routing schematic."""
    c = SvgCanvas(1680, 920)
    c.defs()

    lx, ly, lw, lh = 22, 24, 946, 872
    lane_x, lane_w = lx + 46, lw - 46
    l1_y, l1_h = ly + 42, 236
    l2_y, l2_h = l1_y + l1_h, 220
    l3_y, l3_h = l2_y + l2_h, 236
    key_y, key_h = l3_y + l3_h + 12, 114

    c.rect(lx, ly, lw, lh, fill=C_WHITE, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(lx + lw / 2, ly + 21, ["Physical NHS Stepped Psychological Care & PDTx Pathway (G/G/c+G Network)"], size=16.5, weight="bold")
    c.line(lx, ly + 42, lx + lw, ly + 42, sw=2.0)

    for yy, hh, fill, title in (
        (l1_y, l1_h, C_CYAN, "Digital & Guided Self-Care"),
        (l2_y, l2_h, C_CREAM, "Step-2 PWP Care"),
        (l3_y, l3_h, C_ROSE, "Step-3 Specialist CBT"),
    ):
        c.rect(lx, yy, 46, hh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
        c.rect(lane_x, yy, lane_w, hh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
        tx, ty = lx + 27, yy + hh / 2
        c.els.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" transform="rotate(-90 {tx:.1f} {ty:.1f})" '
            f'font-family="{FONT}" font-size="14.0" font-weight="bold" fill="{C_DARK}" text-anchor="middle">{_esc(title)}</text>'
        )

    # Lane 1 nodes
    c.entry_node(134, 154, 122, 64, "E1", ["Referral Intake", "1.83M NHS; PHQ-9", "IMD 1-10, Dig. Lit."], fs=11.0)
    c.queue_node(284, 154, 124, 68, "Q1", ["Intake Queue", "18.4d 1st wait", "Weibull renege"], C_CYAN, fs=11.0)
    c.diamond_node(438, 154, 118, 92, "D1", ["Conformal", "Safe Self-", "Guided?"], fs=10.8)
    c.process_node(600, 118, 134, 56, "P1", ["Guided PDTx", "530k IET (73.9m)"], fs=11.2)
    c.process_node(600, 218, 134, 56, "P2", ["PDTx + Navigator", "2.0 FTE support"], fs=11.0)
    c.diamond_node(756, 168, 110, 86, "D2", ["Week-4", "Response", "Check?"], fs=10.8)
    c.terminal_node(890, 108, 120, 48, "T1", ["Rel. Recovery", "Primary success"], fs=10.8)
    c.terminal_node(890, 220, 120, 48, "T2", ["Digital Drop-Out", "38.2% vs 14.8%"], fs=10.8)

    # Lane 1 edges
    c.polyline([(195, 154), (222, 154)])
    c.polyline([(346, 154), (379, 154)])
    c.polyline([(438, 108), (438, 118), (533, 118)])
    c.edge_label(486, 104, "Yes", fs=10.5, bg=C_CYAN)
    c.polyline([(438, 200), (438, 218), (533, 218)])
    c.edge_label(482, 232, "Nav / Shield", fs=10.0, bg=C_CYAN)
    c.polyline([(667, 118), (694, 118), (694, 150), (710, 150)])
    c.polyline([(667, 218), (694, 218), (694, 186), (710, 186)])
    c.polyline([(811, 168), (824, 168), (824, 108), (830, 108)])
    c.edge_label(820, 92, "Resp.", fs=10.0, bg=C_CYAN)
    c.polyline([(811, 168), (824, 168), (824, 220), (830, 220)])
    c.edge_label(820, 248, "Attrition", fs=10.0, bg=C_CYAN)

    # Lane 2 nodes
    c.queue_node(284, 404, 134, 72, "Q2", ["2nd-Wait Queue", "45.3-63.5d mean", "21.7% > 90d"], C_CREAM, fs=11.0)
    c.process_node(468, 404, 138, 66, "S1", ["Step-2 PWP Pool", "6.5 FTE = 273 slots", "0.65 DNA waste"], fs=11.0)
    c.diamond_node(648, 404, 112, 86, "D3", ["Week-4 /", "Course", "Review?"], fs=10.8)
    c.terminal_node(864, 358, 136, 48, "T3", ["Rel. Recovery", "Step-2 complete"], fs=10.8)
    c.terminal_node(864, 448, 136, 48, "T4", ["Post-1st Exit", "50.3% in IMD 1"], fs=10.8)

    # Direct Step-2 connector & Lane 2 edges
    c.polyline([(284, 188), (284, 368)])
    c.edge_label(284, 326, "Direct Step-2", fs=10.0, bg=C_CREAM)
    c.polyline([(351, 404), (399, 404)])
    c.polyline([(537, 404), (592, 404)])
    c.polyline([(704, 404), (750, 404), (750, 358), (796, 358)])
    c.edge_label(748, 344, "Resp.", fs=10.0, bg=C_CREAM)
    c.polyline([(704, 404), (750, 404), (750, 448), (796, 448)])
    c.edge_label(750, 466, "Dropout", fs=10.0, bg=C_CREAM)

    # Lane 3 nodes (moved M1 slightly down and wider with badge on left so text has ample room)
    c.queue_node(284, 614, 138, 72, "Q3", ["Specialist Queue", "Direct severe +", "Wk-4 step-ups"], C_ROSE, fs=11.0)
    c.diamond_node(452, 614, 116, 86, "D4", ["Pool > 88%", "Halfin-Whitt", "Ceiling?"], fs=10.4)
    c.process_node(452, 718, 174, 46, "M1", ["Backlog & QALY Decay", "Congestion surcharge"], fill=C_MIT, fs=10.2, badge_pos="tl")
    c.process_node(624, 614, 136, 66, "S2", ["Step-3 CBT Pool", "7.5 FTE = 180 slots", "0.62 step-up eq."], fs=11.0)
    c.diamond_node(762, 614, 100, 82, "D5", ["Clinical", "Endpt?"], fs=10.4)
    c.terminal_node(888, 614, 128, 56, "T5", ["ITT Recovery", "18.3% -> paid work", "EQ-5D-3L QALYs"], fs=10.4)

    # Cross-lane escalations cleanly routed inside lane bands
    c.polyline([(134, 186), (134, 614), (215, 614)])
    c.edge_label(134, 404, "PTSD/OCD/PHQ>=20", fs=10.0, bg=C_CREAM)
    c.polyline([(756, 211), (756, 282), (242, 282), (242, 578)])
    c.edge_label(498, 282, "PDTx non-responder step-up (0.62 CBT eq.)", fs=10.0, bg=C_CYAN)
    c.polyline([(648, 447), (648, 502), (318, 502), (318, 578)])
    c.edge_label(494, 502, "Step-2 non-responder step-up (0.62 CBT eq.)", fs=10.0, bg=C_CREAM)

    # Lane 3 internal edges
    c.polyline([(353, 614), (394, 614)])
    c.polyline([(510, 614), (556, 614)])
    c.edge_label(533, 598, "No", fs=10.2, bg=C_ROSE)
    c.polyline([(452, 657), (452, 695)])
    c.edge_label(472, 676, "Yes", fs=10.0, bg=C_ROSE)
    c.polyline([(539, 718), (624, 718), (624, 647)])
    c.polyline([(692, 614), (712, 614)])
    c.polyline([(812, 614), (824, 614)])

    # Symbol Key bottom-left (crisp scaled sample icons + clean spacing)
    c.rect(lx + 12, key_y, lw - 24, key_h, fill=C_WHITE, stroke=C_DARK, sw=1.8, rx=10)
    c.text_lines(lx + 72, key_y + 18, ["Symbol Key"], size=12.5, weight="bold")
    c.entry_node(102, key_y + 52, 52, 26, "E#", [""], badge_r=9.5, badge_fs=8.5)
    c.text_lines(192, key_y + 52, ["Entry Intake"], size=11.0)
    c.queue_node(102, key_y + 92, 52, 26, "Q#", [""], C_CYAN, badge_r=9.5, badge_fs=8.5)
    c.text_lines(196, key_y + 92, ["Queue (Weibull)"], size=11.0)

    c.process_node(326, key_y + 52, 52, 26, "P/S#", [""], badge_r=10.0, badge_fs=8.0)
    c.text_lines(424, key_y + 52, ["Service Caseload"], size=11.0)
    c.process_node(326, key_y + 92, 52, 26, "M1", [""], fill=C_MIT, badge_r=9.5, badge_fs=8.5)
    c.text_lines(426, key_y + 92, ["Backlog Mitigation"], size=11.0)

    c.diamond_node(546, key_y + 52, 48, 30, "D#", [""], badge_r=9.5, badge_fs=8.5)
    c.text_lines(638, key_y + 52, ["Branch / Gate"], size=11.0)
    c.terminal_node(546, key_y + 92, 54, 26, "T#", [""], badge_r=9.5, badge_fs=8.5)
    c.text_lines(640, key_y + 92, ["Terminal Outcome"], size=11.0)

    c.polyline([(728, key_y + 52), (794, key_y + 52)], dashed=False, sw=2.1)
    c.text_lines(874, key_y + 52, ["Patient / Control"], size=11.0)
    c.polyline([(728, key_y + 92), (794, 92 + key_y)], dashed=True, sw=2.1)
    c.text_lines(874, key_y + 92, ["Data / Telemetry"], size=11.0)

    # Right Outer Frame: CECR Closed-Loop Controller & Governance Engine
    rx, ry, rw, rh = 1230, 24, 428, 872
    c.rect(rx, ry, rw, rh, fill=C_MINT, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(rx + rw / 2, ry + 24, ["CECR Closed-Loop Routing & Governance"], size=15.5, weight="bold")
    c.line(rx, ry + 46, rx + rw, ry + 46, sw=2.0)

    c.process_node(
        rx + rw / 2, 152, 366, 136, "C1",
        [
            "Cross-Fitted DR-CATE & Interior BOCPD",
            "2-fold pseudo-outcomes (10.71% overrides; -17.5% RMSE)",
            "Sherman-Morrison Bayesian linear-Gaussian updates",
            "Interior P_int >= 0.28 -> power-prior gamma_t tempering",
        ],
        fs=11.8,
    )
    c.process_node(
        rx + rw / 2, 344, 366, 136, "C2",
        [
            "Propensity-Weighted Mondrian Safety Shield",
            "6 intersectional strata (IMD 1-3, 4-7, 8-10 x Acuity)",
            "93.5%-94.2% coverage; Online ACI (gamma = 0.035)",
            "Sharp partial ID certified positive to Gamma* >= 3.50",
        ],
        fs=11.8,
    )
    c.process_node(
        rx + rw / 2, 540, 366, 142, "C3",
        [
            "Leaky Primal-Dual CECR Router",
            "Thompson draw over conformal safe set A_safe(X_i)",
            "Queue shadow pricing: nu_CBT (0.62*p_su) & Halfin-Whitt",
            "Deprivation bonus mu_dep & shield s_g = 0.72 (parity >= 0.81)",
        ],
        fs=11.8,
    )
    c.process_node(
        rx + rw / 2, 764, 366, 184, "G1",
        [
            "Commissioning & Non-SUTVA Safety Governance",
            "Cholesky SK qEHVI knee: 6.32 PWP / 9.68 CBT / 2.91 Nav FTE",
            "Picard fluid eq. decomposes +GBP 51-124/pt queue spillover",
            "Anytime-valid betting e-process: E_1282 = 1,062.8 >= 20",
            "Stratified audit across 42 NHS England ICBs (0.863 parity)",
        ],
        fill=C_WHITE, stroke=C_BLUE_BORDER, fs=11.6,
    )

    c.polyline([(rx + rw / 2, 220), (rx + rw / 2, 276)], dashed=True)
    c.polyline([(rx + rw / 2, 412), (rx + rw / 2, 469)], dashed=True)
    c.polyline([(rx + rw / 2, 611), (rx + rw / 2, 672)], dashed=False)
    c.polyline([(rx + rw - 16, 764), (rx + rw - 16, 152), (rx + rw / 2 + 183, 152)], dashed=True)

    # Center Coupling Channels (A1, A2, A3) with true dashed lines
    c.polyline([(968, 152), (1230, 152)], dashed=True, sw=2.3)
    c.badge(1196, 152, "A1")
    c.text_lines(1082, 114, ["Operational Telemetry", "Pool loads rho_k(t), 1st+2nd", "waits W_a, IMD & dropout logs"], size=11.6, bold_first=True)

    c.rect(998, 366, 202, 116, fill=C_WHITE, stroke=C_DARK, sw=2.0, rx=12)
    c.text_lines(
        1099, 424,
        ["Equity-Shielded Actions", "Safe arm a* at D1 / D3", "Capacity shield at D4", "Kriging workforce knee"],
        size=11.5, bold_first=True, line_gap=16.5,
    )
    c.line(1230, 424, 1200, 424, sw=2.3)
    c.polyline([(998, 424), (968, 424)], sw=2.3)
    c.badge(998, 424, "A2")

    c.polyline([(968, 704), (1230, 704)], dashed=True, sw=2.3)
    c.badge(1196, 704, "A3")
    c.text_lines(1082, 662, ["Realized Outcomes", "PHQ-9/GAD-7 recovery, QALYs,", "DNA waste & e-process update"], size=11.6, bold_first=True)

    _export_svg_variants(
        c.render_svg(),
        "stepped_care_cec3t_pathway",
        [SCHEMATIC_FIG_DIR],
    )
    print("[Schematics] Exported stepped_care_cec3t_pathway.{svg,pdf,png}")


def build_multiscale_twin_schematic() -> None:
    """Two-panel vector pathway topology and bi-directional cyber-physical digital twin architecture."""
    c = SvgCanvas(1680, 1480)
    c.defs()

    # =========================================================================
    # PANEL A: Typed Multi-Tier Clinical Pathway Graph G = (V, E)
    # =========================================================================
    c.text_lines(36, 24, ["a | Typed Multi-Tier Patient Flow Graph G = (V, E) Across Primary, Secondary, and Urgent Lanes"], size=17.0, weight="bold", anchor="start")
    ax, ay, aw = 24, 46, 1632
    alane_x, alane_w = ax + 48, aw - 48
    h1, h2, h3 = 216, 248, 214
    y1, y2, y3 = ay, ay + h1, ay + h1 + h2

    for yy, hh, fill, label in (
        (y1, h1, C_CYAN, "Primary / Low-Intensity"),
        (y2, h2, C_CREAM, "Secondary / Specialist"),
        (y3, h3, C_ROSE, "Urgent & Acute Care"),
    ):
        c.rect(ax, yy, 48, hh, fill=fill, stroke=C_DARK, sw=2.0, rx=0)
        c.rect(alane_x, yy, alane_w, hh, fill=fill, stroke=C_DARK, sw=2.0, rx=0)
        tx, ty = ax + 29, yy + hh / 2
        c.els.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" transform="rotate(-90 {tx:.1f} {ty:.1f})" '
            f'font-family="{FONT}" font-size="14.5" font-weight="bold" fill="{C_DARK}" text-anchor="middle">{_esc(label)}</text>'
        )

    c.entry_node(158, 152, 134, 68, "E1", ["Entry:", "Primary /", "Step-1 Intake"], fs=12.0)
    c.queue_node(346, 152, 134, 72, "Q1", ["Access Queue", "Patience zeta_q"], C_CYAN, fs=12.0)
    c.process_node(542, 152, 146, 72, "P1", ["Assessment +", "Initial Manage"], fs=12.0)
    c.diamond_node(740, 152, 134, 102, "D1", ["Manage in", "Primary /", "Digital?"], fs=11.5)
    c.process_node(946, 126, 142, 64, "P2", ["Care Episode", "Hold tau_j"], fs=12.0)
    c.process_node(740, 232, 178, 48, "P3", ["Referral to Specialist"], fs=11.5)
    c.diamond_node(1148, 126, 132, 98, "D2", ["Disposition", "After", "Review?"], fs=11.5)
    c.terminal_node(1488, 92, 174, 48, "T1", ["Lost to Follow-Up"], fs=12.0)
    c.terminal_node(1488, 178, 174, 52, "T2", ["Discharged to", "Routine Care"], fs=11.5)

    c.polyline([(225, 152), (279, 152)])
    c.polyline([(413, 152), (469, 152)])
    c.polyline([(615, 152), (673, 152)])
    c.polyline([(807, 152), (838, 152), (838, 126), (875, 126)])
    c.edge_label(838, 112, "Yes", fs=11.0, bg=C_CYAN)
    c.polyline([(740, 203), (740, 208)])
    c.edge_label(760, 203, "No", fs=11.0, bg=C_CYAN)
    c.polyline([(1017, 126), (1082, 126)])
    c.polyline([(1148, 77), (1148, 60), (946, 60), (946, 94)])
    c.edge_label(1047, 58, "Continue care", fs=11.0, bg=C_CYAN)
    c.polyline([(1214, 126), (1308, 126), (1308, 92), (1401, 92)])
    c.polyline([(1214, 126), (1308, 126), (1308, 178), (1401, 178)])
    c.polyline([(1148, 175), (1148, 232), (829, 232)])
    c.edge_label(988, 220, "Escalate / non-responder", fs=10.8, bg=C_CYAN)

    c.queue_node(346, 366, 134, 72, "Q2", ["Access Queue", "Triage + wait"], C_CREAM, fs=12.0)
    c.process_node(528, 366, 134, 68, "S1", ["Triage +", "Eligibility"], fs=12.0)
    c.diamond_node(704, 366, 124, 96, "D3", ["Accept", "Into", "Pathway?"], fs=11.2)
    c.queue_node(868, 366, 134, 72, "Q3", ["Start Queue", "2nd-wait pool"], C_CREAM, fs=12.0)
    c.diamond_node(1038, 366, 122, 96, "D4", ["Capacity", "Breach", "(> HW)?"], fs=11.2)
    c.process_node(1038, 466, 152, 56, "M1", ["Backlog Mgmt /", "Surge Shelter"], fill=C_MIT, fs=11.2)
    c.process_node(1224, 366, 136, 70, "S2", ["Specialist Pool", "Panel tau_j"], fs=12.0)
    c.diamond_node(1396, 366, 126, 98, "D5", ["Disposition", "After", "Review?"], fs=11.2)
    c.terminal_node(1564, 322, 158, 48, "T3", ["Lost to Follow-Up"], fs=11.5)
    c.terminal_node(1564, 424, 158, 52, "T4", ["Discharged to", "Routine Care"], fs=11.5)

    # Dashed cross-lane telemetry/admin sync
    c.polyline([(740, 256), (740, 286), (346, 286), (346, 330)], dashed=True)
    c.edge_label(540, 286, "Admin & referral state sync", fs=11.0, bg=C_WHITE)

    c.polyline([(413, 366), (461, 366)])
    c.polyline([(595, 366), (642, 366)])
    c.polyline([(766, 366), (801, 366)])
    c.edge_label(783, 352, "Yes", fs=10.8, bg=C_CREAM)
    c.polyline([(704, 414), (704, 434), (242, 434), (242, 166), (279, 166)])
    c.edge_label(540, 446, "No -> return to Primary Care", fs=10.5, bg=C_CREAM)

    c.polyline([(935, 366), (977, 366)])
    c.polyline([(1099, 366), (1156, 366)])
    c.edge_label(1126, 352, "No", fs=10.8, bg=C_CREAM)
    c.polyline([(1038, 414), (1038, 438)])
    c.edge_label(1058, 424, "Yes", fs=10.5, bg=C_CREAM)
    c.polyline([(962, 466), (868, 466), (868, 402)])
    c.edge_label(912, 478, "Extended wait", fs=10.2, bg=C_CREAM)
    c.polyline([(1292, 366), (1333, 366)])
    c.polyline([(1396, 317), (1396, 294), (1224, 294), (1224, 331)])
    c.edge_label(1310, 292, "Continue care", fs=10.8, bg=C_CREAM)
    c.polyline([(1459, 366), (1474, 366), (1474, 322), (1485, 322)])
    c.polyline([(1459, 366), (1474, 366), (1474, 424), (1485, 424)])

    c.entry_node(158, 608, 134, 68, "E2", ["Entry:", "Urgent /", "Acute Care"], fs=12.0)
    c.queue_node(346, 608, 134, 72, "Q4", ["Urgent Care", "Queue"], C_ROSE, fs=12.0)
    c.process_node(542, 608, 134, 68, "U1", ["Urgent", "Episode"], fs=12.0)
    c.diamond_node(736, 608, 134, 102, "D6", ["Disposition", "After", "Urgent Care?"], fs=11.2)
    c.terminal_node(950, 608, 168, 56, "T5", ["Discharged to", "Routine Care"], fs=12.0)

    c.polyline([(225, 608), (279, 608)])
    c.polyline([(413, 608), (475, 608)])
    c.polyline([(609, 608), (669, 608)])
    c.polyline([(803, 608), (866, 608)])
    c.polyline([(736, 557), (736, 526), (196, 526), (196, 178), (279, 178)])
    c.edge_label(292, 540, "Initiate Primary", fs=10.5, bg=C_ROSE)
    c.polyline([(736, 526), (392, 526), (392, 402)])
    c.edge_label(472, 540, "Initiate Secondary", fs=10.5, bg=C_ROSE)

    # Panel A Symbol Key
    kx, ky, kw, kh = 1072, 534, 568, 176
    c.rect(kx, ky, kw, kh, fill=C_WHITE, stroke=C_DARK, sw=1.8, rx=12)
    c.text_lines(kx + 66, ky + 22, ["Symbol Key"], size=13.5, weight="bold")
    c.entry_node(1134, ky + 66, 62, 30, "E#", [""], badge_r=10.5, badge_fs=9.5)
    c.text_lines(1248, ky + 66, ["Entry node (V_E)"], size=11.8)
    c.queue_node(1134, ky + 112, 62, 30, "Q#", [""], C_CYAN, badge_r=10.5, badge_fs=9.5)
    c.text_lines(1248, ky + 112, ["Queue wait (V_Q)"], size=11.8)
    c.process_node(1134, ky + 154, 62, 26, "M1", [""], fill=C_MIT, badge_r=10.0, badge_fs=9.0)
    c.text_lines(1248, ky + 154, ["Mitigation (V_M)"], size=11.8)

    c.process_node(1378, ky + 66, 64, 30, "P/S/U", [""], badge_r=10.0, badge_fs=8.5)
    c.text_lines(1522, ky + 66, ["Service Activity (V_S)"], size=11.8)
    c.diamond_node(1378, ky + 112, 54, 32, "D#", [""], badge_r=10.0, badge_fs=9.0)
    c.text_lines(1522, ky + 112, ["Decision Gate (V_D)"], size=11.8)
    c.polyline([(1344, ky + 146), (1412, ky + 146)], sw=2.1)
    c.text_lines(1522, ky + 146, ["Patient Flow"], size=11.8)
    c.polyline([(1344, ky + 166), (1412, ky + 166)], dashed=True, sw=2.1)
    c.text_lines(1522, ky + 166, ["Telemetry / Referral"], size=11.8)

    # =========================================================================
    # PANEL B: Bi-Directional Multi-Scale State-Space Twin (DT1 <-> DT2 <-> DT3)
    # =========================================================================
    c.text_lines(36, 756, ["b | Bi-Directional Multi-Scale Cyber-Physical Architecture (DT1 Assimilation <-> DT2 Cloned DES <-> DT3 MPC)"], size=17.0, weight="bold", anchor="start")
    bx, by, bw, bh = 24, 778, 600, 676
    c.rect(bx, by, bw, bh, fill=C_WHITE, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(bx + bw / 2, by + 22, ["Physical Clinical Service Plant S_k"], size=16.0, weight="bold")
    c.line(bx, by + 44, bx + bw, by + 44, sw=2.0)

    bh1, bh2, bh3 = 186, 266, 180
    by1, by2, by3 = by + 44, by + 44 + 186, by + 44 + 186 + 266
    for yy, hh, fill, lbl in (
        (by1, bh1, C_CYAN, "Primary care"),
        (by2, bh2, C_CREAM, "Secondary care"),
        (by3, bh3, C_ROSE, "Urgent care"),
    ):
        is_last = (yy == by3)
        if is_last:
            c.cap_rect(bx, yy, bw, hh, fill=fill, stroke="none", rx_bot=16)
            c.line(bx, yy, bx + bw, yy, sw=1.8)
            c.line(bx + 44, yy, bx + 44, yy + hh, sw=1.8)
            c.rect(bx, by, bw, bh, fill="none", stroke=C_DARK, sw=2.3, rx=16)
        else:
            c.rect(bx, yy, 44, hh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
            c.rect(bx + 44, yy, bw - 44, hh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
        tx, ty = bx + 26, yy + hh / 2
        c.els.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" transform="rotate(-90 {tx:.1f} {ty:.1f})" '
            f'font-family="{FONT}" font-size="14.0" font-weight="bold" fill="{C_DARK}" text-anchor="middle">{_esc(lbl)}</text>'
        )

    c.queue_node(148, by1 + 92, 108, 66, "Q1", ["Access", "queue"], C_CYAN, fs=12.0)
    c.diamond_node(292, by1 + 92, 114, 90, "D1", ["Manage", "Primary?"], fs=11.5)
    c.diamond_node(442, by1 + 92, 114, 90, "D2", ["Week-2/4", "Review?"], fs=11.5)
    c.polyline([(202, by1 + 92), (235, by1 + 92)])
    c.polyline([(349, by1 + 92), (385, by1 + 92)])

    c.queue_node(148, by2 + 86, 108, 66, "Q2", ["Access", "queue"], C_CREAM, fs=12.0)
    c.diamond_node(284, by2 + 86, 106, 86, "D3", ["Accept", "Path?"], fs=11.2)
    c.queue_node(416, by2 + 86, 108, 66, "Q3", ["Start", "queue"], C_CREAM, fs=12.0)
    c.diamond_node(546, by2 + 86, 104, 86, "D4", ["Pool", "Breach?"], fs=11.2)
    c.process_node(416, by2 + 206, 120, 56, "M1", ["Backlog /", "MPC Flex"], fill=C_MIT, fs=11.2)
    c.diamond_node(546, by2 + 206, 104, 86, "D5", ["Step", "Review?"], fs=11.2)
    c.polyline([(202, by2 + 86), (231, by2 + 86)])
    c.polyline([(337, by2 + 86), (362, by2 + 86)])
    c.polyline([(470, by2 + 86), (494, by2 + 86)])  # Perfectly horizontal!
    c.polyline([(546, by2 + 129), (476, by2 + 178)])
    c.polyline([(476, by2 + 206), (494, by2 + 206)])

    c.queue_node(148, by3 + 90, 108, 66, "Q4", ["Urgent", "queue"], C_ROSE, fs=12.0)
    c.diamond_node(292, by3 + 90, 114, 90, "D6", ["Urgent", "Dispos.?"], fs=11.5)
    c.terminal_node(496, by3 + 54, 152, 46, "T2,4,5", ["Discharged"], fs=12.0)
    c.terminal_node(496, by3 + 128, 152, 46, "T1,T3", ["Lost / Dropout"], fs=12.0)
    c.polyline([(202, by3 + 90), (235, by3 + 90)])

    # Center Coupling Channels (dashed telemetry lines strictly dashed)
    c.polyline([(624, 916), (986, 916)], dashed=True, sw=2.4)
    c.badge(944, 916, "A1")
    c.text_lines(
        794, 874,
        ["Multi-Scale Operational Signals O_k", "30d inflows/caseload y_t + wkly PHQ-9 & IET min"],
        size=12.2, bold_first=True, line_gap=16.5,
    )

    c.rect(678, 1046, 258, 134, fill=C_WHITE, stroke=C_DARK, sw=2.2, rx=14)
    c.text_lines(
        807, 1113,
        ["Bi-Directional Actuation U_k", "MPC clinic posture at D4 / M1", "Leaky duals nu_c, mu_dep at D1-D3", "Wk-2 Kalman rescue (10.1d lead)"],
        size=11.8, bold_first=True, line_gap=17.5,
    )
    c.line(986, 1113, 936, 1113, sw=2.4)
    c.polyline([(678, 1113), (624, 1113)], sw=2.4)
    c.badge(666, 1113, "A2")

    c.polyline([(624, 1346), (986, 1346)], dashed=True, sw=2.4)
    c.badge(944, 1346, "A3")
    c.text_lines(
        794, 1304,
        ["Observed Outcomes & Innovations", "Endpoint recovery, dropouts x_b, & chi2 NIS residuals"],
        size=12.2, bold_first=True, line_gap=16.5,
    )

    c.rect(690, 1384, 232, 66, fill=C_WHITE, stroke=C_DARK, sw=1.8, rx=12)
    c.polyline([(708, 1404), (766, 1404)], sw=2.1)
    c.text_lines(844, 1404, ["Actuation / control"], size=11.8)
    c.polyline([(708, 1432), (766, 1432)], dashed=True, sw=2.1)
    c.text_lines(844, 1432, ["Data / telemetry"], size=11.8)

    # Right Outer Frame: Simulated Bi-Directional Digital Twin (DT1, DT2, DT3)
    rx, ry, rw, rh = 986, 778, 434, 676
    c.rect(rx, ry, rw, rh, fill=C_MINT, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(rx + rw / 2, ry + 26, ["Simulated Multi-Scale Digital Twin D_k"], size=16.0, weight="bold")
    c.line(rx, ry + 48, rx + rw, ry + 48, sw=2.0)

    c.process_node(
        rx + rw / 2, 926, 360, 142, "DT1",
        [
            "Multi-Scale State Estimation",
            "5D Physics-Informed SMC z_t (0.17 ms/mo; 2.42% MAPE)",
            "2D Patient Kalman Filter s_{i,w} (0.23 ms/pt; AUC 0.808)",
            "Interior BOCPD P_int -> power-prior tempering gamma_t",
        ],
        fs=11.6,
    )

    dt2_cx, dt2_cy, dt2_w, dt2_h = rx + rw / 2, 1138, 360, 150
    dt2_x, dt2_y = dt2_cx - dt2_w / 2, dt2_cy - dt2_h / 2
    bh_band = dt2_h / 3.0
    c.cap_rect(dt2_x, dt2_y, dt2_w, bh_band, fill=C_CYAN, rx_top=13, rx_bot=0)
    c.cap_rect(dt2_x, dt2_y + bh_band, dt2_w, bh_band, fill=C_CREAM, rx_top=0, rx_bot=0)
    c.cap_rect(dt2_x, dt2_y + 2 * bh_band, dt2_w, bh_band, fill=C_ROSE, rx_top=0, rx_bot=13)
    c.line(dt2_x + 1, dt2_y + bh_band, dt2_x + dt2_w - 1, dt2_y + bh_band, stroke="#CBD5E1", sw=0.8)
    c.line(dt2_x + 1, dt2_y + 2 * bh_band, dt2_x + dt2_w - 1, dt2_y + 2 * bh_band, stroke="#CBD5E1", sw=0.8)
    c.rect(dt2_x, dt2_y, dt2_w, dt2_h, fill="none", stroke=C_DARK, sw=2.1, rx=13)
    c.text_lines(
        dt2_cx, dt2_y + bh_band * 0.50,
        ["Warm-Start Cloned G/G/c+G DES"],
        size=12.0, weight="bold", fill=C_DARK,
    )
    c.text_lines(
        dt2_cx, dt2_y + bh_band * 1.50,
        ["Serialized Snapshot (357 active, 49 queued)", "Forward rollout across Q, D, M, T pools"],
        size=10.6, fill=C_SUB, line_gap=15.0,
    )
    c.text_lines(
        dt2_cx, dt2_y + bh_band * 2.50,
        ["Total-Variance UQ: \u03c3_tot\u00b2 = \u03c3_ep\u00b2 + \u03c3_al\u00b2"],
        size=10.8, fill=C_SUB,
    )
    c.badge(dt2_x + dt2_w - 12, dt2_y + 2, "DT2")

    c.process_node(
        rx + rw / 2, 1346, 360, 136, "DT3",
        [
            "Bi-Directional MPC & Dual Optimiser",
            "Evaluates 4 MPC postures on cloned particles W_k",
            "Leaky dual prices nu_c, mu_dep + Wk-2 rescue gate",
            "Update Bayesian precision via Sherman-Morrison",
        ],
        fs=11.6,
    )

    c.polyline([(rx + rw / 2, 997), (rx + rw / 2, 1064)], dashed=True)
    c.polyline([(rx + rw / 2, 1212), (rx + rw / 2, 1278)], dashed=True)
    c.polyline([(rx + rw - 18, 1346), (rx + rw - 18, 926), (rx + rw / 2 + 180, 926)], dashed=True)

    # Rightmost VVUQ & Safety Governance Box
    sx, sy, sw, sh = 1446, 1088, 210, 290
    c.rect(sx, sy, sw, sh, fill=C_WHITE, stroke=C_DARK, sw=2.2, rx=14)
    c.text_lines(
        sx + sw / 2, sy + 36,
        ["VVUQ & Safety", "Governance"],
        size=13.5, weight="bold", line_gap=18.0,
    )
    c.line(sx + 16, sy + 68, sx + sw - 16, sy + 68, sw=1.4)
    c.text_lines(
        sx + sw / 2, sy + 178,
        [
            "ASME V&V 40 High",
            "2D NIS < chi2 (5.99)",
            "Stratified conformal",
            "risk mask",
            "Equity floor (>= 0.75)",
            "Typed state contracts",
        ],
        size=11.8, fill=C_SUB, line_gap=24.0,
    )
    c.line(rx + rw / 2 + 180, 1346, sx, 1346, sw=2.1)
    c.line(rx + rw / 2 + 180, 1138, sx, 1138, sw=1.8, dashed=True)

    _export_svg_variants(
        c.render_svg(),
        "typed_pathway_and_multiscale_twin",
        [SCHEMATIC_FIG_DIR],
    )
    print("[Schematics] Exported typed_pathway_and_multiscale_twin.{svg,pdf,png}")


def build_graphical_abstract_schematic() -> None:
    """Pure-vector cyber-physical multi-scale graphical abstract (zero nested mini-charts)."""
    c = SvgCanvas(1720, 744)
    c.defs()

    c.text_lines(
        860, 28,
        ["CarePath Bi-Directional Multi-Scale Healthcare Digital Twin (DT1 - DT2 - DT3)"],
        size=20.0, weight="bold",
    )

    # =========================================================================
    # LEFT ZONE: Physical Multi-Tier Clinical Service
    # =========================================================================
    px, py, pw, ph = 24, 58, 576, 492
    c.rect(px, py, pw, ph, fill=C_WHITE, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(px + pw / 2, py + 22, ["Physical Multi-Tier Clinical Service"], size=16.2, weight="bold")
    c.line(px, py + 42, px + pw, py + 42, sw=2.0)

    lh = 150
    ly1, ly2, ly3 = py + 42, py + 42 + lh, py + 42 + 2 * lh
    for yy, fill, tab_lbl in (
        (ly1, C_CYAN, "Primary / Digital"),
        (ly2, C_CREAM, "Specialist Pool"),
        (ly3, C_ROSE, "Escalation & Exit"),
    ):
        if yy == ly3:
            c.cap_rect(px, yy, pw, lh, fill=fill, stroke="none", rx_bot=16)
            c.line(px, yy, px + pw, yy, sw=1.8)
            c.line(px + 42, yy, px + 42, yy + lh, sw=1.8)
            c.rect(px, py, pw, ph, fill="none", stroke=C_DARK, sw=2.3, rx=16)
        else:
            c.rect(px, yy, 42, lh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
            c.rect(px + 42, yy, pw - 42, lh, fill=fill, stroke=C_DARK, sw=1.8, rx=0)
        tx, ty = px + 26, yy + lh / 2
        c.els.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" transform="rotate(-90 {tx:.1f} {ty:.1f})" '
            f'font-family="{FONT}" font-size="13.5" font-weight="bold" fill="{C_DARK}" text-anchor="middle">{_esc(tab_lbl)}</text>'
        )

    # Lane 1 nodes
    c.entry_node(134, 160, 120, 54, "E1", ["Referral", "Intake"], fs=12.0, badge_r=13.5, badge_fs=11.0)
    c.queue_node(292, 160, 134, 58, "Q1", ["Access Queue", "Patience timer"], C_CYAN, fs=11.8, badge_r=13.5, badge_fs=11.0)
    c.process_node(488, 160, 166, 58, "P1", ["Guided / Nav PDTx", "Wkly PHQ-9 + min"], fs=11.8, badge_r=13.5, badge_fs=11.0)
    c.polyline([(194, 160), (225, 160)], sw=2.1)
    c.polyline([(359, 160), (405, 160)], sw=2.1)

    # Lane 2 nodes & step-up connector
    c.queue_node(196, 324, 174, 62, "Q2", ["2nd-Wait Queue", "49 queued cloned"], C_CREAM, fs=11.8, badge_r=13.5, badge_fs=11.0)
    c.process_node(456, 324, 210, 62, "S2", ["Active Clinician Panels", "357 occupied slots"], fs=12.0, badge_r=13.5, badge_fs=11.0)
    c.polyline([(488, 189), (488, 228), (196, 228), (196, 293)], sw=2.0)
    c.edge_label(342, 228, "Step-up escalation", fs=11.0, bg=C_CYAN)
    c.polyline([(283, 324), (351, 324)], sw=2.1)

    # Lane 3 nodes & connector
    c.diamond_node(182, 474, 134, 86, "D4", ["Overload /", "Drift?"], fs=11.5, badge_r=13.5, badge_fs=11.0)
    c.process_node(354, 474, 138, 56, "M1", ["MPC Flex", "Buffer"], fill=C_MIT, fs=11.8, badge_r=13.5, badge_fs=11.0)
    c.terminal_node(514, 474, 134, 56, "T5", ["Recovery &", "Equity"], fs=11.8, badge_r=13.5, badge_fs=11.0)
    c.polyline([(456, 355), (456, 384), (182, 384), (182, 431)], sw=2.0)
    c.polyline([(249, 474), (285, 474)], sw=2.1)
    c.polyline([(423, 474), (447, 474)], sw=2.1)

    # =========================================================================
    # CENTER ZONE: Bi-Directional Cyber-Physical Channels (A1, A2, A3)
    # =========================================================================
    c.polyline([(600, 154), (1040, 154)], dashed=True, sw=2.4)
    c.badge(1002, 154, "A1")
    c.text_lines(
        812, 114,
        ["Multi-Rate Telemetry & Queue Snapshot", "30d MHSDS + live snapshot Wk + weekly PHQ-9"],
        size=12.8, bold_first=True, line_gap=18.0,
    )

    c.rect(640, 242, 360, 128, fill=C_WHITE, stroke=C_DARK, sw=2.2, rx=14)
    c.text_lines(
        822, 306,
        [
            "Bi-Directional Closed-Loop Actuation",
            "MPC clinic staffing posture (D4, M1)",
            "Queue & equity duals + Wk-2 rescue",
        ],
        size=15.0, bold_first=True, line_gap=24.0,
    )
    c.line(1040, 306, 1000, 306, sw=2.4)
    c.polyline([(640, 306), (600, 306)], sw=2.4)
    c.badge(640, 306, "A2")

    c.polyline([(600, 466), (1040, 466)], dashed=True, sw=2.4)
    c.badge(1002, 466, "A3")
    c.text_lines(
        812, 426,
        ["Observed Outcomes & Innovations", "Endpoint recovery, dropouts & \u03c7\u00b2 NIS"],
        size=12.8, bold_first=True, line_gap=18.0,
    )

    # =========================================================================
    # RIGHT ZONE: CarePath Multi-Scale Digital Twin (DT1 -> DT2 -> DT3)
    # =========================================================================
    rx, ry, rw, rh = 1040, 58, 656, 492
    c.rect(rx, ry, rw, rh, fill=C_MINT, stroke=C_DARK, sw=2.3, rx=16)
    c.text_lines(rx + rw / 2, ry + 22, ["CarePath Multi-Scale Digital Twin"], size=16.2, weight="bold")
    c.line(rx, ry + 42, rx + rw, ry + 42, sw=2.0)

    tcx = 1356
    c.process_node(
        tcx, 166, 592, 110, "DT1",
        [
            "Multi-Rate Bayesian State Estimation",
            "5D Macro SMC (45m MHSDS, 0.17 ms/mo, ASME V&V 40 High)",
            "2D Patient Kalman Filter (0.23 ms/pt) + Step-23 Interior BOCPD",
        ],
        fs=15.2,
        line_gap=23.0,
    )

    dt2_w, dt2_h = 592, 117
    dt2_x, dt2_y = tcx - dt2_w / 2, 314 - dt2_h / 2
    bh_band = dt2_h / 3.0
    c.cap_rect(dt2_x, dt2_y, dt2_w, bh_band, fill=C_CYAN, rx_top=13, rx_bot=0)
    c.cap_rect(dt2_x, dt2_y + bh_band, dt2_w, bh_band, fill=C_CREAM, rx_top=0, rx_bot=0)
    c.cap_rect(dt2_x, dt2_y + 2 * bh_band, dt2_w, bh_band, fill=C_ROSE, rx_top=0, rx_bot=13)
    c.line(dt2_x + 1, dt2_y + bh_band, dt2_x + dt2_w - 1, dt2_y + bh_band, stroke="#CBD5E1", sw=0.9)
    c.line(dt2_x + 1, dt2_y + 2 * bh_band, dt2_x + dt2_w - 1, dt2_y + 2 * bh_band, stroke="#CBD5E1", sw=0.9)
    c.rect(dt2_x, dt2_y, dt2_w, dt2_h, fill="none", stroke=C_DARK, sw=2.2, rx=13)
    c.text_lines(
        tcx, dt2_y + bh_band * 0.50,
        ["Warm-Start Cloned G/G/c+G Queue Replica"],
        size=15.6, weight="bold", fill=C_DARK,
    )
    c.text_lines(
        tcx, dt2_y + bh_band * 1.50,
        ["Restores 357 active panels, 49 queue timers & dual prices"],
        size=14.4, fill=C_SUB,
    )
    c.text_lines(
        tcx, dt2_y + bh_band * 2.50,
        ["Law-of-Total-Variance UQ: Epistemic + Aleatoric Wait Bands"],
        size=14.4, fill=C_SUB,
    )
    c.badge(dt2_x + dt2_w - 10, dt2_y + 2, "DT2")

    c.process_node(
        tcx, 462, 592, 110, "DT3",
        [
            "Safety-Shielded MPC & CECR Controller",
            "Scores 4 receding-horizon postures on cloned particles",
            "Stratified conformal risk mask & \u2265 0.75 equity parity floor",
        ],
        fs=15.2,
        line_gap=23.0,
    )

    c.polyline([(tcx, 221), (tcx, 255)], dashed=True, sw=2.0)
    c.polyline([(tcx, 372), (tcx, 407)], dashed=True, sw=2.0)
    c.polyline([(tcx + 296, 462), (1676, 462), (1676, 166), (tcx + 296, 166)], dashed=True, sw=2.0)

    # =========================================================================
    # BOTTOM VERIFIED KPI STRIP (4 Metric Cards Across Full Canvas Width)
    # =========================================================================
    kpis = [
        (
            24, "#1D4ED8", "#EFF6FF",
            "-69.7% Transient Wait Error",
            "Live queue cloning (2.62d vs. 8.64d MAE)",
            "-71.1% tail CVaR90 error (p = 2.0 \u00d7 10\u207b\u2076)",
        ),
        (
            457, "#047857", "#ECFDF5",
            "2.42% Caseload Forecast MAPE",
            "45-month 5D SMC (2.85% CRPS, 91.0 ESS)",
            "97.7% inside \u03c7\u00b2 NIS envelope",
        ),
        (
            890, "#0F766E", "#F0FDFA",
            "0.808 Week-3 Non-Recovery AUC",
            "1,200-patient Kalman rescue (10.1-day lead)",
            "-47.3% dropout | -81.4% CBT step-ups",
        ),
        (
            1323, "#B45309", "#FEFCE8",
            "+\u00a3797k Closed-Loop Gain",
            "Level 3 Twin vs. open-loop Digital Model",
            "Portable across 3 service topologies",
        ),
    ]
    kw, kh, ky = 397, 148, 572
    for kx, ec, fc, headline, line1, line2 in kpis:
        c.rect(kx, ky, kw, kh, fill=fc, stroke="none", sw=0.0, rx=14)
        c.cap_rect(kx, ky, kw, 48, fill=ec, stroke="none", sw=0.0, rx_top=14, rx_bot=0)
        c.rect(kx, ky, kw, kh, fill="none", stroke=ec, sw=2.2, rx=14)
        c.text_lines(kx + kw / 2, ky + 25, [headline], size=17.5, weight="bold", fill=C_WHITE)
        c.text_lines(kx + kw / 2, ky + 98, [line1, line2], size=15.4, fill=C_DARK, line_gap=28.5)

    _export_svg_variants(
        c.render_svg(),
        "graphical_abstract",
        [SCHEMATIC_FIG_DIR],
    )
    print("[Schematics] Exported graphical_abstract.{svg,pdf,png}")


def main() -> None:
    build_stepped_care_schematic()
    build_multiscale_twin_schematic()
    build_graphical_abstract_schematic()


if __name__ == "__main__":
    main()
