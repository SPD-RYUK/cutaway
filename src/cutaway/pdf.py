"""Write the figure as a vector PDF 1.4 document with zero external dependencies."""

import math

from cutaway.drawing import Circle, Label, Line, Polygon, compose, flatten_shapes
from cutaway.group import Diagram
from cutaway.layout import Point, Scene
from cutaway.style import THEMES, Theme

_CIRCLE_KAPPA = 0.5522847498

# Approximate Helvetica character widths in 1/1000 em for baseline centering.
_HELVETICA_WIDTHS: dict[str, int] = {
    " ": 278,
    "!": 278,
    '"': 355,
    "#": 556,
    "$": 556,
    "%": 889,
    "&": 667,
    "'": 191,
    "(": 333,
    ")": 333,
    "*": 389,
    "+": 584,
    ",": 278,
    "-": 333,
    ".": 278,
    "/": 278,
    "0": 556,
    "1": 556,
    "2": 556,
    "3": 556,
    "4": 556,
    "5": 556,
    "6": 556,
    "7": 556,
    "8": 556,
    "9": 556,
    ":": 278,
    ";": 278,
    "<": 584,
    "=": 584,
    ">": 584,
    "?": 556,
    "@": 1015,
    "A": 667,
    "B": 667,
    "C": 722,
    "D": 722,
    "E": 667,
    "F": 611,
    "G": 778,
    "H": 722,
    "I": 278,
    "J": 500,
    "K": 667,
    "L": 556,
    "M": 833,
    "N": 722,
    "O": 778,
    "P": 667,
    "Q": 778,
    "R": 722,
    "S": 667,
    "T": 611,
    "U": 722,
    "V": 667,
    "W": 944,
    "X": 667,
    "Y": 667,
    "Z": 611,
    "[": 278,
    "\\": 278,
    "]": 278,
    "^": 469,
    "_": 556,
    "`": 333,
    "a": 556,
    "b": 556,
    "c": 500,
    "d": 556,
    "e": 556,
    "f": 278,
    "g": 556,
    "h": 556,
    "i": 222,
    "j": 222,
    "k": 500,
    "l": 222,
    "m": 833,
    "n": 556,
    "o": 556,
    "p": 556,
    "q": 556,
    "r": 333,
    "s": 500,
    "t": 278,
    "u": 556,
    "v": 500,
    "w": 722,
    "x": 500,
    "y": 500,
    "z": 500,
    "{": 334,
    "|": 260,
    "}": 334,
    "~": 584,
    "×": 584,
    "·": 278,
}


def _rgb(color: str) -> str:
    red, green, blue = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return f"{red:.4f} {green:.4f} {blue:.4f}"


def _towards(start: Point, end: Point, distance: float) -> Point:
    length = math.dist(start, end)
    if length == 0:
        return start
    step = distance / length
    return start[0] + (end[0] - start[0]) * step, start[1] + (end[1] - start[1]) * step


def _text_width(text: str, size: float, *, bold: bool) -> float:
    scale = 1.05 if bold else 1.0
    total = sum(_HELVETICA_WIDTHS.get(ch, 556) for ch in text)
    return total * size * scale / 1000.0


def _encode_pdf_text(text: str) -> tuple[str, str]:
    """Return (display_text_for_metrics, escaped_pdf_literal_inner_ascii)."""
    display = text.replace("→", "->")
    out: list[str] = []
    for ch in display:
        if ch == "×":
            out.append(r"\327")
        elif ch in ("\\", "(", ")"):
            out.append("\\" + ch)
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        else:
            encoded = ch.encode("cp1252", errors="replace")
            for byte in encoded:
                if byte in (ord("\\"), ord("("), ord(")")):
                    out.append("\\" + chr(byte))
                elif 32 <= byte <= 126:
                    out.append(chr(byte))
                else:
                    out.append(f"\\{byte:03o}")
    return display, "".join(out)


def _commands(shape: Polygon | Line | Circle | Label, height: float) -> list[str]:
    match shape:
        case Polygon(points, fill, outline, dashed):
            cmds = ["q", f"{_rgb(fill)} rg"]
            if outline:
                cmds.extend([f"{_rgb(outline)} RG", "0.8 w", "1 j"])
                if dashed:
                    cmds.append("[3 2] 0 d")
            x0, y0 = points[0]
            cmds.append(f"{x0:.2f} {height - y0:.2f} m")
            for px, py in points[1:]:
                cmds.append(f"{px:.2f} {height - py:.2f} l")
            cmds.append("h")
            cmds.append("B" if outline else "f")
            cmds.append("Q")
            return cmds
        case Line(points, color, width, corner):
            if len(points) < 2:
                return []
            cmds = ["q", f"{_rgb(color)} RG", f"{width:.2f} w", "1 j"]
            x0, y0 = points[0]
            cmds.append(f"{x0:.2f} {height - y0:.2f} m")
            for before, bend, after in zip(points, points[1:], points[2:], strict=False):
                if corner > 0:
                    p0 = _towards(bend, before, corner)
                    p2 = _towards(bend, after, corner)
                    # Exact degree elevation of quadratic Bezier (p0, bend, p2) to cubic.
                    c1 = (p0[0] + (bend[0] - p0[0]) * 2 / 3, p0[1] + (bend[1] - p0[1]) * 2 / 3)
                    c2 = (p2[0] + (bend[0] - p2[0]) * 2 / 3, p2[1] + (bend[1] - p2[1]) * 2 / 3)
                    cmds.append(f"{p0[0]:.2f} {height - p0[1]:.2f} l")
                    cmds.append(
                        f"{c1[0]:.2f} {height - c1[1]:.2f} "
                        f"{c2[0]:.2f} {height - c2[1]:.2f} "
                        f"{p2[0]:.2f} {height - p2[1]:.2f} c"
                    )
                else:
                    cmds.append(f"{bend[0]:.2f} {height - bend[1]:.2f} l")
            xn, yn = points[-1]
            cmds.append(f"{xn:.2f} {height - yn:.2f} l")
            cmds.append("S")
            cmds.append("Q")
            return cmds
        case Circle((cx, cy), r, fill, outline, width):
            py = height - cy
            k = _CIRCLE_KAPPA * r
            cmds = ["q", f"{_rgb(fill)} rg"]
            stroked = outline is not None and width > 0
            if stroked and outline is not None:
                cmds.extend([f"{_rgb(outline)} RG", f"{width:.2f} w"])
            cmds.extend(
                [
                    f"{cx + r:.2f} {py:.2f} m",
                    f"{cx + r:.2f} {py + k:.2f} {cx + k:.2f} {py + r:.2f} {cx:.2f} {py + r:.2f} c",
                    f"{cx - k:.2f} {py + r:.2f} {cx - r:.2f} {py + k:.2f} {cx - r:.2f} {py:.2f} c",
                    f"{cx - r:.2f} {py - k:.2f} {cx - k:.2f} {py - r:.2f} {cx:.2f} {py - r:.2f} c",
                    f"{cx + k:.2f} {py - r:.2f} {cx + r:.2f} {py - k:.2f} {cx + r:.2f} {py:.2f} c",
                    "h",
                    "B" if stroked else "f",
                    "Q",
                ]
            )
            return cmds
        case Label((x, y), content, size, centered, bold, angle, color):
            font = "F2" if bold else "F1"
            display, escaped = _encode_pdf_text(content)
            tx = -_text_width(display, size, bold=bold) / 2 if centered else 0.0
            py = height - y
            if angle:
                rad = math.radians(angle)
                cos_a = math.cos(rad)
                sin_a = math.sin(rad)
                return [
                    "q",
                    f"{cos_a:.6f} {sin_a:.6f} {-sin_a:.6f} {cos_a:.6f} {x:.2f} {py:.2f} cm",
                    "BT",
                    f"/{font} {size:.2f} Tf",
                    f"{_rgb(color)} rg",
                    f"{tx:.2f} 0 Td",
                    f"({escaped}) Tj",
                    "ET",
                    "Q",
                ]
            return [
                "BT",
                f"/{font} {size:.2f} Tf",
                f"{_rgb(color)} rg",
                f"{x + tx:.2f} {py:.2f} Td",
                f"({escaped}) Tj",
                "ET",
            ]


def render_pdf(
    diagram: Diagram,
    scene: Scene,
    *,
    title: str | None = None,
    theme: Theme = THEMES["light"],
    transparent: bool = False,
    show_kernels: bool = False,
) -> bytes:
    """The whole figure as a single-page vector PDF 1.4 document."""
    drawing = compose(
        diagram,
        scene,
        title=title,
        theme=theme,
        transparent=transparent,
        show_kernels=show_kernels,
    )
    stream_lines: list[str] = []
    for shape in flatten_shapes(drawing.shapes):
        stream_lines.extend(_commands(shape, float(drawing.height)))
    stream_bytes = ("\n".join(stream_lines) + "\n").encode("ascii")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {drawing.width} {drawing.height}] "
            "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>"
        ).encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Length "
        + str(len(stream_bytes)).encode("ascii")
        + b" >>\nstream\n"
        + stream_bytes
        + b"endstream",
    ]

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)
