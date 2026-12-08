"""Generate the matrix-product figure using plain JAX matmul in each dtype."""
from decimal import Decimal
from html import escape
from pathlib import Path
import math

import jax
import jax.numpy as jnp

CASES = [
    ("Nearby values", [[1.0, 1.002], [1.002, 1.0]], [[1.0, 1.0], [-1.0, 1.0]]),
    ("Large and small contributions", [[1000.0, 0.1], [1000.0, 0.01]], [[1.0, 1.0], [1.0, -1.0]]),
    ("Large products", [[300.0, 300.0], [300.0, -300.0]], [[300.0, 300.0], [300.0, -300.0]]),
    ("Small products", [[1e-4, 1e-4], [1e-4, 1e-4]], [[1e-4, 1e-4], [1e-4, 1e-4]]),
]
DTYPES = (jnp.float32, jnp.float16, jnp.bfloat16)
# The user's printed results, converted back to the dtype that produced them.
RECORDED_OUTPUTS = [
    [
        [[-1.9999743e-3, 2.0019999], [1.9999743e-3, 2.0019999]],
        [[-1.953e-3, 2.002], [1.953e-3, 2.002]],
        [[0, 2], [0, 2]],
    ],
    [
        [[1000.1, 999.9], [1000.01, 999.99]],
        [[1000, 1000], [1000, 1000]],
        [[1000, 1000], [1000, 1000]],
    ],
    [[[180000, 0], [0, 180000]], [[math.inf, 0], [0, math.inf]], [[180224, 0], [0, 180224]]],
    [
        [[1.9999998e-8, 1.9999998e-8], [1.9999998e-8, 1.9999998e-8]],
        [[0, 0], [0, 0]],
        [[2.00234e-8, 2.00234e-8], [2.00234e-8, 2.00234e-8]],
    ],
]

rows = []
for index, (label, a, b) in enumerate(CASES):
    # Calculate the intended product from the supplied decimal values, before
    # converting them to a binary floating-point format.
    by_hand = [
        [sum(Decimal(str(a[r][k])) * Decimal(str(b[k][c])) for k in range(2)) for c in range(2)]
        for r in range(2)
    ]
    results = [by_hand]
    for dtype, expected in zip(DTYPES, RECORDED_OUTPUTS[index]):
        A, B = jnp.array(a, dtype=dtype), jnp.array(b, dtype=dtype)
        C = A @ B
        assert C.dtype == dtype
        assert bool(jnp.all(C == jnp.array(expected, dtype=dtype))), (label, dtype, C)
        results.append([[float(value) for value in row] for row in C])
    rows.append((label, a, b, results))

# Python's full float representation round-trips without losing the stored value.
# Each SVG entry also has a title containing its exact decimal expansion.
def display(value, input_value=False):
    if isinstance(value, Decimal):
        if value == 0:
            return "0"
        return format(value.normalize(), "e" if abs(value) < Decimal("1e-5") else "f")
    if input_value:
        return str(int(value)) if value == int(value) else str(value)
    return repr(value)

FONT_SIZE = 22
CHAR_WIDTH = FONT_SIZE * .61
GAP = 26
MARGIN = 42
widths = []
for column in range(6):
    matrices = [row[1] if column == 0 else row[2] if column == 1 else row[3][column - 2] for row in rows]
    max_widths = [max(len(display(matrix[r][c], column < 2)) for matrix in matrices for r in range(2)) for c in range(2)]
    widths.append(2 * 20 + sum(max_widths) * CHAR_WIDTH + GAP)

positions = [MARGIN]
for column, gap in enumerate((64, 78, 40, 40, 40)):
    positions.append(positions[-1] + widths[column] + gap)
WIDTH = math.ceil(positions[-1] + widths[-1] + MARGIN)
ROW_HEIGHT = 192
HEADER_HEIGHT = 154
HEIGHT = HEADER_HEIGHT + 4 * ROW_HEIGHT + 58

svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title description">
<title id="title">Matrix multiplication in fp32, fp16, and bf16</title>
<desc id="description">Four examples compare two by two matrix products: nearby values, large and small contributions, large products, and small products. The Expected column gives the exact product of the supplied decimal values. The following columns give the JAX results in fp32, fp16, and bf16, using full Python float representations; each entry's title includes its exact decimal expansion.</desc>
<style>
text {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #24292f; }}
.number {{ font-family: ui-monospace, "SFMono-Regular", Consolas, monospace; font-size: {FONT_SIZE}px; text-anchor: end; font-variant-numeric: tabular-nums; }}
.heading {{ font-size: 23px; font-weight: 650; text-anchor: middle; }}
.label {{ font-size: 21px; font-weight: 600; }}
.note {{ font-size: 19px; fill: #59636f; }}
.operator {{ font-family: ui-monospace, "SFMono-Regular", Consolas, monospace; font-size: 28px; text-anchor: middle; fill: #59636f; }}
.bracket {{ fill: none; stroke: #59636f; stroke-width: 1.7; }}
</style>
<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>
<text x="{MARGIN}" y="36" font-size="27" font-weight="650">The same matrix product, in three formats</text>
<text x="{MARGIN}" y="75" class="note">Expected uses exact decimal arithmetic. For the JAX results, A and B are cast to each dtype before computing A @ B.</text>''']
for position, width, label in zip(positions, widths, ['A', 'B', 'Expected', 'fp32 result', 'fp16 result', 'bf16 result']):
    svg.append(f'<text x="{position + width / 2:g}" y="129" class="heading">{label}</text>')
svg.append(f'<path d="M{MARGIN} 151 H{WIDTH-MARGIN}" stroke="#b8c2cc"/>')

def matrix(values, left, top, width, input_values=False):
    lengths = [max(len(display(values[r][c], input_values)) for r in range(2)) for c in range(2)]
    content_width = sum(lengths) * CHAR_WIDTH + GAP
    start = left + (width - content_width) / 2
    right_edges = [start + lengths[0] * CHAR_WIDTH, start + content_width]
    svg.append(f'<path class="bracket" d="M{start-6:g} {top:g} h-11 v83 h11 M{start+content_width+6:g} {top:g} h11 v83 h-11"/>')
    for r in range(2):
        for c in range(2):
            value = values[r][c]
            text = display(value, input_values)
            exact = str(value) if input_values or isinstance(value, Decimal) or not math.isfinite(value) else str(Decimal.from_float(value))
            ink = '#a52c33' if not math.isfinite(value) else '#24292f'
            svg.append(f'<text x="{right_edges[c]:g}" y="{top+29+r*41:g}" class="number" style="fill:{ink}"><title>Exact value: {escape(exact)}</title>{escape(text)}</text>')

for i, (label, a, b, results) in enumerate(rows):
    top = HEADER_HEIGHT + i * ROW_HEIGHT
    if i % 2:
        svg.append(f'<rect x="{MARGIN-15}" y="{top+1}" width="{WIDTH-2*MARGIN+30}" height="{ROW_HEIGHT-1}" fill="#f6f8fa"/>')
    svg.append(f'<text x="{MARGIN}" y="{top+34}" class="label">{i+1}. {label}</text>')
    matrix_top = top + 65
    matrix(a, positions[0], matrix_top, widths[0], True)
    matrix(b, positions[1], matrix_top, widths[1], True)
    for j, result in enumerate(results):
        matrix(result, positions[j+2], matrix_top, widths[j+2])
    svg.append(f'<text x="{positions[0]+widths[0]+32:g}" y="{matrix_top+49}" class="operator">@</text>')
    svg.append(f'<text x="{positions[1]+widths[1]+39:g}" y="{matrix_top+49}" class="operator">→</text>')
    if i < 3:
        svg.append(f'<path d="M{MARGIN} {top+ROW_HEIGHT} H{WIDTH-MARGIN}" stroke="#d8dde3"/>')
svg.append(f'<text x="{MARGIN}" y="{HEIGHT-19}" class="note">Results use full Python float representations, with no additional rounding for display.</text>')
svg.append('</svg>\n')
root = Path(__file__).resolve().parents[4]
output = root / 'assets/img/tinyjxllm/p2/matmul-precision-comparison.svg'
output.write_text('\n'.join(svg))
print(f'JAX {jax.__version__}; {jax.devices()}')
print(f'Created {output.name}: {WIDTH} × {HEIGHT}; all results match the supplied output.')
