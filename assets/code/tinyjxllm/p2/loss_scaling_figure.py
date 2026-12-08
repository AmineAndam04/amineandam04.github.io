"""Draw three illustrative addition paths showing fp16 loss scaling."""
from decimal import Decimal
from html import escape
from pathlib import Path
import math

import jax.numpy as jnp

C = 1024.0
values = jnp.array([1e-8, 1e-8], dtype=jnp.float32)
reference = values[0] + values[1]
half = values.astype(jnp.float16)
without = half[0] + half[1]
scaled = (values * C).astype(jnp.float16)
scaled_sum = scaled[0] + scaled[1]
restored = scaled_sum.astype(jnp.float32) / C
assert scaled_sum.dtype == jnp.float16 and restored.dtype == jnp.float32
wrong_order = (scaled_sum / jnp.array(C, dtype=jnp.float16)).astype(jnp.float32)
assert float(without) == 0
assert float(wrong_order) == 0
assert float(restored) > 0
assert bool(jnp.isclose(reference, restored, rtol=.002, atol=0))
rows = [
    ('fp32', 'No scaling', float(values[0]), float(values[1]), float(reference), float(reference), 'Already fp32'),
    ('fp16', 'Without loss scaling', float(half[0]), float(half[1]), float(without), float(without), 'Cast to fp32'),
    ('fp16', 'With loss scaling: C = 1024', float(scaled[0]), float(scaled[1]), float(scaled_sum), float(restored), 'Cast to fp32, then ÷ 1024'),
]
FONT = 24
CHAR = FONT * .61
label_width = 360
addition_width = (max(len(repr(row[2])) for row in rows)+max(len(repr(row[3])) for row in rows))*CHAR + 85
sum_width = max(len(repr(row[4])) for row in rows)*CHAR + 40
result_width = max(len(repr(row[5])) for row in rows)*CHAR + 40
addition_x = label_width + 35
sum_x = addition_x + addition_width + 90
result_x = sum_x + sum_width + 330
WIDTH = math.ceil(result_x + result_width + 45)
HEIGHT = 590
svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title description">
<title id="title">Loss scaling prevents tiny fp16 values from becoming zero</title>
<desc id="description">Three illustrative rows add two values of 1e-8. fp32 keeps a nonzero sum. fp16 without scaling converts both values to zero. With loss scaling, each value is multiplied by 1024 before entering fp16. Their nonzero sum is converted to fp32 before division by 1024.</desc>
<style>
text {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #24292f; }}
.number {{ font-family: ui-monospace, "SFMono-Regular", Consolas, monospace; font-size: {FONT}px; font-variant-numeric: tabular-nums; text-anchor: middle; }}
.heading {{ font-size: 24px; font-weight: 650; text-anchor: middle; }}
.label {{ font-size: 27px; font-weight: 650; }}
.note {{ font-size: 22px; fill: #59636f; }}
.operator {{ font-size: 28px; fill: #59636f; text-anchor: middle; }}
</style>
<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>
<text x="35" y="40" font-size="30" font-weight="650">1e-8 + 1e-8</text>
''']
for x,w,label in [(addition_x,addition_width,'Values in the working dtype'),(sum_x,sum_width,'Sum'),(result_x,result_width,'fp32 value for the update')]:
    svg.append(f'<text x="{x+w/2:g}" y="98" class="heading">{label}</text>')
svg.append(f'<path d="M35 121 H{WIDTH-35}" stroke="#b8c2cc"/>')

def number(value, x, y, zero=False):
    ink = '#a52c33' if zero else '#24292f'
    svg.append(f'<text x="{x:g}" y="{y}" class="number" style="fill:{ink}"><title>Exact stored value: {Decimal.from_float(value)}</title>{escape(repr(value))}</text>')

for i,(dtype,label,a,b,total,result,action) in enumerate(rows):
    top = 145 + i*145
    if i==2:
        svg.append(f'<rect x="20" y="{top-3}" width="{WIDTH-40}" height="140" fill="#f0f7f3"/>')
    svg.append(f'<text x="35" y="{top+44}" class="label">{dtype}</text>')
    svg.append(f'<text x="35" y="{top+81}" class="note">{label}</text>')
    middle = addition_x + addition_width/2
    left_width,right_width = len(repr(a))*CHAR,len(repr(b))*CHAR
    number(a,middle-40-left_width/2,top+65,i==1)
    svg.append(f'<text x="{middle:g}" y="{top+65}" class="operator">+</text>')
    number(b,middle+40+right_width/2,top+65,i==1)
    svg.append(f'<text x="{sum_x-45:g}" y="{top+65}" class="operator">=</text>')
    number(total,sum_x+sum_width/2,top+65,i==1)
    center = sum_x+sum_width+165
    svg.append(f'<text x="{center:g}" y="{top+30}" class="note" text-anchor="middle">{action}</text>')
    svg.append(f'<text x="{center:g}" y="{top+69}" class="operator">→</text>')
    number(result,result_x+result_width/2,top+65,i==1)
    if i<2:
        svg.append(f'<path d="M35 {top+131} H{WIDTH-35}" stroke="#d8dde3"/>')
svg.append('</svg>\n')
folder = Path(__file__).resolve().parents[4] / 'assets/img/tinyjxllm/p2'
(folder/'loss-scaling.svg').write_text('\n'.join(svg))
print(f'Created loss-scaling.svg: {WIDTH} × {HEIGHT}')
for row in rows:
    print(row[0],row[1], 'sum:',row[4], 'fp32 result:',row[5])
