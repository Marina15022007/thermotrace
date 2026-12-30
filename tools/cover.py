"""Make the README header from the measured field on frame 47."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thermotrace.data import recordings


def surface():
    heat = recordings()['encode-flac'][0][47]
    stops = ['231644','362171','5e2994','a33095','dc3d68','fb6643','ffad49','ffe071','fffdcf']
    palette = np.array([[int(h[i:i+2],16) for i in (0,2,4)] for h in stops])
    def color(v):
        a = np.clip((v - 44)/46, 0, .99999)*8
        i = int(a)
        return '#' + ''.join(f'{int(t):02x}' for t in palette[i]+(a-i)*(palette[i+1]-palette[i]))

    def pos(x,y,base=False):
        return 996+(x-16)*11.6-(y-12)*12, 240+(x-16)*5.45+(y-12)*4.6-(0 if base else (heat[y,x]-42)*4.85)

    out = []
    for x in range(0,32,3):
        a,b=pos(x,0,True),pos(x,23,True)
        out.append(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="#324258"/>')
    for y in range(0,24,3):
        a,b=pos(0,y,True),pos(31,y,True)
        out.append(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="#324258"/>')
    for x in range(0,32,2):
        (u,v),(a,b)=pos(x,23),pos(x,23,True)
        out.append(f'<path d="M{u:.1f} {v:.1f}L{a:.1f} {b:.1f}" stroke="{color(heat[23,x])}" opacity=".42"/>')
    for y in range(0,24,2):
        (u,v),(a,b)=pos(31,y),pos(31,y,True)
        out.append(f'<path d="M{u:.1f} {v:.1f}L{a:.1f} {b:.1f}" stroke="{color(heat[y,31])}" opacity=".42"/>')
    for x,y in sorted(np.ndindex(31,23),key=lambda p:sum(p)):
        pts = [pos(x,y),pos(x+1,y),pos(x+1,y+1),pos(x,y+1)]
        poly=' '.join(f'{u:.1f},{v:.1f}' for u,v in pts)
        col=color(heat[y:y+2,x:x+2].mean())
        out.append(f'<polygon points="{poly}" fill="{col}" stroke="#ffddd6" stroke-width=".7" stroke-opacity=".38"/>')
    x,y=pos(28,22)
    out.append(f'<path d="M{x:.1f} {y:.1f}v-58l44-32h42" fill="none" stroke="#fff" stroke-width="1.5"/>')
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" stroke="white" stroke-width="3" fill="#e65532"/>')
    out.append(f'<text x="{x+98:.1f}" y="{y-82:.1f}" font-size="26" font-weight="700">89,4 °C</text>')
    return '\n'.join(out)


def main():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 440" width="1400" height="440">
<title>ThermoTrace · Измеренная температура процессора Intel i7-8650U при кодировании FLAC</title>
<rect width="1400" height="440" rx="25" fill="#0e1622"/>
<g font-family="DejaVu Sans,Arial,sans-serif" fill="#f5f8fb">
<path d="M56 69h14l9-21 13 42 9-21h13" fill="none" stroke="#ff975c" stroke-width="5" stroke-linejoin="round"/>
<text x="137" y="76" font-family="monospace" letter-spacing="3.2" font-size="19" fill="#6ee5d8">THERMAL IMAGING    /    MLP</text>
<text x="53" y="192" font-size="86" font-weight="bold" letter-spacing="-5">Thermo<tspan fill="#ff9960">Trace</tspan></text>
<text x="58" y="260" font-size="32" letter-spacing="-1">Прогноз нагрева процессора</text>
<text x="58" y="304" font-size="32" letter-spacing="-1">по тепловым картам</text>
<path d="M58 345H603" stroke="#3b4b5c" stroke-width="1.5"/>
<text x="58" y="390" font-size="20" fill="#b5c6da">2 400 кадров  ·  24 записи  ·  горизонт 100 мс</text>
""" + surface() + """
<text x="1334" y="405" text-anchor="end" font-size="15" fill="#adbed4" font-family="monospace">i7-8650U  /  FLAC  /  #47</text>
</g></svg>"""
    (ROOT/'docs/cover.svg').write_text(svg, encoding="utf-8")


if __name__ == '__main__':
    main()
