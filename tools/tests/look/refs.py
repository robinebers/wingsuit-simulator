"""Builds $S/reference: copies the chosen photos under readable names and writes index.md and index.json.

  python -I refs.py <scratch S> <choice.txt>

choice.txt: one photo per line, "code | commons page id or local file | short name | what it shows and what it is good for", '#' starts a
subject heading. Codes stay stable, LOOK.md and the critiques refer to them. Poses come from raw/look/pose/index_poses.json when solved.
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import num
from world import sun, swiss, to_wgs, to_world

S, choice = sys.argv[1:3]
L = f'{S}/raw/look'
R = f'{S}/reference'
os.makedirs(R, exist_ok=True)
recs = {r['id']: r for r in json.load(open(f'{L}/cand1.json'))}
poses = json.load(open(f'{L}/pose/index_poses.json')) if os.path.exists(f'{L}/pose/index_poses.json') else {}
shift = json.load(open(f'{L}/clock.json')) if os.path.exists(f'{L}/clock.json') else {}  # hours to add when the camera clock was not Swiss time


def expo(e):
    t, n, iso, f35, f = (num(e.get(k)) for k in ('ExposureTime', 'FNumber', 'ISOSpeedRatings', 'FocalLengthIn35mmFilm', 'FocalLength'))
    p = []
    if t:
        p.append(f'1/{round(1 / t)} s' if t < 0.4 else f'{t:.1f} s')
    if n:
        p.append(f'f/{n:.1f}')
    if iso:
        p.append(f'ISO {iso:.0f}')
    if f35 and f35 > 10:
        p.append(f'{f35:.0f} mm eq.')
    elif f:
        p.append(f'{f:.0f} mm')
    return ', '.join(p)


def when(r):
    t = (r['exif'].get('DateTimeOriginal') or r['date'] or '')[:19]
    m = re.match(r'(\d{4})[:-](\d\d)[:-](\d\d)[ T](\d\d):(\d\d)(?::(\d\d))?', t)
    if not m:
        return t.strip(), None
    s = '%s-%s-%s %s:%s:%s' % tuple(g or '00' for g in m.groups())
    return s, s


def main():
    out, idx, seen = [], [], {}
    for line in open(choice, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            out.append(('h', line.lstrip('# ')))
            continue
        code, src, name, note = [p.strip() for p in line.split('|', 3)]
        if code in seen:
            raise SystemExit(f'code {code} used twice')
        seen[code] = 1
        rid = int(src.split('@')[0])
        r = recs.get(rid)
        f = f'{L}/big/{rid}.jpg'
        if '@' in src:
            f = src.split('@')[1].replace('$S', S)
        fn = f'{code}_{name}.jpg'
        if not os.path.exists(f):
            print('missing', code, rid)
            continue
        if not os.path.exists(f'{R}/{fn}'):
            for old in os.listdir(R):
                if old.startswith(code + '_'):
                    os.remove(f'{R}/{old}')
            shutil.copyfile(f, f'{R}/{fn}')
        p = poses.get(str(rid))
        shown, t = when(r)
        tagged = bool(r['exif'].get('DateTimeOriginal'))
        pos = p['pos'] if p else (list(to_world(*r['cam'])) if r['cam'] else None)
        sa = p.get('sun') if p else None
        if sa is None and t and pos and abs(pos[0]) < 1.4e5:
            from datetime import timedelta
            u = swiss(t) + timedelta(hours=shift.get(str(rid), 0))
            sa = [round(v, 1) for v in sun(*to_wgs(pos[0], pos[-1]), u)]
        e = {'code': code, 'file': fn, 'id': rid, 'title': r['title'][5:], 'page': r['page'], 'author': r['artist'] or r['user'], 'licence': r['licence'], 'note': note, 'time': shown, 'exposure': expo(r['exif']), 'camera': r['exif'].get('Model'),
             'pos': pos, 'yaw': p['yaw'] if p else None, 'pitch': p['pitch'] if p else None, 'hfov': p['hfov'] if p else None, 'solved': bool(p), 'sun': sa, 'time_sure': tagged}
        idx.append(e)
        out.append(('r', e))
    md = ['# Reference photographs', '', 'For looking only. Nothing here is ever shipped or used as a texture. Built by `tools/tests/look/refs.py`.', '',
          'Viewpoint is in our world frame (x east, y elevation, z south, metres). **Bold** viewpoints were solved by matching survey silhouettes with the picture (good to about 0.3°),',
          'the others are the position tag of the file (10 to 100 m). Sun is azimuth / elevation in degrees at that place and time.', '']
    for k, e in out:
        if k == 'h':
            md += ['', f'## {e}', '', '| Code, file | Shows | Viewpoint x, y, z → yaw, pitch, hfov | Time, sun | Exposure | Licence, author |', '|---|---|---|---|---|---|']
            continue
        if e['pos'] and e['solved']:
            vp = f"**{e['pos'][0]:.0f}, {e['pos'][1]:.0f}, {e['pos'][2]:.0f} → {e['yaw']:.0f}, {e['pitch']:.0f}, {e['hfov']:.0f}**"
        elif e['pos']:
            vp = f"{e['pos'][0]:.0f}, ?, {e['pos'][-1]:.0f}"
        else:
            vp = '-'
        sn = f"{e['time'][:16]}" + (f", sun {e['sun'][0]:.0f} / {e['sun'][1]:.0f}" + ('' if e['time_sure'] else ' (time from the file page, uncertain)') if e['sun'] else '')
        au = re.sub(r'[|\[\]]', ' ', e['author'])[:40]
        md.append(f"| [{e['code']}]({e['file']}) | {e['note']} | {vp} | {sn} | {e['exposure']} | {e['licence']}, {au} ([source]({e['page']})) |")
    open(f'{R}/index.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    json.dump(idx, open(f'{R}/index.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(len(idx), 'photos in', R)


main()
