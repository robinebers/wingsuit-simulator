"""Collects candidate photographs from Wikimedia Commons (metadata only) and downloads renditions.

  python -I commons.py harvest <plan.json> <out.json>          run every category / search / geo query of the plan
  python -I commons.py thumbs  <candidates.json> <dir> [width] [ids.txt]   small previews, named <pageid>.jpg
  python -I commons.py fetch   <candidates.json> <dir> <ids.txt> [width]   chosen files, 1600 px renditions
  python -I commons.py coords  <candidates.json> <ids.txt>     looks up camera positions that are still missing

Politeness: the User-Agent is generic (house rule: no contact details), which puts us in Wikimedia's "unidentified" group with
10 API requests per minute (mediawiki.org/wiki/Wikimedia_APIs/Rate_limits). So: one request at a time, 7 s apart, up to 50+ files
per request, Retry-After honoured. Files come from upload.wikimedia.org in standard thumbnail steps, one connection, one file every 4 s.
"""
import json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import requests

API = 'https://commons.wikimedia.org/w/api.php'
UA = {'User-Agent': 'reference-image-fetcher/1.0'}
_lock = threading.Lock()
_next = [0.0]
_tls = threading.local()


def session():
    if not hasattr(_tls, 's'):
        _tls.s = requests.Session()
        _tls.s.headers.update(UA)
    return _tls.s


def pace(gap):
    with _lock:
        now = time.monotonic()
        t = max(now, _next[0])
        _next[0] = t + gap
    if t > now:
        time.sleep(t - now)


API_GAP = 7.0
FILE_GAP = 4.0  # what the media server grants an unidentified client
STEPS = [250, 330, 500, 960, 1280, 1920, 3840]


def api(params, tries=4):
    p = {'action': 'query', 'format': 'json', 'formatversion': '2', **params}
    for k in range(tries):
        pace(API_GAP)
        try:
            r = session().get(API, params=p, timeout=40)
            if r.status_code == 200:
                j = r.json()
                if 'error' not in j:
                    return j
                code = j['error'].get('code', '')
                if 'busy' not in code and 'ratelimited' not in code and 'maxlag' not in code:
                    print('  api error', code, str(params)[:120], file=sys.stderr)
                    return j
            wait = float(r.headers.get('Retry-After', 0) or 0)
        except Exception as e:  # network hiccup
            wait = 0
            print('  retry', type(e).__name__, file=sys.stderr)
        time.sleep(max(wait, 10.0 * 1.6 ** k))
    return {}


INFO = {
    'prop': 'imageinfo|coordinates',
    'iiprop': 'url|size|mime|extmetadata|metadata|user|timestamp|sha1',
    'iiextmetadatafilter': 'LicenseShortName|LicenseUrl|Artist|DateTimeOriginal|ImageDescription|Credit|AttributionRequired|UsageTerms',
    'coprimary': 'all',
    'colimit': 'max',
    'coprop': 'type|name|globe',
}

EXIF = ['Make', 'Model', 'DateTimeOriginal', 'DateTimeDigitized', 'DateTime', 'ExposureTime', 'FNumber', 'ApertureValue', 'ISOSpeedRatings',
        'FocalLength', 'FocalLengthIn35mmFilm', 'ExposureBiasValue', 'GPSLatitude', 'GPSLongitude', 'GPSAltitude', 'GPSImgDirection',
        'GPSTimeStamp', 'GPSDateStamp', 'Software', 'LensModel', 'WhiteBalance', 'OffsetTimeOriginal', 'OffsetTime', 'DigitalZoomRatio', 'Orientation']


def strip(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s or '')).strip()


def record(page, source):
    ii = (page.get('imageinfo') or [None])[0]
    if not ii or ii.get('mime') not in ('image/jpeg', 'image/png', 'image/tiff', 'image/webp', 'video/webm', 'video/ogg', 'application/ogg', 'video/mpeg'):
        return None
    em = ii.get('extmetadata') or {}
    md = {m['name']: m['value'] for m in (ii.get('metadata') or []) if m['name'] in EXIF and not isinstance(m['value'], (list, dict))}
    cam = obj = None
    for c in page.get('coordinates') or []:
        if c.get('type') == 'camera' or c.get('primary'):
            cam = cam or [c['lat'], c['lon']]
        else:
            obj = [c['lat'], c['lon']]
    g = lambda k: strip((em.get(k) or {}).get('value', '') if isinstance((em.get(k) or {}).get('value', ''), str) else '')
    return {
        'id': page['pageid'], 'title': page['title'], 'url': ii['url'], 'page': ii.get('descriptionurl'), 'w': ii['width'], 'h': ii['height'],
        'mime': ii['mime'], 'user': ii.get('user'), 'licence': g('LicenseShortName'), 'licence_url': g('LicenseUrl'), 'artist': g('Artist')[:120],
        'date': g('DateTimeOriginal')[:40], 'desc': g('ImageDescription')[:400], 'cam': cam, 'obj': obj, 'exif': md, 'src': [source],
    }


def run(gen, label, limit, out):
    n, cont = 0, {}
    while n < limit:
        j = api({**INFO, **gen, **cont})
        pages = (j.get('query') or {}).get('pages') or []
        for p in pages:
            r = record(p, label)
            if not r:
                continue
            with _lock:
                if r['id'] in out:
                    if label not in out[r['id']]['src']:
                        out[r['id']]['src'].append(label)
                    old = out[r['id']]
                    for k in ('cam', 'obj'):
                        old[k] = old[k] or r[k]
                    if not old['exif'] and r['exif']:
                        old['exif'] = r['exif']
                else:
                    out[r['id']] = r
            n += 1
        cont = j.get('continue') or {}
        if not cont:
            break
    print(f'{label:70s} {n}', flush=True)


def harvest(plan, dst):
    """plan: list of ["cat", name, limit] | ["q", text, limit] | ["geo", name, lat, lon, radius, limit], most wanted first."""
    out = {}
    if os.path.exists(dst):
        out = {r['id']: r for r in json.load(open(dst))}
    done = {s for r in out.values() for s in r['src']}
    for j in json.load(open(plan)):
        if j[0] == 'cat':
            label, lim = 'cat:' + j[1], j[2]
            gen = {'generator': 'categorymembers', 'gcmtitle': 'Category:' + j[1], 'gcmtype': 'file', 'gcmlimit': str(min(lim, 250))}
        elif j[0] == 'q':
            label, lim = 'q:' + j[1], j[2]
            gen = {'generator': 'search', 'gsrnamespace': '6', 'gsrlimit': str(min(lim, 100)), 'gsrsearch': j[1] + ' filetype:bitmap'}
        else:
            label, lim = 'geo:' + j[1], j[5]
            gen = {'generator': 'geosearch', 'ggscoord': f'{j[2]}|{j[3]}', 'ggsradius': str(j[4]), 'ggslimit': str(min(lim, 200)), 'ggsnamespace': '6', 'ggsprimary': 'all'}
        if label in done:
            continue
        run(gen, label, lim, out)
        json.dump(list(out.values()), open(dst + '.part', 'w'), indent=0, ensure_ascii=False)
        os.replace(dst + '.part', dst)
    print(len(out), 'files ->', dst, flush=True)


def coords(cands, ids):
    """Fills camera positions for chosen files, 50 per request."""
    rs = {r['id']: r for r in json.load(open(cands))}
    ids = [i for i in ids if i in rs and not rs[i]['cam']]
    for k in range(0, len(ids), 50):
        j = api({'prop': 'coordinates', 'coprimary': 'all', 'colimit': 'max', 'coprop': 'type|name|globe', 'pageids': '|'.join(map(str, ids[k:k + 50]))})
        for p in (j.get('query') or {}).get('pages') or []:
            for c in p.get('coordinates') or []:
                key = 'cam' if c.get('type') == 'camera' or c.get('primary') else 'obj'
                rs[p['pageid']][key] = rs[p['pageid']][key] or [c['lat'], c['lon']]
    json.dump(list(rs.values()), open(cands, 'w'), indent=0, ensure_ascii=False)
    print(sum(bool(rs[i]['cam']) for i in ids), 'of', len(ids), 'got a camera position')


def official_urls(cands, ids, width):
    """Asks the API for the rendition links it wants clients to use (they live on their own host). Stores them in the records."""
    rs = {r['id']: r for r in json.load(open(cands))}
    key = f'thumb{width}'
    todo = [i for i in ids if i in rs and key not in rs[i]]
    for k in range(0, len(todo), 50):
        j = api({'prop': 'imageinfo', 'iiprop': 'url|size', 'iiurlwidth': str(width), 'pageids': '|'.join(map(str, todo[k:k + 50]))})
        for p in (j.get('query') or {}).get('pages') or []:
            ii = (p.get('imageinfo') or [{}])[0]
            if ii.get('thumburl'):
                rs[p['pageid']][key] = ii['thumburl']
    if todo:
        json.dump(list(rs.values()), open(cands, 'w'), indent=0, ensure_ascii=False)
    return rs


def thumb_url(r, width):
    """Commons serves fixed thumbnail steps; ask for one of them so nothing has to be rendered specially."""
    width = next((s for s in STEPS if s >= width), STEPS[-1])
    url = r['url'].split('?')[0]
    if r['w'] <= width:
        return url
    base, name = url.rsplit('/', 1)
    base = base.replace('/commons/', '/commons/thumb/', 1)
    if r['mime'].startswith('video') or r['mime'] == 'application/ogg':
        return f'{base}/{name}/{width}px--{name}.jpg'
    pre = {'image/tiff': 'lossy-page1-'}.get(r['mime'], '')
    ext = '.jpg' if r['mime'] == 'image/tiff' else ''
    return f'{base}/{name}/{pre}{width}px-{name}{ext}'


def get(url, path, tries=12):
    if os.path.exists(path) and os.path.getsize(path) > 500:
        return True
    for k in range(tries):
        pace(FILE_GAP)
        ra = None
        try:
            r = session().get(url, timeout=60)
            if r.status_code == 200 and r.headers.get('content-type', '').startswith('image/'):
                with open(path + '.part', 'wb') as f:
                    f.write(r.content)
                os.replace(path + '.part', path)
                return True
            if r.status_code in (400, 404):
                print('  ', r.status_code, url[:140], file=sys.stderr)
                return False
            ra = r.headers.get('Retry-After')
        except Exception as e:
            print('  retry', type(e).__name__, file=sys.stderr)
        wait = float(ra) + 3 if ra and ra.replace('.', '').isdigit() else min(60, 3.0 * 1.8 ** k)
        with _lock:  # the limit is per address, so everybody waits
            _next[0] = max(_next[0], time.monotonic() + wait)
    print('  gave up', url[:140], file=sys.stderr)
    return False


def pull(cands, d, ids, width):
    os.makedirs(d, exist_ok=True)
    rs = official_urls(cands, ids if ids is not None else [r['id'] for r in json.load(open(cands))], width)
    rs = [rs[i] for i in ids if i in rs] if ids is not None else list(rs.values())
    with ThreadPoolExecutor(1) as ex:
        ok = list(ex.map(lambda r: get(r.get(f'thumb{width}') or thumb_url(r, width), f"{d}/{r['id']}.jpg"), rs))
    print(sum(ok), 'of', len(rs), 'in', d)


def read_ids(p):
    return [int(x.split()[0]) for x in open(p) if x.strip() and not x.startswith('#')]


if __name__ == '__main__':
    a = sys.argv
    if len(a) < 4:
        sys.exit(__doc__)
    if a[1] == 'harvest':
        harvest(a[2], a[3])
    elif a[1] == 'thumbs':
        pull(a[2], a[3], read_ids(a[5]) if len(a) > 5 else None, int(a[4]) if len(a) > 4 else 330)
    elif a[1] == 'coords':
        coords(a[2], read_ids(a[3]))
    elif a[1] == 'fetch':
        pull(a[2], a[3], read_ids(a[4]), int(a[5]) if len(a) > 5 else 1600)
    else:
        sys.exit(__doc__)
