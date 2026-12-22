"""Fetches Commons files that were imported from Flickr at their original source, through Flickr's public oEmbed service.

  python -I flickr.py list  <cand.json>                 Commons records whose title or credit names a Flickr photo number
  python -I flickr.py fetch <cand.json> <dir> <ids.txt> largest embeddable size (1024 px long side), named <commons id>.jpg

The licence is the one Commons reviewed at import. One request per second.
"""
import json
import os
import re
import sys
import time

import requests

A = '123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ'


def b58(n):
    s = ''
    while n:
        n, r = divmod(n, 58)
        s = A[r] + s
    return s


def number(r):
    m = re.search(r'\((\d{8,11})\)', r['title'])
    return int(m.group(1)) if m else None


def main():
    recs = json.load(open(sys.argv[2]))
    if sys.argv[1] == 'list':
        for r in sorted(recs, key=lambda r: r['title']):
            if number(r) and r['mime'].startswith('image'):
                print(r['id'], number(r), r['title'][5:95], '|', r['date'][:16], '|', r['licence'], '|', 'E' if 'ExposureTime' in r['exif'] else '-', 'C' if r['cam'] else '-')
        return
    d = sys.argv[3]
    os.makedirs(d, exist_ok=True)
    by = {r['id']: r for r in recs}
    s = requests.Session()
    s.headers['User-Agent'] = 'reference-image-fetcher/1.0'
    ok = 0
    ids = [int(x.split()[0]) for x in open(sys.argv[4]) if x.strip()]
    for i in ids:
        f = f'{d}/{i}.jpg'
        if os.path.exists(f):
            ok += 1
            continue
        n = number(by[i])
        try:
            r = s.get('https://www.flickr.com/services/oembed/', params={'format': 'json', 'maxwidth': 2048, 'maxheight': 2048, 'url': f'https://flic.kr/p/{b58(n)}'}, timeout=30)
            if r.status_code != 200:
                print(i, n, r.status_code); time.sleep(2); continue
            u = r.json().get('url')
            q = s.get(u, timeout=60) if u else None
            if q is not None and q.status_code == 200 and q.headers.get('content-type', '').startswith('image/'):
                open(f, 'wb').write(q.content)
                ok += 1
                print(i, r.json().get('width'), r.json().get('height'), len(q.content), by[i]['title'][5:60], flush=True)
            else:
                print(i, 'no image', u, q.status_code if q is not None else '')
        except Exception as e:
            print(i, type(e).__name__)
        time.sleep(1.0)
    print(ok, 'of', len(ids))


main()
