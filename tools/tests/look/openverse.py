"""Second source for reference photographs: Openverse, an index of Creative Commons pictures (here only those hosted by Flickr).
Anonymous clients get 10 searches a day, so results are kept on disk.   python -I openverse.py <dir> "query" ...
"""
import json
import os
import re
import sys
import time

import requests

d = sys.argv[1]
os.makedirs(d, exist_ok=True)
s = requests.Session()
s.headers['User-Agent'] = 'reference-image-fetcher/1.0'
for q in sys.argv[2:]:
    f = f"{d}/{re.sub(r'[^a-z0-9]+', '_', q.lower())}.json"
    if not os.path.exists(f):
        r = s.get('https://api.openverse.org/v1/images/', params={'q': q, 'source': 'flickr', 'license': 'by,by-sa,cc0,pdm', 'page_size': 20}, timeout=40)
        print(r.status_code, {k: v for k, v in r.headers.items() if 'available' in k.lower()})
        if r.status_code != 200:
            print(r.text[:300]); break
        json.dump(r.json(), open(f, 'w'))
        time.sleep(1)
    j = json.load(open(f))
    print('==', q, j['result_count'])
    for x in j['results']:
        print(x['id'][:8], x['title'][:60], '|', x['license'], '|', x['width'], x['height'], '|', (x['creator'] or '')[:22], '|', ' '.join(t['name'] for t in x['tags'][:7])[:70])
