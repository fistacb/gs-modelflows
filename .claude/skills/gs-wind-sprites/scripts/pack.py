"""Validate wind frames and optionally export sheets or a standalone toy."""
import argparse
import base64
import json
import re
from pathlib import Path
from PIL import Image

DIRECTIONS = ['away','away_right','right','toward_right','toward','toward_left','left','away_left']


def key(view, direction, level):
    local = (direction + view) % 8 if level else 0
    return f'{view}{local}{level}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--sheets', type=Path)
    p.add_argument('--toy', type=Path)
    p.add_argument('--name', default='Wind')
    p.add_argument('--views', default='01234567')
    p.add_argument('--reaction', action='store_true')
    p.add_argument('--foot', type=float, help='normalized foot Y from top')
    a = p.parse_args()
    if not re.fullmatch('[0-7]+', a.views) or len(set(a.views)) != len(a.views):
        p.error('views must be unique digits 0..7')
    if not re.fullmatch(r'[\w-]+', a.name):
        p.error('use letters, digits, dash or underscore for name')
    if a.toy and set(a.views) != set('01234567'):
        p.error('toy requires all 8 views')
    for dest in (a.sheets, a.toy):
        if dest and dest.exists():
            p.error(f'use a new output path: {dest}')
    views = list(map(int, a.views))
    levels = list(range(7 if a.reaction else 6))
    files = {}
    size = None
    for view in views:
        for level in levels:
            for direction in range(8 if level else 1):
                k = key(view, direction, level)
                path = a.source / (k + '.webp')
                if not path.is_file():
                    p.error(f'missing {path}')
                with Image.open(path) as im:
                    size = size or im.size
                    if im.size != size or im.mode != 'RGBA' or im.format != 'WEBP':
                        p.error(f'expected {size} RGBA WebP: {path}')
                    box = im.getchannel('A').getbbox()
                    if not box or min(box[:2]) == 0 or box[2] == size[0] or box[3] == size[1]:
                        p.error(f'empty or touches edge: {path}')
                    if not files and a.foot is None:
                        a.foot = box[3] / size[1]
                files[k] = path
    w, h = size
    if not 0 < a.foot <= 1:
        p.error('foot must be in (0,1]')
    print(f'{len(files)} frames {w}x{h}, foot={a.foot:.5f}')
    if a.sheets:
        meta = dict(cell=[w,h], pivot=[0.5,a.foot], columns=DIRECTIONS,
                    rows=['calm','breeze','light','strong','gale','gust']+(['reaction'] if a.reaction else []),
                    yaw_degrees={}, direction_space='screen travel')
        capture = a.source / 'capture.json'
        if capture.exists():
            meta['strengths'] = json.loads(capture.read_text(encoding='utf8'))['strengths']
        a.sheets.mkdir(parents=True)
        for view in views:
            atlas = Image.new('RGBA',(8*w,len(levels)*h))
            for level in levels:
                for direction in range(8):
                    with Image.open(files[key(view,direction,level)]) as im:
                        atlas.paste(im,(direction*w,level*h))
            name = f'{a.name}_view{view}.png'
            atlas.save(a.sheets/name)
            meta['yaw_degrees'][name] = view*45
        (a.sheets/'index.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    if a.toy:
        data = {k:'data:image/webp;base64,'+base64.b64encode(f.read_bytes()).decode()
                for k,f in files.items()}
        html = (Path(__file__).resolve().parents[1]/'assets'/'toy.html').read_text(encoding='utf8')
        config = dict(w=w,h=h,foot=a.foot,reaction=a.reaction,name=a.name)
        html = html.replace('/*CONFIG*/',json.dumps(config)).replace('/*SPRITES*/',json.dumps(data))
        a.toy.parent.mkdir(exist_ok=True,parents=True)
        with a.toy.open('x',encoding='utf8') as out:
            out.write(html)


if __name__ == '__main__':
    main()
