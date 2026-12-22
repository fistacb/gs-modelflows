"""CLI for measured mascots. Every command writes to a fresh path."""
import argparse,json,runpy,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from compile_rig import compile_rig,write_json,digest
from review import check
from shared.texture_sampling import prepare_texture

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def measure(args):
    im=Image.open(args.image).convert('RGBA')
    if args.crop: im=im.crop(args.crop)
    pix=np.array(im)
    if pix[:,:,3].min()<128:
        mask=pix[:,:,3]>127
    else:
        mask=pix[:,:,:3].min(2)<args.threshold
        labels,n=ndimage.label(mask,structure=np.ones((3,3)))
        if not n: raise ValueError('No foreground')
        mask=ndimage.binary_fill_holes(labels==np.bincount(labels.ravel())[1:].argmax()+1)
    if not mask.any(): raise ValueError('Empty silhouette')
    im.putalpha(Image.fromarray(np.uint8(mask)*255))
    dest=args.out
    dest.mkdir(parents=True)
    im.save(dest/'mask.png')
    write_json(dest/'rows.json',dict(source_sha=digest(args.image.read_bytes()),crop=args.crop,bbox=im.getbbox(),rows=scan(mask)))

def scan(mask):
    rows=[]
    for y in np.flatnonzero(mask.any(1)):
        edges=np.flatnonzero(np.diff(np.r_[0,mask[y],0])).reshape(-1,2)
        rows.append([int(y),edges.tolist()])
    return rows

def sections(args):
    if args.out.exists(): raise FileExistsError(args.out)
    write_json(args.out,dict(sections=section_rows(args.plan)))

def section_rows(plan):
    # The artist chooses the shared anchors, silhouette components and occluded rows.
    spec=load(plan)
    def bounds(key):
        evidence=load(plan.parent/spec[key])
        if not evidence.get('source_sha') or not evidence.get('bbox'):
            raise ValueError(f'{key}: use rows.json from measure')
        rows=evidence['rows']
        return {y:intervals for y,intervals in rows}
    F,S=bounds('front'),bounds('side')
    f0,f1=spec['front_y']
    s0,s1=spec['side_y']
    scale=(s1-s0)/(f1-f0)
    if scale<=0: raise ValueError('Use top and bottom anchors')
    samples=[]
    for sample in spec['samples']:
        y=sample['y']
        sy=round(s0+(y-f0)*scale)
        def interval(rows,k,key):
            choice=sample.get(key,0)
            if isinstance(choice,list): return choice
            parts=rows[k]
            if key not in sample and len(parts)!=1: raise ValueError(f'Choose {key} interval at y={y}')
            a,b=parts[choice]
            return a,b-1
        left,right=interval(F,y,'front')
        a,b=interval(S,sy,'side')
        z0=spec['side_axis']
        near,far=(z0-a,z0-b) if spec.get('faces_left',True) else (b-z0,a-z0)
        samples.append([y,(left+right)/2,(right-left)/2,near/scale,far/scale])
    return samples

def acknowledge(run, reason):
    report=load(run/'report.json')
    if report['source']!=digest((run/'model/rig.ply').read_bytes()):
        raise ValueError('Stale check')
    if not report['warnings']: return
    if not reason or not reason.strip():
        raise ValueError(f"Review {run}/report.json: {report['warnings']}. Fix or supply --warning-reason.")
    with (run/'warning_decisions.jsonl').open('a',encoding='utf8') as file:
        print(json.dumps(dict(source=report['source'],warnings=report['warnings'],
                              reason=reason.strip()),ensure_ascii=False),file=file)


def build(args):
    cfg=load(args.design)
    if getattr(args,"theme",None):
        from shared.themes import apply_theme
        cfg=apply_theme(cfg,args.theme)
    from shared.themes import apply_looks
    cfg=apply_looks(cfg)
    ref=None
    evidence=dict(parts={},deviations=[],front=None)
    for part in cfg['parts']:
        if 'section_plan' in part:
            if 'sections' in part: raise ValueError("Use section_plan or sections")
            plan=args.design.parent/part.pop('section_plan')
            part['sections']=section_rows(plan)
            evidence['parts'][part['id']]=dict(plan=str(plan),sha256=digest(plan.read_bytes()))
        elif 'sections' in part:
            evidence['deviations'].append(part['id']+': provided sections, measurement not verified')
    if args.require_measurements and (not evidence['parts'] or evidence['deviations']):
        raise ValueError("Use section_plan for all profile parts: "+str(evidence['deviations']))
    if cfg.get('front'):
        path=args.design.parent/cfg['front']
        ref=Image.fromarray(prepare_texture(Image.open(path).convert('RGBA'),cfg.get('white_threshold')))
        mask=np.asarray(ref)[:,:,3]>127
        if not mask.any(): raise ValueError("Empty front mask")
        evidence['front']=dict(source_sha=digest(path.read_bytes()),bbox=ref.getbbox(),rows=scan(mask))
        if ref.getchannel('A').getextrema()[0]==255: raise ValueError('Use a front image with an alpha silhouette')
    dest=args.out
    dest.mkdir(parents=True)
    img=np.asarray(ref.convert('RGB'),float) if ref else None
    # Keep texture tiles with the result so that its design.json can be rebuilt.
    tiles={}
    for item in [cfg,*cfg['parts']]:
        spec=item.get('surface')
        for key in ('tint','color','height') if isinstance(spec,dict) and spec.get('type')=='texture' else ():
            if key in spec:
                path=args.design.parent/spec[key]
                tiles.setdefault(path,f'textures/{len(tiles):02}-{path.name}')
                spec[key]=tiles[path]
    for path,name in tiles.items():
        (dest/'textures').mkdir(exist_ok=True)
        (dest/name).write_bytes(path.read_bytes())
    def load_tile(name,mode):
        with Image.open(dest/name) as im: return np.array(im.convert(mode))
    rig=compile_rig(cfg,img,dest/'model',load_tile)
    if ref:
        ref.save(dest/'reference.png')
        cfg['front']='reference.png'
    write_json(dest/'design.json',cfg)
    write_json(dest/'measurements.json',evidence)
    api=runpy.run_path(str(dest/'model/runtime.py'))
    if args.base:
        old=load(args.base/'model/skeleton.json')
        changed=set(args.change)
        parts=set(old['parts'])|set(rig['parts'])
        if changed-parts: raise ValueError('Unknown part in --change')
        invalid=[]
        for name in sorted(parts-changed):
            before,after=old['parts'].get(name),rig['parts'].get(name)
            if not before or not after or any(before[k]!=after[k] for k in ('hash','bone')):
                invalid.append(name)
        previous=load(args.base/'design.json')
        for field in ['bones','presets','frame','animation','fps','contacts','angles','span','layers','sprite_size']:
            if previous.get(field)!=cfg.get(field): invalid.append(field)
        for field in ['parts','features']:
            prev={v['id']:v for v in previous.get(field,[])}
            cur={v['id']:v for v in cfg.get(field,[])}
            for name in (set(prev)|set(cur))-changed:
                if prev.get(name)!=cur.get(name): invalid.append('definition '+name)
        if old['bones']!=rig['bones'] or old['controls']!=rig['controls']:
            invalid.append('skeleton or controls')
        if invalid: raise ValueError('Unexpected changes: '+str(invalid))
    for name,count in cfg.get('animation',[]):
        if name not in rig['presets'] or not isinstance(count,int) or count<=0:
            raise ValueError('Bad animation segment: '+name)
    if cfg.get('fps',12)<=0 or cfg.get('animation')==[]:
        raise ValueError('Bad timeline')
    from viewer import preview
    preview(cfg,api,dest/'model')
    report=check(cfg,api,dest,ref)
    report['deviations']=evidence['deviations']
    report['status']='review' if report['warnings'] else 'checked'
    write_json(dest/'report.json', report)
    manifest={p.name:digest(p.read_bytes()) for p in (dest/'model').iterdir() if p.is_file()}
    write_json(dest/'manifest.json',dict(files=manifest,design=digest((dest/'design.json').read_bytes())))
    print(json.dumps(report['warnings']),report.get('front_iou'),report['points'])

def package(args):
    d=args.run
    report=load(d/'report.json')
    if report['source']!=digest((d/'model/rig.ply').read_bytes()): raise ValueError('Stale check')
    with zipfile.ZipFile(args.output,'x',zipfile.ZIP_DEFLATED) as z:
        for name in load(d/'manifest.json')['files']:
            z.write(d/'model'/name,'model/'+name)
    with zipfile.ZipFile(args.output) as z:
        if z.testzip(): raise ValueError('ZIP integrity error')

def main():
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(required=True)
    m=subs.add_parser('measure')
    m.add_argument('image',type=Path)
    m.add_argument('out',type=Path)
    m.add_argument('--crop',type=int,nargs=4)
    m.add_argument('--threshold',type=int,default=165)
    m.set_defaults(fn=measure)
    t=subs.add_parser('sections')
    t.add_argument('plan',type=Path)
    t.add_argument('out',type=Path)
    t.set_defaults(fn=sections)
    b=subs.add_parser('build')
    b.add_argument('design',type=Path)
    b.add_argument('out',type=Path)
    b.add_argument('--theme',type=Path)
    b.add_argument('--base',type=Path)
    b.add_argument('--change',nargs='+',default=[])
    b.add_argument('--require-measurements',action='store_true')
    b.add_argument('--warning-reason')
    b.set_defaults(fn=build)
    for command in ['pack','sprites']:
        cmd=subs.add_parser(command)
        cmd.add_argument('--warning-reason')
        cmd.add_argument('run',type=Path)
        cmd.add_argument('output',type=Path)
        if command=='pack':cmd.set_defaults(fn=package)
        else:
            from sprites import export
            for opt in ['--maps','--stack','--gif']: cmd.add_argument(opt,action='store_true')
            cmd.set_defaults(fn=export)
    args=p.parse_args()
    if getattr(args,'change',None) and not args.base: p.error('--change needs --base')
    if hasattr(args,'run'):
        m=load(args.run/'manifest.json')
        if m['design']!=digest((args.run/'design.json').read_bytes()): raise ValueError('Stale design')
        for name,sha in m['files'].items():
            if Path(name).name!=name or digest((args.run/'model'/name).read_bytes())!=sha:
                raise ValueError('Changed model: '+name)
    if hasattr(args,'maps') and not (args.maps or args.stack or args.gif):
        p.error('Select --maps, --stack or --gif')
    if getattr(args,'base',None):
        acknowledge(args.base,args.warning_reason)
    if hasattr(args,'run'):
        acknowledge(args.run,args.warning_reason)
    args.fn(args)
if __name__=='__main__': main()
