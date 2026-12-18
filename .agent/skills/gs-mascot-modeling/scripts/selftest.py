"""Run from the skill folder or any workspace. Optional measured Momo regression."""
import argparse,json,sys,subprocess,tempfile,runpy,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

root=Path(__file__).resolve().parent.parent
def call(*args,fail=False):
    cmd=[sys.executable,'-B',str(root/'scripts/mascot.py'),*map(str,args)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    if fail:
        assert result.returncode!=0 and 'Unexpected changes' in result.stderr,result.stderr
    else:
        result.check_returncode()

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def test(tmp,source):
    out=tmp/'initial'
    call('build',root/'examples/pear.json',out)
    r=runpy.run_path(str(out/'model/runtime.py'))
    base=r['base']
    assert np.array_equal(base,r['pose']())
    mask=r['bone']==2
    rotated=r['pose'](leaf=.7)
    assert not np.allclose(base[mask,:3],rotated[mask,:3])
    assert np.array_equal(base[r['bone']==0],rotated[r['bone']==0])
    assert np.allclose(np.linalg.norm(np.diff(base[mask,:3],axis=0),axis=1),np.linalg.norm(np.diff(rotated[mask,:3],axis=0),axis=1),atol=1e-6)
    assert np.all(r['pose'](blink=1)[r['group']==r['rig']['parts']['eye']['index'],9]<-10)
    design=load(out/'design.json')
    design['parts'][2]['radii'][0]+=1
    candidate=tmp/'small.json'
    candidate.write_text(json.dumps(design))
    call('build',candidate,tmp/'changed','--base',out,'--change','tip')
    call('build',candidate,tmp/'forbidden','--base',out,'--change','leaf',fail=True)
    call('pack',out,tmp/'kit.zip')
    with zipfile.ZipFile(tmp/'kit.zip') as z:
        assert z.testzip() is None and z.read('model/rig.ply')==r['blob']
    print('PASS hierarchy, rest, blink, scoped edit, forbidden edit, ZIP',flush=True)
    bunny=load(root/'examples/bunny.json')
    bunny.update(angles=[0,90,180,270],animation=[['neutral',2],['wave',2]],layers=96)
    candidate.write_text(json.dumps(bunny))
    call('build',candidate,tmp/'bunny')
    target=tmp/'sprites'
    call('sprites',tmp/'bunny',target,'--maps','--stack','--gif')
    for i in range(4):
        def png(name):
            return cv2.imdecode(np.frombuffer((target/f'{name}_{i:03d}.png').read_bytes(),np.uint8),-1)
        assert np.array_equal(png('stack')[:,:,3],png('stack_normal')[:,:,3])
        a=png('color')[:,:,3]>0
        assert np.array_equal(a,png('normal')[:,:,3]>0)
        assert np.array_equal(a,png('depth')>0) and png('depth').dtype==np.uint16
    with Image.open(target/'preview.gif') as gif: assert gif.n_frames>1
    print('PASS second design, maps, stack, GIF',flush=True)
    if source:
        m=tmp/'momo'
        call('measure',source,m,'--crop',0,0,465,710)
        cfg=load(root/'examples/momo.json')
        cfg['front']='mask.png'
        (m/'design.json').write_text(json.dumps(cfg))
        call('build',m/'design.json',tmp/'regression')
        report=load(tmp/'regression/report.json')
        assert report['front_iou']>.94 and not report['warnings'],report
        print('PASS Momo silhouette and contacts',report['front_iou'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--momo-sheet',type=Path)
    with tempfile.TemporaryDirectory() as path:
        test(Path(path),parser.parse_args().momo_sheet)
