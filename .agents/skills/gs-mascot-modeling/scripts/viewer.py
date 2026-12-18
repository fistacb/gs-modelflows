import base64,json
from pathlib import Path
import numpy as np

def preview(cfg,api,folder):
    def encode(b):
        return base64.b64encode(b).decode('ascii')
    rig=dict(api['rig'])
    rig['keys']={name:{'bytes':encode(key.tobytes())} for name,key in api['keys'].items()}
    rig['animation']=cfg.get('animation',[[name,8] for name in rig['presets']])
    rig['fps']=cfg.get('fps',12)
    rig['span']=cfg.get('span',1.35)
    p=api['base']
    packed=np.empty(len(p),dtype=[('xyzs','<f4',4),('rgba','u1',4),('gb','<u2',2)])
    packed['xyzs']=np.c_[p[:,:3],np.exp(p[:,10])]
    packed['rgba']=np.rint(np.clip(np.c_[.5+.28209479*p[:,6:9],1/(1+np.exp(-p[:,9]))],0,1)*255)
    packed['gb']=np.c_[api['group'],api['bone']]
    tpl=Path(__file__).with_name('viewer.tpl').read_text(encoding='utf8')
    data=json.dumps(rig,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (folder/'preview.html').write_text(tpl.replace('BASE64DATA',encode(packed.tobytes())).replace('RIGDATA',data),encoding='utf8')
