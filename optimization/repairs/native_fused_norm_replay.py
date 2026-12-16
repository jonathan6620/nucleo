from pathlib import Path
import json,os,subprocess,time
ROOT=Path('/workspace/nucleo-native-stages');OUT=ROOT/'export'
for _ in range(30):
 if (OUT/'terminal.json').exists():break
 time.sleep(1)
else:raise RuntimeError('Initial run still active; leave it intact')
(OUT/'terminal.json').rename(OUT/'terminal.fallback.json')
newout=OUT/'fused_layernorm';newout.mkdir()
source=(ROOT/'stages.py').read_text().replace('OUT = ROOT / "export"','OUT = ROOT / "export/fused_layernorm"')
source=source.replace('block.load_state_dict(state, strict=True)','block.load_state_dict(state, strict=True)\n    assert type(block.tri_mul_out.layer_norm_in).__name__ == "FusedLayerNorm", "Fused LayerNorm unavailable"')
source=source.replace('if e.get("name") in ["measured_reference", "measured_native"]','if e.get("name") in ["measured_reference", "measured_native"]\n                        and e.get("cat") == "user_annotation"')
p=ROOT/'stages_fused_norm.py';p.write_text(source);(OUT/'operations/stages_fused_norm.py').write_text(source)
env=os.environ.copy();env['PATH']=str(ROOT/'env/bin')+':'+env['PATH'];env['PYTHONPATH']=str(ROOT/'upstream');env['MAX_JOBS']='4';env['OMP_NUM_THREADS']='8';env['MKL_NUM_THREADS']='8';env['OPENBLAS_NUM_THREADS']='8'
started=time.monotonic();status='failed'
try:
 with (newout/'run.log').open('w') as log:
  result=subprocess.run([str(ROOT/'env/bin/python'),str(p)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=110)
  status='completed' if result.returncode==0 else 'failed'
 (newout/'receipt.json').write_text(json.dumps({'status':status,'seconds':time.monotonic()-started,'exit_code':result.returncode,'reason':'Expose installed ninja in PATH so original fused LayerNorm is selected; preserve fallback run. Filter CPU profiler annotations separately from duplicate GPU annotations.'},indent=2)+'\n')
except Exception as exc:
 (newout/'failure.json').write_text(json.dumps({'error':str(exc)})+'\n')
finally:
 import pipeline
 pipeline.finalize(status)
