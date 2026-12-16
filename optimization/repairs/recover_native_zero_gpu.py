from pathlib import Path
import json,os,shlex,subprocess,sys,time,urllib.request
p=Path('/Users/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/fp32_resident');sys.path.insert(0,str(p));import provision
for line in (provision.REPO/'.env').read_text().splitlines():
 if line.startswith('RUNPOD_API_KEY='):os.environ['RUNPOD_API_KEY']=shlex.split(line.split('=',1)[1])[0]
query='mutation { podResumeZeroGpu(input: {podId: "ktlocaq5g9rrem"}) { id desiredStatus } }'
request=urllib.request.Request('https://api.runpod.io/graphql',data=json.dumps({'query':query}).encode(),headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY'],'Content-Type':'application/json'})
with urllib.request.urlopen(request,timeout=15) as response:result=json.load(response)
if result.get('errors'):raise RuntimeError(result['errors'])
print(json.dumps(result),flush=True)
for _ in range(20):
 d=provision.call(['pod','get','ktlocaq5g9rrem']);s=d.get('ssh') or {}
 if s.get('ip') and s.get('port'):
  ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=2','-p',str(s['port'])];host='root@'+s['ip']
  if subprocess.run(ssh+[host,'true'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:break
 time.sleep(1)
else:raise RuntimeError('Recovery SSH unavailable; guard remains active')
provision.save('deployment.recovery.json',{k:d.get(k) for k in ['id','gpuCount','costPerHr','desiredStatus','ssh']})
cmd='cd /workspace/nucleo-native-stages && python3 -c '+shlex.quote('from pathlib import Path; import pipeline,shutil; p=Path("export"); shutil.copy2("fused_norm_replay.py",p/"operations/fused_norm_replay.py"); pipeline.finalize("interrupted_at_guard") if not (p/"terminal.json").exists() else None; print((p/"terminal.json").read_text()[:100])')
subprocess.run(ssh+[host,cmd],check=True)
transfer=['rsync','-rt','--checksum','--partial','-e',shlex.join(ssh+['-i','/etc/workflow-supervision/id_ed25519']),host+':/workspace/nucleo-native-stages/export/',provision.ARCHIVE_DEST+'/']
subprocess.run(provision.SUP+['mkdir -p '+shlex.quote(provision.ARCHIVE_DEST)+' && '+shlex.join(transfer)],check=True)
verify='from pathlib import Path; import json,hashlib; p=Path('+repr(provision.ARCHIVE_DEST)+'); j=json.loads((p/"terminal.json").read_text()); bad=[n for n,h in j["files"].items() if not (p/n).is_file() or hashlib.sha256((p/n).read_bytes()).hexdigest()!=h]; print(json.dumps({"verified":not bad,"files":len(j["files"]),"bad":bad,"status":j["status"]})); assert not bad'
subprocess.run(provision.SUP+['python3 -c '+shlex.quote(verify)],check=True)
print('Recovery verified; ready for disposable worker deletion',flush=True)
