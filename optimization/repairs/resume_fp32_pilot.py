from pathlib import Path
import json,os,shlex,subprocess,sys,time
p=Path('/Users/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/fp32_replay');sys.path.insert(0,str(p));import provision
for line in (provision.REPO/'.env').read_text().splitlines():
 if line.startswith('RUNPOD_API_KEY='):os.environ['RUNPOD_API_KEY']=shlex.split(line.split('=',1)[1])[0]
d=json.loads((p/'deployment.json').read_text());pid=d['id'];job=json.loads((p/'manifest.json').read_text())['id'];assert provision.call(['pod','get',pid])['desiredStatus']=='EXITED'
source=p/'provision.py';source.write_text(source.read_text().replace('"4m30s"','"240s"'))
cmd=[provision.GW,'register','--job-id',job,'--owner','geneweaver-protein-dna/full-intron-folding','--provider','runpod_research','--resource',pid,'--completion',f'cd {provision.REMOTE_WS} && python3 pipeline.py complete','--deadline','240s','--cost-limit-usd','0.19','--poll-interval','1m','--retry-budget','2','--on-complete','terminate','--artifacts',f'{provision.REMOTE_WS}/export:{provision.ARCHIVE_DEST}:5']
registered=subprocess.check_output(provision.SUP+[shlex.join(cmd)],text=True);provision.save('registration.json',{'argv':cmd,'response':registered,'destination':provision.ARCHIVE_DEST});provision.call(['pod','start',pid]);
for _ in range(20):
 d=provision.call(['pod','get',pid]);ssh=d.get('ssh') or {}
 if ssh.get('ip') and ssh.get('port'):
  c=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=3','-p',str(ssh['port']),'root@'+ssh['ip'],'true']
  if subprocess.run(c,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:break
 time.sleep(2)
else:raise RuntimeError('Resumed worker SSH unavailable; guard remains active')
provision.save('deployment.resumed.json',{k:d.get(k) for k in ['id','name','costPerHr','desiredStatus','ssh']});provision.save('deployment.json',{k:d.get(k) for k in ['id','name','costPerHr','desiredStatus','ssh']});provision.save('duration_repair.json',{'cause':'Supervisor duration parser accepts one unit; initial 4m30s rejected and worker stopped.','correction':'240s; register before resume; original budget retained.','resource':pid});subprocess.run([sys.executable,str(p/'dispatch.py')],check=True)
