from copy import deepcopy
from datetime import datetime,timedelta,timezone
from pathlib import Path
import json,subprocess
from workflow_supervision.registry import Registry,resource_lock
from workflow_supervision.model import Outcome,State
subprocess.run(['systemctl','is-active','--quiet','gw-guard.timer'],check=True)
r=Registry(Path('/var/lib/workflow-supervision'));name='nucleo-native-resident-20261216';target='nucleo-native-export-20261216'
r.acquire()
try:
 with resource_lock(r.root,'runpod_research','ktlocaq5g9rrem'):
  job=r._read(r.active/(name+'.json'))
  assert job.resources[0].resource_id=='ktlocaq5g9rrem'
  assert job.deadline < datetime.now(timezone.utc)
  recovery=deepcopy(job);recovery.job_id=target;recovery.state=State.REGISTERED;recovery.history=[];recovery.ledger={};recovery.runtime={'purpose':'Recover existing files only; no scientific process restart','attempt':1,'max_attempts':1,'provider_stop_confirmed':'Runpod GET desiredStatus EXITED after deadline guard','prior_compute_job':name};recovery.registered_at=datetime.now(timezone.utc);recovery.deadline=recovery.registered_at+timedelta(seconds=120);recovery.cost_limit_usd=.08
  r.record(Outcome(job_id=name,at=datetime.now(timezone.utc),action='recover',reason='Compute lease expired and provider confirms EXITED. Transfer retained output recovery to a separate bounded export-only lease.',state_before=job.state,state_after=State.EXPIRED,detail={'recovery_job':target,'no_scientific_restart':True}),job)
finally:r.release()
path=r.register(recovery)
print(json.dumps({'registered':target,'path':str(path),'deadline':recovery.deadline.isoformat(),'cost_cap_usd':.08,'guard_timer_active':True}))
