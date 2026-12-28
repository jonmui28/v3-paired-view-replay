def measure(group,step,config):
 home=U/'arms'/group/str(step)
 save(home/'configs.json',dict(model=config))
 label='prompt-'+group+'-'+str(step)
 inputs=[H/'dev/views.npz',home/'configs.json']
 outputs=['validation.json','iterations.json']
 src=U/'worker.py'
 assert get(U/'freeze.json')['worker.py']==sha(src)
 receipts=list((Q/'jobs'/label).glob("locust-*/_receipt.json"))
 if receipts:
  folder=receipts[0].parent
  for f in [src,*inputs]:assert sha(f)==sha(folder.parent/f.name)
 else:
  folder=runjob(label,src,inputs,outputs,['dev'])
 rec=get(folder/'_receipt.json')
 for file in outputs:
  assert rec['outputs'][file]==sha(folder/file)
  shutil.copyfile(folder/file,home/file)
 save(home/'receipt.json',dict(job=rec['slurm_job_id'],outputs=rec['outputs'],data=sha(inputs[0])))
 return {k.removeprefix('model_'):v for k,v in get(home/'validation.json').items()}
