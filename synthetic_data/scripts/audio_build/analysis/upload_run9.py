import os,sys,time
from huggingface_hub import HfApi
api=HfApi(token=os.environ['HF_TOKEN']); R='synth-data/Synth_Audios_run9_formatted'
D=os.path.expanduser('~/Desktop/submission_synthetic_run9')
api.create_repo(R,repo_type='dataset',private=True,exist_ok=True)
info=api.repo_info(R,repo_type='dataset'); print('repo ready:',R,'| private:',info.private,flush=True)
t=time.time()
api.upload_large_folder(repo_id=R,repo_type='dataset',folder_path=D,allow_patterns=['audio/*.wav'],ignore_patterns=['**/.DS_Store','.cache/**'],num_workers=4,print_report=False)
print('AUDIO UPLOAD DONE in %.0fs'%(time.time()-t),flush=True)
remote={f.rfilename for f in api.repo_info(R,repo_type='dataset').siblings if f.rfilename.startswith('audio/')}
local={'audio/'+f for f in os.listdir(D+'/audio') if f.endswith('.wav')}
print('remote audio',len(remote),'| local',len(local),'| missing on remote',len(local-remote),flush=True)
if local-remote: print('NOT UPLOADING MANIFEST: audio incomplete'); sys.exit(2)
api.upload_file(path_or_fileobj=D+'/manifest.jsonl',path_in_repo='manifest.jsonl',repo_id=R,repo_type='dataset',commit_message='Run 9: 3,812 clips (30.50 h), unscored transcripts (Haiku 627, Muse 3,185), Sarvam 5.2 manifest + 24 kHz mono WAV')
print('MANIFEST UPLOADED',flush=True)
