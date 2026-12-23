import os,sys,time
from huggingface_hub import HfApi
api=HfApi(token=os.environ['HF_TOKEN']); R='synth-data/FInal_Synth_Audios_formatted'
D=os.path.expanduser('~/Desktop/submission_synthetic')
t=time.time()
api.upload_large_folder(repo_id=R,repo_type='dataset',folder_path=D,allow_patterns=['audio/*.wav'],ignore_patterns=['**/.DS_Store','.cache/**'],num_workers=4,print_report=False)
print('AUDIO UPLOAD DONE in %.0fs'%(time.time()-t),flush=True)
remote={f.rfilename for f in api.repo_info(R,repo_type='dataset').siblings if f.rfilename.startswith('audio/')}
local={'audio/'+f for f in os.listdir(D+'/audio') if f.endswith('.wav')}
print('remote audio',len(remote),'| missing on remote',len(local-remote),flush=True)
if local-remote: print('NOT UPLOADING MANIFEST: audio incomplete'); sys.exit(2)
api.upload_file(path_or_fileobj=D+'/manifest.jsonl',path_in_repo='manifest.jsonl',repo_id=R,repo_type='dataset',commit_message='Add run 2: 2,817 clips (4,848 total, 32.79 h); manifest merged, original 2,031 records unchanged')
print('MANIFEST UPLOADED',flush=True)
