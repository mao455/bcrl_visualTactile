"""Disposable invocation; reviewed implementation is native_data.cache_residual_episode."""
import argparse,fcntl,json,os,subprocess,threading,time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import psutil
import torch
from visuotactile.compact import sha256
from visuotactile.native_data import cache_residual_episode,visual_records
from visuotactile.models.native_dp import load_policy
from visuotactile.precision import state_fp32

def compare(left,right,prefix=''):
    rows=[]
    if isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:rows.extend(compare(left[key],right[key],prefix+'.'+key))
    elif isinstance(left,torch.Tensor):
        assert left.shape==right.shape and left.dtype==right.dtype
        exact=torch.equal(left,right)
        error=float((left.double()-right.double()).abs().max()) if left.numel() else 0.
        rows.append(dict(field=prefix,bitwise_equal=exact,maximum_absolute_error=error,shape=list(left.shape),dtype=str(left.dtype)))
    else:rows.append(dict(field=prefix,bitwise_equal=left==right))
    return rows

def gpu():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(gpu_utilization=float(text[0]),gpu_used_mib=float(text[1]),gpu_free_mib=float(text[2]),ram_available_gib=psutil.virtual_memory().available/2**30)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=2);p.add_argument('--modes',nargs='+',default=['tick','episode','episode_host']);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);root=Path(a.root);data=root/'state_data';info=json.loads((data/'data.json').read_text());ids=info['splits']['train']
    correction=[i for i in ids if i.startswith('tight_dagger_matched_') and info['entries'][i].get('trajectory_kind')=='expert_takeover_v1']
    selected=[ids[0],max(correction,key=lambda i:info['entries'][i]['length'])]
    ck=Path(a.checkpoint);checkpoint_sha=sha256(ck);saved=torch.load(ck,map_location='cpu',weights_only=False)
    assert checkpoint_sha==sha256(ck),'Mutable checkpoint changed'
    state_fp32();torch.set_num_threads(2)
    records=visual_records(data,selected,saved['contract']['modality'])
    binding=dict(base_checkpoint_sha256=checkpoint_sha,statistics_sha256=sha256(data/'statistics.pt'),data_sha256=sha256(data/'data.json'),residual_statistics_sha256=sha256(data/'statistics.pt'))
    # The benchmark never trains a residual. This binding pins every normalizer
    # file involved in the cache call; no previous DP predictions are loaded.
    report=dict(checkpoint=str(ck),checkpoint_sha256=checkpoint_sha,data_root=str(data),data_sha256=binding['data_sha256'],identities=selected,
        threads=torch.get_num_threads(),cpu_affinity=sorted(os.sched_getaffinity(0)),source_sha256=sha256(Path('visuotactile/native_data.py')),policy_source_sha256=sha256(Path('visuotactile/models/native_dp.py')),rows=[],parity=[],
        scope='same frozen actual EMA model, two complete real train episodes, FP32 DDIM16 H24 commit12; no optimizer updates; legacy/episode interleaved; production worker may compete',
        source_normalization='q_reached frontend normalization; residual binding points to same file only as benchmark identity, no residual model or training',started=time.time())
    proc=psutil.Process();lock=open('/tmp/tight_dagger_perf_gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        before=gpu();assert before['gpu_free_mib']>=6144 and before['ram_available_gib']>=14,before
        model=load_policy(saved,'cuda:0').requires_grad_(False).eval();del saved
        report['baseline_resources']=before
        report['competing_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
        lease=SimpleNamespace(block=nullcontext)
        actual_observe=model.observe;hidden=[]
        def observe(*args,**kwargs):
            memory=actual_observe(*args,**kwargs)
            hidden.append((memory.native,memory.visual))
            return memory
        model.observe=observe
        # The first full Core episode warms model kernels; no result or timing is
        # admitted. Every measured call still starts fresh recurrent memory/RNG.
        cache_residual_episode(model,records[selected[0]],info['entries'][selected[0]],lease,cache_identity=binding,transfer_mode='tick')
        torch.cuda.synchronize();hidden.clear();print('CACHE_WARMED',flush=True)
        for repeat in range(a.repeats):
            for index,identity in enumerate(selected):
                outputs={};order=a.modes if (repeat+index)%2==0 else list(reversed(a.modes))
                for mode in order:
                    samples=[];stop=threading.Event()
                    def collect():
                        while not stop.is_set():
                            try:samples.append(dict(utc=time.time(),**gpu(),cpu_percent=proc.cpu_percent()))
                            except Exception as e:samples.append(dict(error=str(e)))
                            stop.wait(.5)
                    thread=threading.Thread(target=collect,daemon=True);thread.start()
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();cpu=proc.cpu_times()
                    hidden.clear()
                    outputs[mode]=cache_residual_episode(model,records[identity],info['entries'][identity],lease,cache_identity=binding,transfer_mode='episode' if mode=='episode_host' else mode,scheduler_index_mode='host' if mode=='episode_host' else 'legacy')
                    torch.cuda.synchronize();seconds=time.perf_counter()-start;after=proc.cpu_times();stop.set();thread.join()
                    valid=[x for x in samples if 'gpu_utilization'in x]
                    assert all(x['gpu_free_mib']>=6144 and x['ram_available_gib']>=14 for x in valid),'Reserve fell below bound'
                    row=dict(repeat=repeat,identity=identity,mode=mode,ticks=len(records[identity]['time']),seconds=seconds,ticks_per_second=len(records[identity]['time'])/seconds,
                        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                        cpu_seconds=after.user+after.system-cpu.user-cpu.system,gpu_utilization_mean=sum(x['gpu_utilization']for x in valid)/len(valid),gpu_utilization_peak=max(x['gpu_utilization']for x in valid),
                        whole_card_vram_peak_mib=max(x['gpu_used_mib']for x in valid),resource_samples=samples)
                    outputs[mode]['_benchmark_native_hidden']=torch.stack([h[0]for h in hidden]).cpu()
                    outputs[mode]['_benchmark_visual_hidden']=torch.stack([h[1]for h in hidden]).cpu()
                    report['rows'].append(row);(out/'cache_benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in row.items()if k!='resource_samples'}),flush=True)
                for mode in a.modes:
                    if mode=='tick':continue
                    parity=compare(outputs['tick'],outputs[mode]);report['parity'].append(dict(repeat=repeat,identity=identity,mode=mode,fields=parity,bitwise_equal=all(r['bitwise_equal']for r in parity)))
                    assert all(r['bitwise_equal']for r in parity),'Cache tensor, hidden state or semantic metadata changed'
                (out/'cache_benchmark.json').write_text(json.dumps(report,indent=2))
        report.update(complete=True,ended=time.time(),all_fields_bitwise_equal=all(x['bitwise_equal']for x in report['parity']))
        seconds={mode:sum(r['seconds']for r in report['rows']if r['mode']==mode)for mode in a.modes}
        report['paired_total_seconds']=seconds;report['speedup']={mode:seconds['tick']/seconds[mode]for mode in a.modes if mode!='tick'};(out/'cache_benchmark.json').write_text(json.dumps(report,indent=2));print('CACHE_COMPLETE',report['speedup'],flush=True)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':main()
