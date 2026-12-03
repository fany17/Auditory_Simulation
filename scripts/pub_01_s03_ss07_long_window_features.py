# D44 feature math and approved fixed extraction; never changes EEG/envelope.
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
from scipy.signal import firwin,resample_poly
import pub_01_s03_ss07_long_window_joint as d

def mel_weights():
    def h2m(x):
        out=x/(200/3);mask=x>=1000
        out[mask]=15+np.log(x[mask]/1000)/(np.log(6.4)/27);return out
    def m2h(x):
        out=(200/3)*x;mask=x>=15
        out[mask]=1000*np.exp((np.log(6.4)/27)*(x[mask]-15));return out
    edges=m2h(np.linspace(h2m(np.array([0.]))[0],h2m(np.array([5000.]))[0],12))
    freq=np.arange(601,dtype=np.float64)*40;ramps=edges[:,None]-freq[None,:];diff=np.diff(edges)
    w=np.empty((10,601),np.float64)
    for i in range(10):w[i]=np.maximum(0,np.minimum(-ramps[i]/diff[i],ramps[i+2]/diff[i+1]))
    w*=2/(edges[2:]-edges[:-2])[:,None];return w

HANN=.5-.5*np.cos(2*np.pi*np.arange(1200,dtype=np.float64)/1200)
FIR=firwin(41,.5,window=('kaiser',5.0),scale=True).astype(np.float64)

def extract(audio,chunk=2048):
    d.need(audio.ndim==1 and audio.dtype==np.float32 and np.isfinite(audio).all(),'Existing raw mono FP32 actual audio')
    padded=np.pad(audio,(600,600),mode='constant');frames=np.lib.stride_tricks.sliding_window_view(padded,1200)[::375]
    d.need(len(frames)==1+len(audio)//375,'Exact nominal128Hz frame count')
    powerMel=np.empty((len(frames),10),np.float64);w=mel_weights()
    for a in range(0,len(frames),chunk):
        z=np.fft.rfft(np.asarray(frames[a:a+chunk],np.float64)*HANN,axis=-1)
        power=np.abs(z)**2;powerMel[a:a+chunk]=power@w.T
    # Explicit symmetric41 taps, constant0 boundaries and scipy delay compensation.
    result=resample_poly(powerMel,1,2,axis=0,window=FIR,padtype='constant',cval=0)
    d.need(result.shape==((len(frames)+1)//2,10) and np.isfinite(result).all(),'Exact finite64Hz target before FP32')
    return result.astype(np.float32),float(powerMel.min()),float(result.min())

def combine_moments(count,mean,m2,x):
    n=len(x);mu=x.mean(0);ss=((x-mu)**2).sum(0)
    if count==0:return n,mu,ss
    delta=mu-mean;total=count+n
    return total,mean+delta*(n/total),m2+ss+delta**2*(count*n/total)

def pure_feature_checks():
    # Independent reference weights from installed primary library, no data files.
    import librosa
    reference=librosa.filters.mel(sr=48000,n_fft=1200,n_mels=10,fmin=0,fmax=5000,htk=False,norm='slaney',dtype=np.float64)
    wdiff=float(np.max(np.abs(mel_weights()-reference)));d.need(wdiff<1e-14,'Independent Slaney frequency/area reference')
    rng=np.random.default_rng(4401);x=rng.normal(size=(31,10));actual=resample_poly(x,1,2,axis=0,window=FIR,padtype='constant',cval=0)
    direct=np.stack([np.convolve(x[:,i],FIR,mode='full')[20:20+2*((len(x)+1)//2):2] for i in range(10)],axis=1)
    fdiff=float(np.max(np.abs(actual-direct)));d.need(fdiff<1e-12,'Independent direct FIR decimation at time0')
    impulses=[]
    for n in [31,32,101]:
        for location in [0,n//2,n-1]:
            v=np.zeros(n);v[location]=1
            a=resample_poly(v,1,2,window=FIR,padtype='constant',cval=0)
            b=np.convolve(v,FIR,mode='full')[20:20+2*((n+1)//2):2]
            d.need(np.max(np.abs(a-b))<1e-14,'First/middle/tail fixed delay compensation')
            impulses.append(dict(length=n,location=location,peak_index=int(np.argmax(np.abs(a)))))
    # Independent scalar-centered FFT frames at first/middle/last, all actual math FP64.
    audio=rng.normal(size=5301).astype(np.float32);feature,_,minimum=extract(audio,chunk=3)
    frames=[]
    for i in range(1+len(audio)//375):
        frame=np.array([float(audio[j]) if 0<=j<len(audio) else 0. for j in range(i*375-600,i*375+600)])
        frames.append((np.abs(np.fft.rfft(frame*HANN))**2)@reference.T)
    frames=np.stack(frames);ref=np.stack([np.convolve(frames[:,i],FIR,'full')[20:20+2*((len(frames)+1)//2):2] for i in range(10)],axis=1).astype(np.float32)
    sdiff=float(np.max(np.abs(feature-ref)));d.need(sdiff<1e-7,'Independent first-to-last FFT/Slaney/FIR chain')
    d.need(feature.shape==((1+len(audio)//375+1)//2,10),'FP32 target frame geometry')
    return dict(passed=True,librosa_version=librosa.__version__,Slaney_maxabs=wdiff,direct_FIR_maxabs=fdiff,complete_synthetic_chain_maxabs=sdiff,
        impulse_checks=impulses,synthetic_output_minimum=minimum,real_audio_reads=0,NN=0,optimizer_updates=0)

def run():
    p=d.prepared();start=time.monotonic();cpu=time.process_time();out=d.ROOT/'features';out.mkdir()
    pure=pure_feature_checks();d.write(d.ROOT/'FEATURE_SYNTHETIC.json',pure)
    inventory=[]
    for row in p['audio_sources']:
        path=Path(row['path']);before=d.stamp(path);d.need(before==dict(bytes=row['NPZ_file_bytes'],mtime_ns=row['NPZ_mtime_ns']),'Original metadata audio stamp')
        digest=d.sha(path)  # Exactly once per original8GB set; no later raw rehash.
        with np.load(path,allow_pickle=False) as archive:
            audio=archive['audio'];fs=archive['fs']
            d.need(audio.shape==(row['source_samples'],) and audio.dtype==np.float32 and int(np.asarray(fs).item())==48000,'Actual existing audio sample rate/shape/dtype')
            feature,min128,min64=extract(audio)
        d.need(d.stamp(path)==before,'No source changes during CRC/read/hash/extract')
        needshape=(row['proposed_Mel64_frames'],10);d.need(feature.shape==needshape and len(feature)>=row['max_common_samples'],'No original cohort/length loss')
        dest=out/(row['story']+'.npy');temp=dest.with_suffix('.npy.writing')
        with temp.open('xb') as f:np.save(f,feature,allow_pickle=False);f.flush();os.fsync(f.fileno())
        temp.replace(dest)
        inventory.append(dict(story=row['story'],path=str(dest),shape=list(feature.shape),dtype='float32',bytes=dest.stat().st_size,sha256=d.sha(dest),stamp=d.stamp(dest),
            original_path=str(path),original_sha256=digest,original_stamp=before,fs=48000,samples=row['source_samples'],
            Mel128_minimum=min128,Mel64_precast_minimum=min64,Mel64_minimum=float(feature.min()),negative_values=int(np.count_nonzero(feature<0)),
            first_center_seconds=0.,sample_period_seconds=1/64,windowed_audio_fs=128,log=False))
        del audio,feature
        d.guard(p);d.write(d.ROOT/'FEATURE_PROGRESS.json',dict(completed=len(inventory),expected=46,process=d.identity()),live=True)
    # Only TRAIN union-prefix support. Each record/point counted once, same story repeats by actual record.
    inv=d.read(d.OLD/'INVENTORY.json');lookup={x['story']:x for x in inventory};count=0;mean=np.zeros(11);m2=np.zeros(11)
    for row in inv['phase_records']['train']:
        n=row['common_samples'];covered=((n-1920)//960)*960+1920
        env=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)
        mel=np.load(lookup[row['story']]['path'],mmap_mode='r',allow_pickle=False)
        d.need(len(env)>=n and len(mel)>=n,'Common coordinate unchanged in actual target arrays')
        for a in range(0,covered,8192):
            b=min(covered,a+8192);x=np.column_stack([np.asarray(env[a:b],np.float64),np.asarray(mel[a:b],np.float64)])
            d.need(np.isfinite(x).all(),'Finite original TRAIN stats');count,mean,m2=combine_moments(count,mean,m2,x)
    d.need(count==24107520,'Exact426-record union-prefix statistics, no overlap repeats/VAL')
    variance=m2/count;d.need(np.isfinite(variance).all() and (variance>=0).all(),'Finite stable TRAIN variance')
    constant=variance==0;std=np.sqrt(variance);std[constant]=1
    norm=d.ROOT/'TRAIN_TARGET_NORM.npz'
    with norm.open('xb') as f:np.savez(f,mean=mean,std=std,constant=constant,count=np.array(count,dtype=np.int64))
    d.write(d.ROOT/'FEATURE_MANIFEST.json',dict(features=inventory,source_sha256=d.sha(__file__),target_norm_path=str(norm),target_norm_sha256=d.sha(norm),target_norm_stamp=d.stamp(norm),
        target_stats_records=426,target_stats_count=count,target_stats_support='Union of record-local full1920/hop960 windows, once eachpoint perrecord',
        target_stats_channels=11,constant_channels=int(constant.sum()),VAL_target_stats_fits=0,
        feature_payload_bytes=sum(np.prod(x['shape']).item()*4 for x in inventory),feature_file_bytes=sum(x['bytes'] for x in inventory),
        original_audio_hashed_once=46,original_audio_bytes=sum(x['original_stamp']['bytes'] for x in inventory),negative_feature_values=sum(x['negative_values'] for x in inventory),
        power_convention='Unnormalized one-sided absFFT squared, no interior doubling; Slaney area+frequency, no log',
        resampler='Explicit41tap firwin(.5,Kaiser5), symmetric delay-corrected1/2 constant0',
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        new_Mel=True,new_NN=0,new_optimizer_updates=0,physical_sync_proven=False))
    d.write(d.ROOT/'FEATURE_COMPLETED.json',dict(passed=True,feature_manifest_sha256=d.sha(d.ROOT/'FEATURE_MANIFEST.json'),features=46,count=count,process=d.identity()))
    print(json.dumps(d.read(d.ROOT/'FEATURE_COMPLETED.json')))
if __name__=='__main__':run()
