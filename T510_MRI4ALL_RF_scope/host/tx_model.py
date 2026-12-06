"""Offline design/golden reference; no board or RFDC access."""
import json
from pathlib import Path
import numpy as np

PROFILE=Path(__file__).resolve().parents[1]/'integration'/'tx_candidate.json'


def coefficients():
    return json.loads(PROFILE.read_text(encoding='utf8'))['coefficients']


def quantize_q16(x):
    rounded=(abs(int(x))+32768)//65536
    if x<0: rounded=-rounded
    return max(-32768,min(32767,rounded)),not -32768<=rounded<=32767


def tx_reference(pairs,gates=None):
    """Independent full convolution; returns all filter tails, no pipeline delay."""
    pairs=list(pairs)
    if gates is None: gates=[True]*len(pairs)
    if len(gates)!=len(pairs): raise ValueError('Gate count differs from IQ count')
    for pair in pairs:
        if len(pair)!=2 or any(type(v) is not int or not -32768<=v<=32767 for v in pair):
            raise ValueError('Expected IQ16 pairs')
    if any(type(g) is not bool for g in gates): raise ValueError('Gates must be bool')
    if not pairs: return [],[],False
    h=np.array(coefficients(),dtype=np.int64)
    channels=[]; clip=False
    for k in (0,1):
        up=np.zeros(2*len(pairs),dtype=np.int64)
        up[::2]=[p[k] if gate else 0 for p,gate in zip(pairs,gates)]
        raw=np.convolve(up,h,mode='full')
        channel=[]
        for v in raw:
            y,clipped=quantize_q16(v); channel.append(y); clip|=clipped
        channels.append(channel)
    gate_up=np.zeros(2*len(pairs),dtype=np.int64)
    gate_up[::2]=gates
    busy=np.convolve(gate_up,np.ones(len(h),dtype=np.int64),mode='full')>0
    return list(zip(channels[0],channels[1])),list(map(bool,busy)),bool(clip)


def filter_analysis():
    p=json.loads(PROFILE.read_text(encoding='utf8')); h=np.array(p['coefficients'])/65536
    fs=p['output_rate_candidate_hz']; n=np.arange(len(h))
    response=[]
    for f in (0,100000,1000000,30000000,fs/2-100000):
        # Divide by 2 to normalize the interpolation filter's DC gain.
        a=abs(np.sum(h*np.exp(-2j*np.pi*f/fs*n)))/2
        response.append(dict(frequency_hz=f,normalized_magnitude_db=float(20*np.log10(max(a,1e-30)))))
    return dict(status='ANALYTICAL_FIR_ONLY_NOT_RF_QUALIFICATION',response=response,
                group_delay_output_samples=(len(h)-1)/2,pipeline_latency_output_cycles=6,
                coefficient_sum=int(sum(p['coefficients'])),phase_dc_sums=[int(sum(p['coefficients'][k::2])) for k in (0,1)],
                worst_phase_l1_gain=max(sum(abs(v) for v in p['coefficients'][k::2])/65536 for k in (0,1)),
                note='Allow headroom: a full-scale envelope may overshoot and saturate. No analog/RFDC response included.')
