'''Verify the one-sided auxiliary bounds as written in decimal JSON.
Only the standard library and integer enclosure primitives are used.
'''
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from math import factorial, isqrt
import json

if __package__:
    from .fixed_memory_integer import exp_bounds, atan_sum
else:
    from fixed_memory_integer import exp_bounds, atan_sum

S = 10**30
PI = 16*atan_sum(5,24)-4*atan_sum(239,9)
PI_HI = 16*atan_sum(5,25)-4*atan_sum(239,10)
C = sum(Q((-1)**i*2**(i+1),factorial(i)*(2*i+1)) for i in range(50))
assert C > 1 and 3 < PI < PI_HI < 4


def sqrt_bounds(x):
    n = isqrt(x.numerator*S*S//x.denominator)
    return Q(n,S), Q(n+1,S)


@lru_cache(None)
def log_bounds(x):
    '''For 1 < x < exp(256), bisect using certified exp intervals.'''
    assert 1 < x < exp_bounds(256)[0]
    left,right = 0,256*S
    while right-left > 1:
        mid = (left+right)//2
        low,high = exp_bounds(Q(mid,S))
        if high < x:
            left = mid
        elif low > x:
            right = mid
        else:
            assert exp_bounds(Q(mid-1,S))[1] < x < exp_bounds(Q(mid+1,S))[0]
            return Q(mid-1,S),Q(mid+1,S)
    return Q(left,S),Q(right,S)


def crossing(lo,hi,d):
    assert hi >= lo > 2
    e = exp_bounds(lo**2/2)[0]
    denom = C*(e-exp_bounds(2)[1])/hi
    assert denom > 0
    return 1/(sqrt_bounds(2*PI)[0]*lo*e)+((exp_bounds(Q(1,2))[1]-1+log_bounds(hi)[1])/2+d)/denom


def upper(x):
    # Test both the exact decimal and the binary64 interpretation.
    return min(x, Q(float(x)))


def lower(x):
    return max(x, Q(float(x)))


def verify(data):
    f = Q('0.045')
    cases = [('base',data,10**9,50,50)]
    definitions = [
        ('baseline_Oreq050_fm050_z1e9',10**9,50,50),
        ('relaxed_Oreq040_fm050_z1e9',10**9,40,50),
        ('extreme_fm099_Oreq050_z1e9',10**9,50,99),
        ('shorter_early_z1e6_Oreq050',10**6,50,50),
        ('all_relaxed_Oreq040_fm099_z1e6',10**6,40,99)]
    assert set(data['sensitivity_bounds'])=={x[0] for x in definitions}
    cases.extend((key,data['sensitivity_bounds'][key],z,b,h) for key,z,b,h in definitions)
    for key,block,z,b,h in cases:
        p = block['parameters']
        r,g = Q(b,100),Q(h,100)
        assert (p['f_early'],p['Omega_req_late'],p['f_minus_late'])==(f,r,g)
        assert p['z_early_range']==[1000,z] and p['z_total_range']==[0,z]
        T = log_bounds(Q(1+z,1001)**6*((1-f)/(1+f))**2)[0]
        L = log_bounds((1+z)**8*((1+g)/(1-f))**2)[1]
        assert 0 < lower(p['T_deterministic_iv_lower']) <= T and upper(p['L_tot_deterministic_iv_upper']) >= L,key
        rows = block['minimax_table_by_tau_c']
        assert [x['tau_c'] for x in rows]==([1,2,4,8,16,32,64] if key=='base' else [1,4,16])
        for row in rows:
            tau = row['tau_c']
            a = Q(row['alpha_decimal_witness'])
            assert a > 0
            B2 = (f*(1+f)/((1-f)*a))**2*16*PI_HI/1485
            gap = PI**2/(4*B2)-Q(1,2)
            assert gap > 0
            early = 1/exp_bounds(T*gap/tau)[0]
            lo = r*sqrt_bounds(PI/210)[0]/a
            hi = r*sqrt_bounds(PI_HI/210)[1]/a
            bound = max(early,crossing(lo,hi,L/tau))
            assert 0 < bound <= upper(row['P_minimax_iv_certified_upper']) < 1,(key,tau,'probability')
            logcap = upper(row['log10_P_minimax_iv_certified_upper'])
            assert logcap < 0 and bound*exp_bounds(-logcap*log_bounds(10)[1])[1] <= 1,(key,tau,'log probability')
    grid = data['one_sided_grid_diagnostic']
    assert len(grid)==3
    for row,(u,L,tau) in zip(grid,[(Q(5,2),4,1),(Q(3),10,2),(Q(7,2),20,4)]):
        assert (row['u'],row['L'],row['tau_c'])==(u,L,tau)
        assert crossing(u,u,Q(L,tau)) <= upper(row['one_sided_iv_upper_bound'])


def load(path):
    return json.loads(path.read_bytes(),parse_float=Q)['auxiliary_minimax_bounds']


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    for tag in ('scaled','mean'):
        verify(load(Path(__file__).resolve().parents[1]/'data'/('distances_'+tag+'.json')))
        print(tag,'22 witness rows and 3 stationary crossing caps passed')
