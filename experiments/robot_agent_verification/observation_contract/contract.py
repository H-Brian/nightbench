"""Experimental recorder/consumer of observation evidence; no robot control.
A narrow pose predicate is not an execution/safety certificate.
Existing receipt fields are assumed to come from a known, trusted producer.
"""
import math
from numbers import Real
from collections import Counter
import json
from pathlib import Path
def finite(x):return isinstance(x,Real) and not isinstance(x,bool) and math.isfinite(x)
def verdict(receipt,scope='fixed_planar',margin_m=0.):
    """Return a typed verdict with reason. Physical task requires separate evidence."""
    def decision(status,reason):return dict(scope=scope,status=status,reason=reason)
    if scope not in ('fixed_planar','relative_planar','resting_height'):
        return decision('unknown','unsupported_contract')
    if not finite(margin_m) or not 0<=margin_m<=.02:return decision('unknown','invalid_margin')
    if scope=='resting_height':return decision('unknown','independent_height_support_evidence_missing')
    if not isinstance(receipt,dict) or receipt.get('metadata_fresh') is not True:return decision('unknown','timing_evidence_missing_or_invalid')
    if receipt.get('target_reference')!='observed':return decision('unknown','target_reference_missing')
    if receipt.get('object_status')!='visible_unique':return decision('unknown','object_evidence_missing_or_ambiguous')
    if scope=='fixed_planar':
        if receipt.get('world_reference')!='observed':return decision('unknown','world_reference_missing')
        d=receipt.get('target_displacement_m')
        if not finite(d) or d<0:return decision('unknown','target_displacement_invalid')
        if d>.008:return decision('negative','target_displacement_exceeds_contract')
    xy=receipt.get('relative_object_m')
    if not isinstance(xy,(list,tuple)) or len(xy)!=2 or not all(finite(x) for x in xy):return decision('unknown','object_coordinates_invalid')
    r=math.hypot(*xy)
    if margin_m and abs(r-.035)<=margin_m:return decision('unknown','near_boundary_uncertainty')
    return decision('positive' if r<=.035 else 'negative','relative_planar_predicate')
if __name__=='__main__':
    r=json.loads(Path('results.json').read_text())['rows']
    out={}
    for scope in ['fixed_planar','relative_planar','resting_height']:
        label=scope if scope!='resting_height' else 'fixed_resting_height_proxy'
        for margin in [0,.002,.005,.008]:
            rows=[(x,verdict(x['receipt'],scope,margin)) for x in r]
            # Margin 0 must exactly equal frozen original guard for both planar scopes.
            if scope!='resting_height' and margin==0:
                key='guarded_fixed' if scope=='fixed_planar' else 'guarded_relative'
                assert all(v['status']==x[key] for x,v in rows)
            out[f'{scope}:{margin}']=dict(counts={f'{y}_{c}':sum(x[label]==y and v['status']==c for x,v in rows) for y in [True,False] for c in ['positive','negative','unknown']},
                reasons=dict(Counter(v['reason'] for x,v in rows)))
    Path('contract_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
