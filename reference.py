"""Scoring reference transcribed separately from the specified 7 February 2022 version."""
reference=dict(quiet=dict(both=dict(mean=.9674,max=1.,sd=.0472),image=dict(max=.7962),trace=dict(max=.9998)),
               noisy=dict(both=dict(mean=.9315,max=.9853,sd=.0707),image=dict(max=.8485),trace=dict(max=.7833)))

def compare(outcomes):
    table={}
    for t,ref in reference.items():
        for key in ['both','image','trace']:
            k=t+'_paired_'+key
            record=outcomes[k]
            comp=ref[key]
            primary='mean'if key=='both'else 'max'
            table[k]=dict(statistic=primary,reference=comp,independent=dict(mean=record['mean'],sd=record['sd'],
                         max=record['max'],ci95=record['ci95']),delta_pp=100*(record[primary]-comp[primary]),
                         sensitivity_delta_pp=100*(outcomes[t+'_sd_paired_'+key][primary]-comp[primary]))
    return table
