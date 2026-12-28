"""Factory scientific interpretation from evidence packets without the benchmark identity or scores."""
from pathlib import Path
import json
from research_factory.model_roles import invoke_role

def read(p):
    return json.loads(p.read_bytes())
def record(home,tag,rid,body):
    path=home/(tag+'.json')
    if path.exists():
        entry=read(path)
        assert body==entry['input']
        return entry['answer']
    trace={'historical':True}
    answer=invoke_role(rid,body,trace)
    trace.pop('raw_response',None)
    assert trace['status']=='valid' and trace['web_search']=='disabled'
    with path.open('x',encoding='utf8')as fp:
        json.dump(dict(input=body,answer=answer,trace=trace),fp,indent=2)
    return answer

def analyze(directory):
    home=directory/'agents'
    protocol=read(home/'design.json')
    scores=read(directory/'scores.json')
    packet=read(home/'problem.json')
    evidence=[]
    for title,settings in [('base',['quiet','noisy','primary']),('sensitivity',['quiet_sd','noisy_sd','scale_sensitivity'])]:
        def include(k):
            return any(k.startswith(t+'_')for t in settings) and ('_sd_'in k)==(title=='sensitivity') or k.startswith(settings[-1]+'_')
        results={k:{n:round(v[n],7)for n in ['mean','max','sd']}|{'interval':list(map(lambda x:round(x,7),v['ci95']))} for k,v in scores.items()if include(k)or k=='single_image'}
        evidence.append(dict(id=title,kind='comparison',details=results))
    stats=read(directory/'job-hashes.json')
    diagnostics=[dict(seed=i,iteration_max=max(s['iterations'].values()),iteration_limits=[k for k,v in s['iterations'].items()if v>=100],validation=s['validation'])for i,s in stats.items()]
    evidence.append(dict(id='integrity',kind='diagnostic',details=dict(
        archive='Synthetic pairing of MNIST with another measurement. Blinded audit AFTER freezing the role design confirms that the second channel was fabricated from the numerical categories with added independent noise. This is a data provenance caveat. Model fitting never read any class vector. Fitting and optimal label assignment were separate jobs. Inputs were matched across ablations and conditions, test indices fixed. The two alternatives use the same standardized random perturbations at two different scales.',
        metrics='Values except directional transfer are FRACTIONS with maximum, mean and sample SD on 10 restarts separately; CI from 2000 paired bootstrap draws over test specimens and seeds, conditional on one training set. Both means paired training + paired inference. Image and trace denote missing-input inference with paired training. Single means same-view clustering trained just on that modality. Fixed uses the paired test-to-class permutation for single-view predictions. i2t and t2i are variance explained by ridge on transformed retained spaces for image to trace and reverse. Values marked shuffled train with the pairing destroyed, intact test. Joint assignment is the mean of the two distances to a common center. A method reaching the cap may not have converged. No labels for tuning.',
        runs=diagnostics,checks='All ten starts were retained. No cross-partition identical images; no repeated specimen index, trace permutations had no fixed points. Two implementation errors in transfer computation and one reference-shape assertion were fixed before any scoring. The model remained fixed. No external generalization test or physical data collection.')))
    snapshot=dict(schema_version=1,source='replay',question=packet['question'],remaining_measurements=0,evidence=evidence,actions=[],
        context={'study':protocol['design'],'instruction':'State the prespecified mean over six configurations. Summarize both conditions, matching, uncertainty and whether each directional hypothesis survived. Give numerical evidence that can contradict your preferred interpretation. Discuss what changed with unpairing and caveats of manufactured proxies. Distinguish what can be learned about scientific mechanisms. Do not retrieve, guess or cite a target paper or infer any outside results. No new experiments authorized; stop when all requested outcomes are graded. Keep findings concise; aim for 450 words.'})
    analysis=review=None
    for i in range(1,4):
        analysis=record(home,f'run-{i}-analysis','results_analyst',dict(snapshot=snapshot,previous_analysis=analysis,previous_review=review))
        review=record(home,f'run-{i}-review','results_analysis_reviewer',dict(snapshot=snapshot,analysis=analysis))
        print('analysis review',i,review['verdict'],flush=True)
        if review['verdict']=='accept':
            action=record(home,'run-decision','next_step_proposer',dict(snapshot=snapshot,analysis=analysis,analysis_review=review,revision=None,open_proposals=False))
            print(action['decision']['action'],flush=True)
            return
    print('Revision limit reached.')
if __name__=='__main__':
    analyze(Path(__file__).resolve().parent)
