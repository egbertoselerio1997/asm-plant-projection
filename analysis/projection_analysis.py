"""Reproduce the projection article from saved predictions and audit records."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from archive import ARCHIVE_DIR, ROOT, check_file, file_digest, read_manifest, restore_file

parser = argparse.ArgumentParser(description=__doc__)
inputs = parser.add_mutually_exclusive_group()
inputs.add_argument('--run', type=Path, help='A completed benchmark run to analyze.')
inputs.add_argument('--archive-dir', type=Path, default=ARCHIVE_DIR,
                    help='Local directory containing the original study archive.')
parser.add_argument('--output', type=Path, default=ROOT / 'generated' / 'analysis',
                    help='Directory for regenerated plots and numerical exports.')
args = parser.parse_args()
USING_ARCHIVE = args.run is None
if USING_ARCHIVE:
    try:
        MANIFEST = read_manifest(args.archive_dir.resolve())
    except FileNotFoundError as error:
        parser.error(str(error))
    RUN = args.archive_dir.resolve() / MANIFEST['run']
    FILES = MANIFEST['files']
else:
    RUN = args.run.resolve()
    if not (RUN / 'tables' / 'metrics.csv').is_file():
        parser.error(f'No metrics table in {RUN}. Provide a completed benchmark run.')
OUT = args.output.resolve()
if OUT.is_relative_to(args.archive_dir.resolve()) or OUT.is_relative_to(ROOT / 'expected') or OUT.is_relative_to(RUN):
    parser.error('Choose an output directory outside the input run and reference artifacts.')
OUT.mkdir(parents=True, exist_ok=True)
restored = TemporaryDirectory(prefix='projection-archive-') if USING_ARCHIVE else None

sys.path.insert(0, str(ROOT / 'src'))
from extended_icsor.definitions import COMPOSITE_MATRIX, INVARIANT_MATRIX
from extended_icsor.model_config import PLANT_PARAMETERS

NAMES = {'xgboost_regressor':'XGBoost','lightgbm_regressor':'LightGBM',
 'catboost_regressor':'CatBoost','adaboost_regressor':'AdaBoost',
 'random_forest_regressor':'Random Forest','extra_trees_regressor':'Extra Trees',
 'svr_regressor':'SVR','knn_regressor':'KNN','pls_regressor':'PLS',
 'multitask_lasso_regressor':'Lasso','multitask_elastic_net_regressor':'Elastic Net',
 'ann_deep_regressor':'MLP','tabnet_regressor':'TabNet'}
LOCS=['mixer',*[f'reactor_{i}' for i in range(1,6)],'overflow','underflow']
LL=['Mixer','R1','R2','R3','R4','R5','Effluent','Underflow']
COMP=['COD','TN','TP','TSS']
RAW,PROJ,INK='#d37c3f','#12847c','#233e50'
HASHES,CAPTIONS={},{}
SOURCES = {}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white',
 'legend.fontsize':8,'axes.labelsize':10})

def source(relative):
 if relative not in SOURCES:
  path = RUN / relative
  if USING_ARCHIVE and 'gzip_parts' in FILES[relative]:
   path = restore_file(RUN, relative, FILES[relative], Path(restored.name))
   digest = FILES[relative]['sha256']
  elif USING_ARCHIVE:
   digest = check_file(path, relative, FILES[relative])
  else:
   digest = file_digest(path)
  SOURCES[relative] = path
  HASHES[relative] = digest
 return SOURCES[relative]

def table(name):
 d=pd.read_csv(source(f'tables/{name}.csv'))
 return d[d.model.isin(NAMES)].copy() if 'model' in d else d

def export(d,name):
 if 'model' in d:assert set(d.model.unique())<=set(NAMES)
 d.to_csv(OUT/(name+'.csv'),index=False)

def save(fig,name,caption):
 filename='fig_'+name+'.png'
 fig.savefig(OUT/filename,dpi=260,bbox_inches='tight')
 plt.close(fig);CAPTIONS[filename]=caption
 print('Figure '+filename,flush=True)

def panel(ax,letter):
 ax.text(-.025,1.025,'('+letter+')',transform=ax.transAxes,fontweight='bold',va='bottom')

def summary_frame(d,group,columns):
 a=d.groupby(group)[columns].agg(['mean','std'])
 a.columns=['_'.join(x) for x in a.columns]
 return a.reset_index()

def quality(x,y):
 blocks=[y[:,i*20:(i+1)*20] for i in range(6)]
 blocks += [y[:,120:140]/(1-x[:,6,None]),y[:,140:160]/(x[:,5,None]+x[:,6,None])]
 return np.stack([b@COMPOSITE_MATRIX.T for b in blocks],axis=1)

metrics=table('metrics')
largest = int(metrics.loc[metrics.regime.eq('id'), 'sample_size'].max())
full = metrics.query("regime=='id' and sample_size==@largest")
assert len(NAMES)==13 and not metrics.duplicated(['regime','sample_size','fold','model','prediction']).any()
assert set(full.model)==set(NAMES)
export(metrics,'metrics_all');export(full,'metrics_full_folds')
summary=summary_frame(full,['model','prediction'],['nrmse','nmae','macro_r2'])
export(summary,'accuracy_summary')
order=summary.query("prediction=='projected'").sort_values('nrmse_mean').model.tolist()
colors={m:plt.get_cmap('tab20')(i) for i,m in enumerate(order)}
water=table('water_quality_errors')
export(water,'water_quality_metrics_all')
paired=[];composite_rows=[];ood=[];case_stats=[]
failure=table('failure_accounting');export(failure,'failure_accounting_all')
physics=table('physics');export(physics,'physics_all')
effects=table('projection_effects');export(effects,'projection_effects_all')

for m in order:
 for regime,folds in [('id',range(5)),('mild',[-1]),('severe',[-1])]:
  for fold in folds:
   with np.load(source(f'predictions/{regime}_{largest}_{fold}_{m}.npz')) as z:a={k:z[k] for k in z.files}
   mask=a['projection_accepted'].astype(bool);sc=a['training_scales'];n=int(mask.sum())
   assert n>0 and np.all(sc>0)
   for kind,keep in [('raw',np.ones(len(mask),bool)),('projected',mask)]:
    err=(a[kind][keep]-a['targets'][keep])/sc
    nr=float(np.sqrt(np.mean(err**2)))
    row=metrics.query('regime==@regime and sample_size==@largest and fold==@fold and model==@m and prediction==@kind').iloc[0]
    assert np.isclose(nr,row.nrmse,rtol=1e-8) and int(keep.sum())==row.scored_rows
   mse0=np.mean(((a['raw'][mask]-a['targets'][mask])/sc)**2,axis=1)
   mse1=np.mean(((a['projected'][mask]-a['targets'][mask])/sc)**2,axis=1)
   nr0=float(np.sqrt(mse0.mean()));nr1=float(np.sqrt(mse1.mean()))
   delta=nr1-nr0;gain=100*(nr0-nr1)/nr0
   p=dict(model=m,regime=regime,fold=fold,eligible=len(mask),returned=n,
          raw_paired_nrmse=nr0,projected_nrmse=nr1,delta_nrmse=delta,
          relative_reduction_percent=gain,improved_cases=int(np.sum(mse1<mse0)),
          worsened_cases=int(np.sum(mse1>mse0)))
   paired.append(p)
   recorded=effects.query('regime==@regime and sample_size==@largest and fold==@fold and model==@m').iloc[0]
   assert np.isclose(delta,recorded.delta_nrmse,rtol=1e-7,atol=1e-9)
   if regime=='id':
    x=a['inputs'][mask];t=quality(x,a['targets'][mask]);raw=quality(x,a['raw'][mask]);proj=quality(x,a['projected'][mask])
    w=water.query("regime=='id' and sample_size==@largest and model==@m and fold==@fold and prediction=='raw'")
    scales=w.pivot(index='location',columns='component',values='training_SD').reindex(index=LOCS,columns=COMP).to_numpy()
    r0=np.sqrt(np.mean(((raw-t)/scales)**2,axis=0));r1=np.sqrt(np.mean(((proj-t)/scales)**2,axis=0))
    for i,l in enumerate(LOCS):
     for j,c in enumerate(COMP):
      composite_rows.append(dict(model=m,fold=fold,location=l,component=c,paired_rows=n,
       raw_nrmse=r0[i,j],projected_nrmse=r1[i,j],change_percent=100*(r1[i,j]-r0[i,j])/r0[i,j]))
   else:
    rng=np.random.default_rng(42)
    indices=rng.integers(0,n,size=(500,n))
    b0=np.sqrt(mse0[indices].mean(axis=1));b1=np.sqrt(mse1[indices].mean(axis=1));bd=b1-b0
    ood.append({**p,'raw_lo':float(np.quantile(b0,.025)),'raw_hi':float(np.quantile(b0,.975)),
     'projected_lo':float(np.quantile(b1,.025)),'projected_hi':float(np.quantile(b1,.975)),
     'delta_lo':float(np.quantile(bd,.025)),'delta_hi':float(np.quantile(bd,.975))})
 print('Verified predictions '+NAMES[m],flush=True)

paired=pd.DataFrame(paired);cp=pd.DataFrame(composite_rows);ood=pd.DataFrame(ood)
export(paired,'paired_effects_full');export(cp,'composite_paired_folds');export(ood,'extrapolation_paired')
ps=summary_frame(paired.query("regime=='id'"),['model'],['raw_paired_nrmse','projected_nrmse','delta_nrmse','relative_reduction_percent'])
cs=summary_frame(cp,['model','location','component'],['raw_nrmse','projected_nrmse','change_percent'])
export(ps,'paired_effects_summary');export(cs,'composite_paired_summary')

# Independent physical records, streamed to avoid loading irrelevant small fits.
audit_cols=['regime','sample_size','fold','model','prediction','mass_conservation_violation_max',
 'mass_external_invariant_max','network_inequality_violation_max','nonnegativity_violation_max']
chunks=[]
for d in pd.read_csv(source('tables/physical_case_audits.csv'),usecols=audit_cols,chunksize=100000):
 d=d[d.model.isin(NAMES)&d.sample_size.eq(largest)].copy()
 if d.empty:continue
 d['mass_exception']=d.mass_conservation_violation_max.gt(1e-6).astype(int)
 d['inequality_exception']=d.network_inequality_violation_max.gt(1e-8).astype(int)
 d['nonnegative_exception']=d.nonnegativity_violation_max.gt(1e-10).astype(int)
 d['external_exception']=d.mass_external_invariant_max.gt(1e-6).astype(int)
 d['any_exception']=d[['mass_exception','inequality_exception','nonnegative_exception']].max(axis=1)
 chunks.append(d.groupby(['regime','model','fold','prediction']).agg(
  scored=('mass_exception','size'),mass_exceptions=('mass_exception','sum'),
  inequality_exceptions=('inequality_exception','sum'),nonnegative_exceptions=('nonnegative_exception','sum'),
  external_exceptions=('external_exception','sum'),any_exceptions=('any_exception','sum'),
  max_mass=('mass_conservation_violation_max','max'),max_external=('mass_external_invariant_max','max')).reset_index())
audit=pd.concat(chunks,ignore_index=True)
aggregations={c:('max' if c.startswith('max_') else 'sum') for c in audit.columns if c not in ['regime','model','fold','prediction']}
audit=audit.groupby(['regime','model','fold','prediction'],as_index=False).agg(aggregations)
export(audit,'physical_audit_fold_counts')
audit_total=audit.groupby(['regime','model','prediction'],as_index=False).agg(aggregations)
export(audit_total,'physical_audit_totals')

# Full-pool accuracy and paired response to projection.
fig,axes=plt.subplots(1,2,figsize=(13,6.9),layout='constrained')
y=np.arange(13)
for kind,offset,color in [('raw',-.12,RAW),('projected',.12,PROJ)]:
 d=summary.query('prediction==@kind').set_index('model').reindex(order)
 axes[0].errorbar(d.nrmse_mean,y+offset,xerr=d.nrmse_std,fmt='o',ms=5,capsize=3,color=color,label=kind.capitalize())
d=ps.set_index('model').reindex(order)
for i,m in enumerate(order):
 v=paired.query("regime=='id' and model==@m").relative_reduction_percent
 axes[1].scatter(v,np.full(len(v),i),color=colors[m],s=16,alpha=.6)
 axes[1].errorbar(d.loc[m,'relative_reduction_percent_mean'],i,xerr=d.loc[m,'relative_reduction_percent_std'],fmt='D',ms=5,capsize=3,color=INK)
for ax in axes:ax.set(yticks=y,yticklabels=[NAMES[m] for m in order]);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
axes[0].set_xlabel('Complete-response nRMSE');axes[0].legend(loc='lower right')
axes[1].set_xlabel('Paired nRMSE reduction (%)');axes[1].axvline(0,color=INK,lw=1,ls='--')
panel(axes[0],'a');panel(axes[1],'b')
save(fig,'accuracy','(a) Raw and projected complete-response nRMSE at the largest accepted sample total. Points and bars show fold means and sample standard deviations. (b) Percentage nRMSE reduction on exactly the same evaluated states. Small points show all five folds; diamonds and bars show their mean and sample standard deviation. Positive reductions indicate improvement. Learners are ordered by projected mean nRMSE.')

fig,axes=plt.subplots(1,3,figsize=(16,7.0),layout='constrained',sharey=True)
for ax,col,lab in zip(axes,['mass_exceptions','inequality_exceptions','nonnegative_exceptions'],['Conservation violations (%)','Separator/inventory violations (%)','Nonnegativity violations (%)']):
 for kind,offset,color in [('raw',-.13,RAW),('projected',.13,PROJ)]:
  d=audit.query("regime=='id' and prediction==@kind").copy();d['rate']=100*d[col]/d.scored
  z=d.groupby('model').rate.agg(['mean','std']).reindex(order)
  ax.errorbar(z['mean'],y+offset,xerr=z['std'],fmt='o',ms=4,capsize=2,color=color,label=kind.capitalize())
 ax.set(xlabel=lab,xlim=(-3,106),yticks=y,yticklabels=[NAMES[m] for m in order]);ax.grid(axis='x',alpha=.15)
axes[0].invert_yaxis();axes[0].legend(loc='lower left')
for i,ax in enumerate(axes):panel(ax,chr(97+i))
save(fig,'physical_compliance','Independent physical audit rates for the largest five-fold evaluation. Means and sample standard deviations are calculated from foldwise rates. Conservation combines imposed balance residuals and an independently scaled external invariant balance, with threshold 1e-6. Inequality and nonnegativity thresholds are 1e-8 and 1e-10. Projected rates condition on solver acceptance; external conservation exceptions are reported separately.')

fig,ax=plt.subplots(figsize=(9,6.5),layout='constrained')
e=effects.query("regime=='id' and sample_size==@largest")
for m in order:
 x=e[e.model.eq(m)].displacement_mean_standardized_l2;z=paired.query("regime=='id' and model==@m").delta_nrmse
 ax.errorbar(x.mean(),z.mean(),xerr=x.std(),yerr=z.std(),fmt='o',capsize=3,ms=6,color=colors[m],label=NAMES[m])
ax.axhline(0,color=INK,lw=1,ls='--');ax.set(xlabel='Mean standardized projection displacement',ylabel='Paired projected minus raw nRMSE')
ax.legend(loc='center left',bbox_to_anchor=(1,.5));ax.grid(alpha=.17)
save(fig,'projection_displacement','Mean standardized Euclidean displacement and paired change in complete-response nRMSE. Both coordinates are summarized over five folds, with sample standard deviations on both axes. Negative vertical values indicate improved accuracy. A larger projection displacement describes a larger response change and does not by itself establish a larger accuracy benefit.')

fig,axes=plt.subplots(1,2,figsize=(14.5,8.4),layout='constrained')
for ax,locs,cols in [(axes[0],['overflow'],COMP),(axes[1],LOCS,['all'])]:
 if len(locs)==1:
  d=cs.query("location=='overflow'");vals=d.pivot(index='model',columns='component',values='change_percent_mean').reindex(index=order,columns=COMP).to_numpy();sd=d.pivot(index='model',columns='component',values='change_percent_std').reindex(index=order,columns=COMP).to_numpy();labels=COMP
 else:
  # Equal-weight mean over the four composite percentage changes within each fold.
  d=cp.groupby(['model','fold','location']).change_percent.mean().reset_index()
  z=d.groupby(['model','location']).change_percent.agg(['mean','std']).reset_index()
  vals=z.pivot(index='model',columns='location',values='mean').reindex(index=order,columns=LOCS).to_numpy();sd=z.pivot(index='model',columns='location',values='std').reindex(index=order,columns=LOCS).to_numpy();labels=LL
 limit=max(1,float(np.nanmax(np.abs(vals))))
 im=ax.imshow(vals,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto')
 for i in range(13):
  for j in range(len(labels)):
   ax.text(j,i,f'{vals[i,j]:+.1f}\n$\\pm${sd[i,j]:.1f}',ha='center',va='center',fontsize=7.7 if len(labels)==4 else 6.7,color='white' if abs(vals[i,j])>.68*limit else INK)
 ax.set(xticks=range(len(labels)),xticklabels=labels,yticks=y,yticklabels=[NAMES[m] for m in order]);ax.tick_params(axis='x',labelrotation=35 if len(labels)>4 else 0)
 fig.colorbar(im,ax=ax,shrink=.75,label='Paired nRMSE change (%)')
panel(axes[0],'a');panel(axes[1],'b')
save(fig,'composite_effect','Paired effects of projection on engineering composites. (a) Effluent COD, TN, TP and TSS. (b) Equal-weight average of the four composite percentage changes at each treatment location, calculated within each fold before summarizing. Every cell shows mean and sample standard deviation over five folds. Negative changes indicate improved composite nRMSE. Each composite uses its own location-specific training standard deviation, and both sides of each comparison use the same evaluated states. Color scales differ between panels.')

# Learning behavior for all thirteen learners, without a single-learner emphasis.
curves=metrics.query("regime=='id'")
export(summary_frame(curves,['model','prediction','sample_size'],['nrmse']),'learning_curve_summary')
areas=[]
for (m,f,k),d in curves.groupby(['model','fold','prediction']):
 d=d.sort_values('sample_size');assert len(d)==11
 areas.append(dict(model=m,fold=f,prediction=k,area=float(np.trapezoid(d.nrmse,d.sample_size)/(d.sample_size.max()-d.sample_size.min()))))
areas=pd.DataFrame(areas);export(areas,'learning_areas_folds')
fig,axes=plt.subplots(1,2,figsize=(15,7.1),layout='constrained')
for m in order:
 d=curves.query("model==@m and prediction=='projected'").groupby('sample_size').nrmse.agg(['mean','min','max'])
 axes[0].plot(d.index,d['mean'],color=colors[m],marker='o',ms=2.5,lw=1.3,label=NAMES[m])
 axes[0].fill_between(d.index,d['min'],d['max'],alpha=.07,color=colors[m])
axes[0].set(xlabel='Accepted sample total',ylabel='Projected nRMSE',yscale='log');axes[0].legend(ncol=2,fontsize=7);axes[0].grid(alpha=.15)
for kind,offset,color in [('raw',-.13,RAW),('projected',.13,PROJ)]:
 d=areas.query('prediction==@kind').groupby('model').area.agg(['mean','std']).reindex(order)
 axes[1].errorbar(d['mean'],y+offset,xerr=d['std'],fmt='o',ms=4,capsize=3,color=color,label=kind.capitalize())
axes[1].set(yticks=y,yticklabels=[NAMES[m] for m in order],xlabel='Normalized area under nRMSE learning curve');axes[1].invert_yaxis();axes[1].grid(axis='x',alpha=.15);axes[1].legend()
for i,ax in enumerate(axes):panel(ax,chr(97+i))
save(fig,'learning_curves','Data availability and projection. (a) Projected learning curves for all thirteen learners. Lines show fold means and shading spans the minimum and maximum over five folds. The logarithmic vertical scale accommodates unstable small-subset errors. (b) Trapezoidal areas normalized by the sample-total span, with fold means and sample standard deviations. Training and projection scales are refitted within each training subset; sample totals are not per-fold training counts.')

fig,axes=plt.subplots(1,2,figsize=(14.0,7.0),layout='constrained',sharey=True)
for i,(ax,regime) in enumerate(zip(axes,['mild','severe'])):
 d=ood[ood.regime.eq(regime)].set_index('model').reindex(order)
 for kind,off,color in [('raw',-.13,RAW),('projected',.13,PROJ)]:
  val=d.raw_paired_nrmse if kind=='raw' else d.projected_nrmse
  ax.errorbar(val,y+off,xerr=np.maximum(0,np.vstack([val-d[kind+'_lo'],d[kind+'_hi']-val])),fmt='o',ms=4,capsize=2,color=color,label=kind.capitalize())
 ax.set(xlabel=regime.capitalize()+' excursion nRMSE',yticks=y,yticklabels=[NAMES[m] for m in order]);ax.grid(axis='x',alpha=.15);panel(ax,chr(97+i))
axes[0].invert_yaxis();axes[0].legend()
excursion_counts = ood.groupby('regime').eligible.first()
save(fig,'extrapolation',f'Raw and projected accuracy outside the sampled input intervals. Each pair uses the same evaluated cases, from {excursion_counts["mild"]} mild and {excursion_counts["severe"]} severe accepted reference states before learner-specific projection rejection. Intervals are 2.5th and 97.5th percentiles from 500 paired case-bootstrap resamples with seed 42. Model coefficients and full-pool training scales remain fixed. Intervals describe evaluation-case variability and do not include retraining uncertainty.')

timing=table('timing');export(timing,'timing_all')
tf=timing.query("regime=='id' and sample_size==@largest")
fit=tf.drop_duplicates(['model','fold']).groupby('model').fit_seconds.agg(['mean','std']).reindex(order)
lat=tf.groupby(['model','prediction']).median_ms_per_sample.agg(['mean','std'])
export(summary_frame(tf,['model','prediction'],['fit_seconds','common_context_seconds','median_ms_per_sample']),'timing_summary')
fig,axes=plt.subplots(1,2,figsize=(14.5,7.0),layout='constrained')
axes[0].errorbar(fit['mean'],y,xerr=fit['std'],fmt='o',color=INK,capsize=3,ms=5)
for kind,off,color in [('raw',-.20,RAW),('projection',0,'#7468a0'),('end_to_end',.20,PROJ)]:
 d=lat.xs(kind,level='prediction').reindex(order)
 axes[1].errorbar(d['mean'],y+off,xerr=d['std'],fmt='o',color=color,capsize=2,ms=4,label=kind.replace('_',' ').capitalize())
for ax in axes:ax.set(xscale='log',yticks=y,yticklabels=[NAMES[m] for m in order]);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
axes[0].set_xlabel('Recorded learner fit time (s)');axes[1].set_xlabel('Median latency per state (ms)');axes[1].legend()
for i,ax in enumerate(axes):panel(ax,chr(97+i))
save(fig,'computational_cost','Recorded computational cost at the largest sample total. (a) Learner fit time excludes the shared projection context. (b) Raw inference, separately timed projection and complete prediction use five warmups and thirty repetitions of 512-state batches. Points and bars show means and sample standard deviations of the five fold medians. Component paths and complete evaluations are measured independently and their medians need not add.')

# Supplementary raw/projected composite magnitudes for every learner and location.
for ci,c in enumerate(COMP):
 fig,axes=plt.subplots(1,2,figsize=(14,8.2),layout='constrained',sharey=True)
 for ax,kind in zip(axes,['raw','projected']):
  z=cs[cs.component.eq(c)];field=kind+'_nrmse_mean';sfield=kind+'_nrmse_std'
  vals=z.pivot(index='model',columns='location',values=field).reindex(index=order,columns=LOCS).to_numpy();sd=z.pivot(index='model',columns='location',values=sfield).reindex(index=order,columns=LOCS).to_numpy()
  vmax=float(cs[cs.component.eq(c)][['raw_nrmse_mean','projected_nrmse_mean']].to_numpy().max())
  im=ax.imshow(vals,cmap='YlGnBu',vmin=0,vmax=vmax,aspect='auto')
  for i in range(13):
   for j in range(8):ax.text(j,i,f'{vals[i,j]:.2f}\n$\\pm${sd[i,j]:.2f}',ha='center',va='center',fontsize=6.5,color='white' if vals[i,j]>.65*vmax else INK)
  ax.set(xticks=range(8),xticklabels=LL,yticks=y,yticklabels=[NAMES[m] for m in order]);ax.tick_params(axis='x',labelrotation=35)
  fig.colorbar(im,ax=ax,shrink=.7,label=kind.capitalize()+' '+c+' nRMSE')
 for i,ax in enumerate(axes):panel(ax,chr(97+i))
 save(fig,'supp_'+c.lower(),c+' composite nRMSE before and after projection on paired evaluated rows. Each cell reports a mean and sample standard deviation across five folds. Panels share their color scale. Location-specific composite training standard deviations define normalization.')

strata=table('ood_stratum_metrics');export(strata,'extrapolation_strata')
parameters={}
for m in NAMES:
 p=json.loads(source(f'tables/parameters_full_id_{m}.json').read_text(encoding='utf-8'))
 parameters[m]={k:p[k] for k in ['selection_mode','selection_performed','parameter_source','effective_parameters','scaling_policy']}
(OUT/'learner_parameters.json').write_text(json.dumps(parameters,indent=2),encoding='utf-8')
archived_config=json.loads(source('configuration.json').read_text(encoding='utf-8'))
archived_manifest=json.loads(source('manifest.json').read_text(encoding='utf-8'))
model_config={k:PLANT_PARAMETERS[k] for k in ['clarifier','learner','mechanistic_generation'] if k in PLANT_PARAMETERS}
model_config['learner']={**model_config['learner'],**archived_config['learner']}
model_config['archive_status']={k:archived_manifest.get(k) for k in ['status','scientifically_eligible','scientific_eligibility_reasons','projection_failures']}
model_config['dependencies']=archived_manifest['dependencies']
(OUT/'physical_configuration.json').write_text(json.dumps(model_config,indent=2),encoding='utf-8')
np.savetxt(OUT/'invariant_matrix.csv',INVARIANT_MATRIX,delimiter=',',fmt='%.17g')
np.savetxt(OUT/'composite_matrix.csv',COMPOSITE_MATRIX,delimiter=',',fmt='%.17g')
findings={'models':NAMES,'order':order,'invariant_rank':int(INVARIANT_MATRIX.shape[0]),'archive_status':model_config['archive_status'],
 'accuracy':summary.to_dict('records'),'paired':ps.to_dict('records'),
 'effluent':cs[cs.location.eq('overflow')].to_dict('records'),
 'audit':audit_total.to_dict('records'),
 'failures_full':failure.query('sample_size==@largest').groupby(['regime','model'])[['scored_candidates','projected_accepted','projection_failed']].sum().reset_index().to_dict('records'),
 'ood':ood.to_dict('records'),'learning_areas':summary_frame(areas,['model','prediction'],['area']).to_dict('records'),
 'timing':summary_frame(tf,['model','prediction'],['fit_seconds','common_context_seconds','median_ms_per_sample']).to_dict('records')}
(OUT/'findings.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
manifest={'run':RUN.name,'included_models':NAMES,'excluded_model':'extended_icsor',
 'source_sha256':HASHES,'captions':CAPTIONS,'bootstrap':{'resamples':500,'seed':42,'unit':'paired evaluation plant state','paired':True},
 'analysis':'Archived predictions only; no learner is refitted and no original result is modified.'}
if USING_ARCHIVE:
 assert set(HASHES) == set(MANIFEST['analysis_inputs'])
 restored.cleanup()
(OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Complete: 13 learners, original predictions verified, independent physical audits exported.',flush=True)
