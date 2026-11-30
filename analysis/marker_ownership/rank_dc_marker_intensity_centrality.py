"""Exploratory intensity/centrality ranking for DC-SIGN and CD11c.

Rank unique motif I-IV unidentified cells. Scores select review examples;
they neither change spillover classifications nor assign a cell identity.
"""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from analysis._paths import REPO_ROOT as _REPO_ROOT

from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.marker_ownership import find_central_marker_examples as central

base=central.base
KEY=base.study.KEY
MARKERS=['DC-SIGN','CD11c']
OUT=base.OUT/'dc_marker_intensity_centrality'


def measure_fov(frame):
    fov=frame.iloc[0].fov;results=[]
    with ZipFile(base.study.DATA/'raw_data'/f'{fov}.zip') as archive:
        mask=base.imaging.read_image(archive,'TIFs/segmentation_labels.tiff')
        for marker,g in frame.groupby('marker'):
            image=base.imaging.read_image(archive,f'TIFs/{marker}.tif')
            assert image.shape==mask.shape
            positive=image[image>0]
            limit=max(float(np.quantile(positive,.995)),1.) if len(positive) else 1.
            for r in g.to_dict('records'):
                y,x=np.where(mask==r['cell_id'])
                if not len(y):
                    results.append({**r,'measurement_failure':'missing_mask'});continue
                sl=(slice(max(0,y.min()-3),min(mask.shape[0],y.max()+4)),slice(max(0,x.min()-3),min(mask.shape[1],x.max()+4)))
                own=mask[sl]==r['cell_id'];values=image[sl]
                measured=central.localization(values,own,float(r['pixel_positive_threshold']))
                raw_mean=float(values[own].mean())
                if not np.isclose(raw_mean,r['whole_mean'],rtol=1e-8,atol=1e-10):raise ValueError(f'Original whole-mask mean mismatch: {fov}, {r["cell_id"]}, {marker}')
                measured['fov_positive_pixel_q995']=limit
                measured['excess_mean']=measured['excess_signal_sum']/measured['mask_pixels']
                measured['normalized_excess_mean']=measured['excess_mean']/limit
                results.append({**r,**measured})
    return results


def rank(measured):
    d=measured.copy()
    d['marker_centrality_score']=1/(1+d.relative_signal_radius)
    # No signal has undefined centrality; keep it missing, not a centrality zero.
    d['rankable_signal']=np.isfinite(d.relative_signal_radius)&d.excess_signal_sum.gt(0)
    for marker in MARKERS:
        ix=d.marker.eq(marker)&d.rankable_signal
        d.loc[ix,'intensity_percentile']=d.loc[ix,'normalized_excess_mean'].rank(method='average',pct=True)
        d.loc[ix,'centrality_percentile']=d.loc[ix,'marker_centrality_score'].rank(method='average',pct=True)
        d.loc[ix,'intensity_rank']=d.loc[ix,'normalized_excess_mean'].rank(method='min',ascending=False)
        d.loc[ix,'centrality_rank']=d.loc[ix,'marker_centrality_score'].rank(method='min',ascending=False)
    d['combined_score']=np.sqrt(d.intensity_percentile*d.centrality_percentile)
    d['marker_rank']=d.groupby('marker').combined_score.rank(method='min',ascending=False)
    winners=d.sort_values(KEY+['combined_score','normalized_excess_mean','marker'],
        ascending=[True]*len(KEY)+[False,False,True],na_position='last').drop_duplicates(KEY)
    columns=KEY+['motif','candidate_kind','marker','combined_score','whole_mean','erode2_mean','normalized_excess_mean',
                 'relative_signal_radius','marker_centrality_score','intensity_percentile','centrality_percentile',
                 'interior_positive_pixels','central_signal_present','ownership_risk_q95']
    cells=winners[columns].rename(columns={'marker':'winning_marker','combined_score':'max_combined_score',
                                         'ownership_risk_q95':'winning_marker_risk_q95'})
    geom=pd.read_csv(base.OUT/'cell_geometry.csv.gz',usecols=KEY+['geometry_valid','bright_dna_components','edge_clipped','centroid_error_px'])
    cells=cells.merge(geom,on=KEY,validate='one_to_one')
    warnings=d.groupby(KEY).ownership_risk_q95.agg(lambda s:s.eq(1).any()).reset_index(name='any_dc_marker_risk_q95')
    cells=cells.merge(warnings,on=KEY,validate='one_to_one')
    cells['winning_risk_assessed']=cells.winning_marker_risk_q95.notna()
    cells['display_eligible']=cells.geometry_valid&cells.bright_dna_components.eq(1)&cells.central_signal_present&~cells.any_dc_marker_risk_q95
    # Quality/risk flags are explicit columns; they do not silently alter scores.
    cells=cells.sort_values(['max_combined_score','normalized_excess_mean']+KEY,ascending=[False,False]+[True]*len(KEY),na_position='last')
    cells['overall_rank']=np.where(cells.max_combined_score.notna(),np.arange(1,len(cells)+1),np.nan)
    cells['motif_rank']=cells.groupby('motif').cumcount()+1
    cells.loc[cells.max_combined_score.isna(),['winning_marker','motif_rank']]=[None,np.nan]
    d=d.merge(geom,on=KEY,validate='many_to_one')
    return d,cells


def plot_scores(markers):
    fig,axes=plt.subplots(1,2,figsize=(12,5.2));colors={'I':'#279e68','II':'#78af36','III':'#d3403c','IV':'#a5428f'}
    for ax,marker in zip(axes,MARKERS):
        g=markers[markers.marker.eq(marker)&markers.rankable_signal]
        for motif,color in colors.items():
            h=g[g.motif.eq(motif)]
            good=h.geometry_valid&h.bright_dna_components.eq(1)
            ax.scatter(h.loc[good,'intensity_percentile'],h.loc[good,'centrality_percentile'],s=30,color=color,label=f'Motif {motif}',alpha=.8)
            ax.scatter(h.loc[~good,'intensity_percentile'],h.loc[~good,'centrality_percentile'],s=30,facecolors='none',edgecolors=color,linewidths=1.2)
        for r in g.nlargest(3,'combined_score').itertuples():
            ax.annotate(f'{r.fov}:{r.cell_id}',(r.intensity_percentile,r.centrality_percentile),xytext=(4,5),textcoords='offset points',fontsize=7)
        ax.set(xlabel='Intensity percentile (FOV-normalized excess mean)',ylabel='Centrality percentile',title=f'{marker}: {len(g)} cells with measurable signal',xlim=(0,1.08),ylim=(0,1.08))
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    axes[0].legend(fontsize=8,loc='lower left')
    fig.suptitle('Intensity and central localization of DC-associated markers',fontsize=13)
    fig.text(.02,.034,'Filled: valid geometry and one bright DNA component. Hollow: geometry/nuclear screen not passed. Percentiles are marker-specific.',fontsize=8)
    fig.text(.02,.009,'All unique motif I–IV unidentified cells. These exploratory ranks select review examples; they do not establish absence of spillover.',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.95])
    for ext in ['png','pdf']:fig.savefig(OUT/f'intensity_centrality.{ext}',dpi=200,facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-new-fovs',type=int,default=10,help='Checkpoint a bounded batch; rerun until all FOVs are measured.')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cache=OUT/'measurements_by_fov';cache.mkdir(exist_ok=True)
    members=pd.read_csv(base.OUT/'motif_membership.csv')
    assert len(members)==167 and not members.duplicated(KEY).any()
    cols=KEY+['marker','role','pixel_positive_threshold','whole_mean','erode2_mean','donor_cell_id','donor_annotation',
              'ownership_risk_q95','donor_mean','interface_log2_asymmetry','selective_interface_log2_loss']
    d=pd.read_csv(base.OUT/'per_cell_per_marker.csv.gz',usecols=cols,low_memory=False)
    d=d[d.role.eq('candidate')&d.marker.isin(MARKERS)].merge(members,on=KEY,validate='many_to_one')
    assert len(d)==334 and not d.duplicated(KEY+['marker']).any()
    rows=[];pending=[]
    algorithm=hashlib.sha256((inspect.getsource(measure_fov)+inspect.getsource(central.localization)).encode()).hexdigest()
    for fov,g in d.groupby('fov'):
        digest=hashlib.sha256(g.to_csv(index=False).encode()).hexdigest()
        path=cache/f'{fov}.csv';meta=cache/f'{fov}.json'
        valid=path.exists() and meta.exists() and json.loads(meta.read_text())=={'input_sha256':digest,'algorithm_sha256':algorithm}
        if valid:
            stored=pd.read_csv(path)
            assert len(stored)==len(g)
            rows.extend(stored.to_dict('records'))
        else:pending.append((fov,g,digest))
    print(f'Loaded {len(rows)}/334 checkpointed measurements; {len(pending)} FOVs remain.',flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(measure_fov,g):(fov,digest) for fov,g,digest in pending[:args.max_new_fovs]}
        for job in as_completed(jobs):
            result=job.result();fov,digest=jobs[job]
            pd.DataFrame(result).to_csv(cache/f'{fov}.csv',index=False)
            (cache/f'{fov}.json').write_text(json.dumps({'input_sha256':digest,'algorithm_sha256':algorithm}))
            rows.extend(result);print(f'{fov} measured ({len(rows)}/334 cell-marker pairs)',flush=True)
    if len(rows)!=334:
        print('Batch checkpointed; rerun this script to complete the remaining FOVs.',flush=True)
        return
    measured=pd.DataFrame(rows);markers,cells=rank(measured)
    markers.to_csv(OUT/'per_marker_ranking.csv',index=False);cells.to_csv(OUT/'all_cells_ranking.csv',index=False)
    dc=cells[cells.motif.isin(['III','IV'])].copy()
    dc['dc_motifs_rank']=np.where(dc.max_combined_score.notna(),np.arange(1,len(dc)+1),np.nan)
    dc.to_csv(OUT/'dc_motifs_ranking.csv',index=False)
    best=cells[cells.display_eligible].groupby('motif',sort=True).head(2).sort_values(['motif','overall_rank'])
    best.to_csv(OUT/'top_display_candidates_per_motif.csv',index=False)
    markers.sort_values('combined_score',ascending=False,na_position='last').groupby(['motif','marker'],sort=True).head(3).sort_values(['motif','marker','marker_rank']).to_csv(OUT/'top_per_marker_per_motif.csv',index=False)
    plot_scores(markers)
    summary=markers.groupby(['motif','marker']).agg(cells=('cell_id','size'),raw_signal=('whole_mean',lambda s:s.gt(0).sum()),
        measurable_centrality=('rankable_signal','sum'),central_detection=('central_signal_present','sum')).reset_index()
    summary.to_csv(OUT/'coverage.csv',index=False)
    (OUT/'provenance.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),population=167,markers=MARKERS,
        scope='All unique motif I-IV unidentified cells; separate III-IV ranking also provided. No duplicated motif occurrences.',
        images='Original FOV ZIP archives; TIFs/segmentation_labels.tiff and the two original marker TIFFs.',
        intensity='Mean max(raw pixel - existing FOV background threshold, 0) within the whole mask, divided by the positive-pixel 99.5th percentile of that FOV/marker.',
        centrality='1/(1 + positive-excess-weighted mean radius / uniform-mask RMS radius). No positive excess signal gives undefined centrality.',
        combined='Geometric mean of marker-specific intensity and centrality percentile ranks, among cells with measurable signal; cell score is max across the two markers.',
        quality='All cells retained and scores unaffected by risk/quality flags. Display eligibility additionally requires existing valid geometry, one bright DNA component, >=3 above-background interior pixels for the winning marker and no existing q95 flag in either of these two markers.',
        interpretation='Exploratory illustration ranking, not an independent spillover test or a DC identity classifier. Normalization and percentile weighting are analysis choices, not literature-validated decision rules.'),indent=2))
    text='DC-SIGN / CD11c review ranking\n\n'
    text+='Intensity and centrality are reported separately. The combined marker score is the geometric mean of their percentile ranks; the cell score is the maximum across the two markers. No other marker is required to be positive.\n\n'
    text+='Intensity uses background-subtracted whole-mask signal normalized to the same-FOV/channel positive-pixel 99.5th percentile. Centrality uses the earlier signal-weighted normalized radius. Scores and risk flags are separate; missing signal has no centrality estimate.\n\n'
    text+='The top display candidates are a deliberately favorable review subset. These rankings do not change the existing spillover classifications and do not demonstrate absence of spillover.\n\n'
    text+=best[['motif','fov','cell_id','winning_marker','max_combined_score','whole_mean','relative_signal_radius']].to_string(index=False)+'\n'
    (OUT/'README.txt').write_text(text)
    print(text,flush=True)


if __name__=='__main__':main()
