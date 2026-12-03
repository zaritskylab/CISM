"""Protein-expression dot plots of existing unidentified-cell clusters.

Default: restore the original notebook plot. Explicit standard/minmax options
use later recomputed runs, whose IDs differ from the original notebook.
Uses saved KMeans centroids and assignments; does not refit or renumber clusters.
The display applies the same per-marker scaling across rows as the cell-type
dot plot. Scaling is independently fitted within each displayed cluster matrix.
"""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from analysis._paths import ANALYSIS_DIR, REPO_ROOT as _REPO_ROOT, require_path

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=_REPO_ROOT
OUTPUTS=ANALYSIS_DIR/'outputs'
OUT=OUTPUTS/'unidentified_cluster_protein_dotplot'
KEY=['patient number','fov','cell_id']
CHANNEL_GROUPS=[(['CD31','MECA-79'],'#00a64a'),(['CD11c','HLA-DR-DP-DQ'],'#db2729'),(['dsDNA'],'#315fc4')]


def create(scaling):
    source=OUTPUTS/('unidentified_neighbor_enrichment_minmax' if scaling=='minmax' else 'unidentified_neighbor_enrichment')
    centroid_path=source/('cluster_centroids_minmax.csv' if scaling=='minmax' else 'cluster_centroids_standardized.csv')
    assignment_path=source/'cell_cluster_assignments.csv'
    require_path(source, f'Unidentified-cell clustering run ({scaling} scaling)',
                 'Produced by analysis/marker_ownership/unidentified_neighbor_enrichment.py.')
    metadata=json.loads((source/'run_metadata.json').read_text())
    features=metadata['features']
    centroids=pd.read_csv(centroid_path,index_col='cluster_15').sort_index()
    assignments=pd.read_csv(assignment_path)
    assert not assignments.duplicated(KEY).any()
    assert set(assignments.Group)<= {'NN','NP'}
    assert len(assignments)==metadata['unidentified_cells']==47198
    assert list(centroids.columns)==features and centroids.shape==(15,36)
    assert centroids.index.tolist()==list(range(15))
    assert set(assignments.cluster_15)==set(centroids.index)
    assert np.isfinite(centroids.to_numpy()).all()
    counts=assignments.groupby('cluster_15').size().reindex(centroids.index)
    span=centroids.max()-centroids.min()
    constant=span.le(1e-12+centroids.abs().max()*1e-12)
    values=(centroids-centroids.min())/span.where(~constant,1.)
    values.loc[:,constant]=0.
    assert np.isfinite(values.to_numpy()).all()
    assert values.to_numpy().min()>=0 and values.to_numpy().max()<=1
    for marker in features:
        if not constant[marker]:
            assert np.isclose(values[marker].min(),0) and np.isclose(values[marker].max(),1)
    out=OUT/scaling;out.mkdir(parents=True,exist_ok=True)
    centroids.to_csv(out/'source_cluster_centroids.csv')
    values.to_csv(out/'display_scaled_cluster_centroids.csv')
    counts.rename('cells').to_csv(out/'cluster_sizes.csv')
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(15.5,11.8));ax=fig.add_axes([.16,.345,.725,.595])
    xx=np.arange(len(features))
    for row in centroids.index:
        v=values.loc[row].to_numpy()
        ax.scatter(xx,np.full(len(features),row),s=v*200,c=v,cmap='RdYlBu_r',vmin=0,vmax=1,
                   alpha=.7,edgecolors='black',linewidths=.5,zorder=3)
    ax.set_xlim(-1.75,len(features)+.75);ax.set_ylim(-.7,len(centroids)-.3)
    ax.set_xticks(xx,features,rotation=60,ha='right',rotation_mode='anchor',fontsize=14)
    ax.set_yticks(centroids.index,[f'Cluster {i}' for i in centroids.index],fontsize=15)
    ax.tick_params(axis='x',pad=8,length=4);ax.tick_params(axis='y',pad=7,length=4)
    ax.set_xlabel('Feature',fontsize=16,labelpad=13);ax.set_ylabel('Unidentified-cell cluster',fontsize=16,labelpad=12)
    ax.set_title('Protein-expression profiles of unidentified-cell clusters',fontsize=17,pad=32)
    label='min–max' if scaling=='minmax' else 'standard'
    ax.text(.5,1.023,f'15 clusters · {label} scaling for clustering · NN/NP · {len(assignments):,} unique cells',
            transform=ax.transAxes,ha='center',va='bottom',fontsize=12,color='#444444')
    ax.grid(axis='x',alpha=.25,zorder=0)
    for markers,color in CHANNEL_GROUPS:
        for marker in markers:
            x=features.index(marker)
            ax.plot([x-.36,x+.36],[-.79,-.79],color=color,linewidth=3,solid_capstyle='butt',clip_on=False)
    cax=fig.add_axes([.925,.345,.018,.595])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='RdYlBu_r'),cax=cax,ticks=np.linspace(0,1,6))
    bar.ax.tick_params(labelsize=14,pad=5);bar.set_label('Scaled centroid (0–1)',fontsize=15,labelpad=10)
    fig.text(.03,.137,'Channel-label bars identify channels shown in microscopy',fontsize=13,weight='bold')
    fig.text(.03,.109,'HEV panels: CD31, MECA-79',color='#00a64a',fontsize=13,weight='bold')
    fig.text(.45,.109,'DC/APC panels: CD11c, HLA-II',color='#db2729',fontsize=13,weight='bold')
    fig.text(.03,.077,'Blue bar: DNA in merges. Color and dot size show each marker’s centroid scaled across these 15 clusters.',fontsize=11)
    fig.text(.03,.038,'Cluster IDs follow the saved run. Display scaling is independent of the cell-type plot; highlights do not assign cell identities.',fontsize=10.5,color='#444444')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    assert min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels())>0
    assert ax.yaxis.label.get_window_extent(renderer).x0>0
    assert min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels())>fig.bbox.height*.15
    for ext in ['png','pdf','svg']:fig.savefig(out/f'cluster_protein_expression_dotplot.{ext}',dpi=200,facecolor='white')
    plt.close(fig)
    provenance=dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        clustering_run=str(source),clustering_scaling=scaling,clustering_features=features,
        centroid_file=str(centroid_path),centroid_sha256=hashlib.sha256(centroid_path.read_bytes()).hexdigest(),
        assignments_file=str(assignment_path),assignments_sha256=hashlib.sha256(assignment_path.read_bytes()).hexdigest(),
        unique_cells=len(assignments),clusters=15,source_cluster_ids=list(range(15)),cluster_sizes=counts.to_dict(),
        aggregation='Saved KMeans centroids of the protein-table expression features. No image measurements or cluster refitting.',
        display='Within each marker, subtract the minimum centroid across the 15 clusters and divide by their range. Color and dot area both encode this value; constant channels display zero.',
        constant_centroid_channels=constant[constant].index.tolist(),
        comparability='Display normalization is independent of the cell-type dot plot and the other clustering run. Cluster numbers are not matched across runs.',
        annotations='Only colored channel-label bars; no cluster is designated HEV or DC and no CD68 comparison highlight.',
        verification='15 rows, 36 original channels, 47198 unique NN/NP cell keys; original cluster IDs and feature order preserved. Finite display values in [0,1]; every nonconstant marker spans [0,1].')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    (out/'README.txt').write_text(
        f'Protein profiles of 15 unidentified-cell clusters ({scaling} clustering run)\n\n'
        'The source is the saved KMeans centroids, not a newly fitted clustering. Original cluster numbers and all 36 channel columns are retained. Cluster sizes count unique patient/FOV/cell keys.\n\n'
        'Color and dot area encode centroid expression min-max scaled within each marker across the 15 displayed clusters, matching the cell-type plot convention. Compare relative differences down a marker column. Colors are not calibrated across markers, across the cell-type plot, or across clustering runs. Constant centroid channels display zero.\n\n'
        'The colored bars identify microscopy channels and do not assign identities to clusters. No CD68 comparison highlight is included.\n')
    print(f'{scaling}: {out/"cluster_protein_expression_dotplot.png"}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scaling',choices=['original','minmax','standard','both'],default='original',
                        help='Original notebook output (default), or explicitly select later recomputed run(s).')
    args=parser.parse_args()
    if args.scaling=='original':
        from restore_original_cluster_dotplot import main as restore
        restore()
        return
    for scaling in (['minmax','standard'] if args.scaling=='both' else [args.scaling]):create(scaling)


if __name__=='__main__':main()
