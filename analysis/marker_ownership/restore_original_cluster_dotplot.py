"""Restyle the original notebook's saved cluster_15 plot without reclustering.

The notebook retains the rendered dot plot, not an exported original fitted
model or original per-cell assignment file. Preserve its exact dot pixels and
draw larger native tick labels around the plot interior. Do not infer numeric
centroids or recover per-cell assignments from the image.
"""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from analysis._paths import ANALYSIS_DIR, REPO_ROOT as _REPO_ROOT, require_path

from pathlib import Path
import base64
import hashlib
import io
import json

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.marker_ownership.unidentified_neighbor_enrichment import FEATURES

ROOT=_REPO_ROOT
OUT=ANALYSIS_DIR/'outputs'/'unidentified_cluster_protein_dotplot'/'original_notebook'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    notebook=require_path(ROOT/'unidentified_post_process.ipynb','Executed unidentified_post_process.ipynb',
                          "Only in Omri's branch, and that copy has cleared outputs: extract it with `git show origin/omri-revision:unidentified_post_process.ipynb > unidentified_post_process.ipynb` and execute it.")
    nb=json.loads(notebook.read_text())
    source=''.join(nb['cells'][27]['source'])
    assert 'scaler = StandardScaler()' in source and 'km_15' in source
    models=''.join(nb['cells'][44]['source'])
    assert models.index("cluster_models['cluster_best']")<models.index("cluster_models['cluster_15']")<models.index("cluster_models['cluster_8']")
    code=''.join(nb['cells'][46]['source'])
    assert 'for name, km in cluster_models.items():' in code
    assert '(cent_orig - feat_min) / denom' in code
    images=[o['data']['image/png'] for o in nb['cells'][46]['outputs'] if 'image/png' in o.get('data',{})]
    assert len(images)==3
    data=images[1];blob=base64.b64decode(''.join(data) if isinstance(data,list) else data)
    (OUT/'cluster_15_original_export.png').write_bytes(blob)
    pixels=np.array(Image.open(io.BytesIO(blob)).convert('RGB'))
    assert pixels.shape[:2]==(790,1281)
    black=(pixels<80).all(axis=2)
    lines=np.flatnonzero(black.sum(axis=1)>pixels.shape[1]*.7)
    top,bottom=int(lines.min()),int(lines.max())
    runs=np.split(np.flatnonzero(black[top]),np.flatnonzero(np.diff(np.flatnonzero(black[top]))>1)+1)
    longest=max(runs,key=len);left,right=int(longest[0]),int(longest[-1])
    assert (left,top,right,bottom)==(113,33,1127,646)
    interior=pixels[top+1:bottom,left+1:right]
    # Original scatter defaults: 5% margins around x=0..35 and y=0..14.
    xlim=(-1.75,36.75);ylim=(-.7,14.7)
    dx=(xlim[1]-xlim[0])/(right-left);dy=(ylim[1]-ylim[0])/(bottom-top)
    extent=(xlim[0]+dx/2,xlim[1]-dx/2,ylim[0]+dy/2,ylim[1]-dy/2)
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(15.5,11.8))
    width=.725;height=width*15.5*(bottom-top)/(right-left)/11.8
    ax=fig.add_axes([.16,.94-height,width,height])
    ax.imshow(interior,extent=extent,origin='upper',aspect='auto',interpolation='nearest')
    ax.set_xlim(*xlim);ax.set_ylim(*ylim)
    ax.set_xticks(range(36),FEATURES,rotation=60,ha='right',rotation_mode='anchor',fontsize=14)
    ax.set_yticks(range(15),[f'Cluster {i}' for i in range(15)],fontsize=15)
    ax.tick_params(axis='x',pad=8,length=4);ax.tick_params(axis='y',pad=7,length=4)
    ax.set_xlabel('Feature',fontsize=16,labelpad=13);ax.set_ylabel('Unidentified-cell cluster',fontsize=16,labelpad=12)
    ax.set_title('Protein-expression profiles of unidentified-cell clusters',fontsize=17,pad=32)
    ax.text(.5,1.023,'Original notebook cluster_15 · StandardScaler for clustering',transform=ax.transAxes,
            ha='center',va='bottom',fontsize=12,color='#444444')
    groups=[(['CD31','MECA-79'],'#00a64a'),(['CD11c','HLA-DR-DP-DQ'],'#db2729'),(['dsDNA'],'#315fc4')]
    for markers,color in groups:
        for marker in markers:
            x=FEATURES.index(marker)
            ax.plot([x-.36,x+.36],[-.79,-.79],color=color,linewidth=3,solid_capstyle='butt',clip_on=False)
    pos=ax.get_position();cax=fig.add_axes([.925,pos.y0,.018,pos.height])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='RdYlBu_r'),cax=cax,ticks=np.linspace(0,1,6))
    bar.ax.tick_params(labelsize=14,pad=5);bar.set_label('Scaled centroid (0–1)',fontsize=15,labelpad=10)
    fig.text(.03,.137,'Channel-label bars identify channels shown in microscopy',fontsize=13,weight='bold')
    fig.text(.03,.109,'HEV panels: CD31, MECA-79',color='#00a64a',fontsize=13,weight='bold')
    fig.text(.45,.109,'DC/APC panels: CD11c, HLA-II',color='#db2729',fontsize=13,weight='bold')
    fig.text(.03,.077,'Dot size and color: per-marker min–max scaling of cluster centroids (display only). Blue bar: DNA in merges.',fontsize=11)
    fig.text(.03,.038,'Original notebook cluster profiles and IDs preserved directly from its saved plot. No reclustering or numeric reconstruction.',fontsize=10.5,color='#444444')
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    assert min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels())>0
    assert ax.yaxis.label.get_window_extent(renderer).x0>0
    assert min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels())>fig.bbox.height*.15
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'cluster_protein_expression_dotplot.{ext}',dpi=200,facecolor='white')
    plt.close(fig)
    (OUT/'provenance.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        notebook=str(notebook),notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
        original_export_sha256=hashlib.sha256(blob).hexdigest(),source_plot_cell_index=46,source_png_output_index=1,
        original_cluster_model='cluster_15',clustering_transform='StandardScaler, as recorded in notebook cell 27.',
        display_transform='Original saved plot applies min-max scaling per marker across cluster centroids after inverse-transforming the fitted centers.',
        source_plot_frame_pixels=[left,top,right,bottom],data_plot_pixels_sha256=hashlib.sha256(interior.tobytes()).hexdigest(),
        operation='Preserve original dot-plot pixels; redraw only axes, labels, colorbar, title and microscopy channel key.',
        scope='Exact original visual profiles and cluster labels. No original per-cell assignment file or fitted model is recovered from this image.',
        comparison='The other minmax/standard folders are later recomputed runs and must not be substituted for the original notebook IDs.'),indent=2))
    (OUT/'README.txt').write_text('Original notebook cluster_15 profiles\n\nClustering used StandardScaler. The original dot plot min-max scaled cluster centroids per marker for display. The rendered expression-dot pixels are copied directly from the original notebook output, preserving its original profiles and row IDs. Only surrounding labels and annotations are restyled. No clustering is rerun. This visual restoration does not recover numeric original centroids or original per-cell assignments. The separate standard and minmax folders describe later recomputed runs.\n')
    print(OUT/'cluster_protein_expression_dotplot.png')


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
