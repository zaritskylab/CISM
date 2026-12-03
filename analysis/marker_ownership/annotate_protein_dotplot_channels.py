"""Connect the existing notebook dot plot to microscopy channel panels.

Use the pristine PNG embedded in the notebook: no expression values or colors
are reconstructed, edited, or filtered. New annotations remain vector objects
in the PDF/SVG. Pixel coordinates refer to that fixed notebook export.
"""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from analysis._paths import ANALYSIS_DIR, DATASETS, REPO_ROOT as _REPO_ROOT, require_path

from pathlib import Path
import base64
import hashlib
import io
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT=_REPO_ROOT
OUT=ANALYSIS_DIR/'outputs'/'motif_marker_ownership'/'channel_highlighted_dotplot'
GREEN='#00a64a';RED='#db2729';BLUE='#315fc4'
CELL_TYPE_LABELS={
    'DC':'DCs','b cell':'B cell','blood vessels':'Vessels','cd4 apc':'CD4 APC',
    'cd4 t cell':'CD4 T cell','cd8 t cell':'CD8 T cell','gc':'Germinal Center cells',
    'hevs':'HEVs','mac':'MAC','memory%cd4 t cell':'Memory CD4 T cell',
    'neutrophil':'Neutrophil','nk cell':'NK cell','stroma':'Stroma',
    'treg':'CD4 Treg','unidentified':'Unidentified',
}
# reference image for the cell-type labels; not in this repo (Omri's input 'protein_dotplot_reference')
LABEL_REFERENCE=DATASETS/'melanoma'/'reference_figures'/'protein_dotplot.png'


def large_tick_figure(pixels,features,boxes):
    """Retain the original dot pixels; replace surrounding labels with text.

    The source notebook contains a raster export, so tick_params cannot enlarge
    its baked-in labels. Display only its plot interior and draw new native
    Matplotlib axes/ticks around it. No expression values are inferred.
    """
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(15.5,11.8))
    ax=fig.add_axes([.19,.357,.695,.583])
    ax.imshow(pixels[34:647,179:1141],extent=(178.5,1140.5,646.5,33.5),interpolation='nearest',aspect='equal')
    ax.set_xlim(178,1141);ax.set_ylim(647,33)
    xx=221.2+25*np.arange(len(features))
    row_names=['DC','b cell','blood vessels','cd4 apc','cd4 t cell','cd8 t cell','gc','hevs','mac',
               'memory%cd4 t cell','neutrophil','nk cell','stroma','treg','unidentified']
    yy=618.5-(618.5-339.4)/7*np.arange(len(row_names))
    ax.set_xticks(xx,features,rotation=60,ha='right',rotation_mode='anchor',fontsize=14)
    ax.set_yticks(yy,[CELL_TYPE_LABELS[name] for name in row_names],fontsize=15)
    ax.tick_params(axis='x',pad=8,length=4)
    ax.tick_params(axis='y',pad=7,length=4)
    ax.set_xlabel('Feature',fontsize=16,labelpad=13)
    ax.set_ylabel('Cell type',fontsize=16,labelpad=10)
    ax.set_title('Mean protein expression per predicted cell type (scaled)',fontsize=17,pad=13)
    for box in boxes:
        ax.add_patch(Rectangle((box['x']-11.3,box['y']-13.3),22.6,26.6,fill=False,
                              edgecolor=GREEN if box['profile']=='HEV' else RED,linewidth=2))
    for markers,color in [(['CD31','MECA-79'],GREEN),(['CD11c','HLA-DR-DP-DQ'],RED),(['dsDNA'],BLUE)]:
        for marker in markers:
            x=xx[features.index(marker)]
            ax.plot([x-9,x+9],[650.5,650.5],color=color,linewidth=3,solid_capstyle='butt',clip_on=False)
    pos=ax.get_position()
    cax=fig.add_axes([.925,pos.y0,.018,pos.height])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='RdYlBu_r'),cax=cax,ticks=np.linspace(0,1,6))
    bar.ax.tick_params(labelsize=14,pad=5)
    bar.set_label('Scaled value (0–1)',fontsize=15,labelpad=10)
    fig.text(.03,.137,'Outlined dots: profile-associated channels shown in microscopy',fontsize=13,weight='bold')
    fig.text(.03,.109,'HEV panels: CD31, MECA-79',color=GREEN,fontsize=13,weight='bold')
    fig.text(.45,.109,'DC/APC panels: CD11c, HLA-II',color=RED,fontsize=13,weight='bold')
    fig.text(.03,.077,'Blue channel-label bar: DNA — nuclear context in merges',color=BLUE,fontsize=11.5)
    fig.text(.03,.038,'HLA-II = HLA-DR-DP-DQ. Highlighting identifies displayed channels; it does not establish cell-type specificity or exclude spillover.',fontsize=10.5,color='#444444')
    # Check rendered tick-label extents: larger labels must not collide.
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    xboxes=[label.get_window_extent(renderer) for label in ax.get_xticklabels()]
    assert min(b.y0 for b in xboxes)>fig.bbox.height*.15
    yboxes=[label.get_window_extent(renderer) for label in ax.get_yticklabels()]
    assert min(b.x0 for b in yboxes)>0
    assert ax.yaxis.label.get_window_extent(renderer).x0>0
    for ext in ['png','pdf','svg']:
        path=OUT/f'protein_dotplot_microscopy_channels_large_ticks.{ext}'
        fig.savefig(path,dpi=200,facecolor='white')
        (OUT/f'protein_dotplot_microscopy_channels.{ext}').write_bytes(path.read_bytes())
    plt.close(fig)
    return dict(protein_tick_font_pt=14,cell_type_tick_font_pt=15,colorbar_tick_font_pt=14,
                protein_label_rotation_degrees=60,figure_size_inches=[15.5,11.8],cell_type_display_names=CELL_TYPE_LABELS,
                operation='Original plot-interior pixels retained; surrounding tick labels and colorbar redrawn as native text. No expression data inferred or reprocessed.')


def main():
    OUT.mkdir(exist_ok=True)
    notebook=require_path(ROOT/'unidentified_post_process.ipynb','Executed unidentified_post_process.ipynb',
                          "Only in Omri's branch, and that copy has cleared outputs: extract it with `git show origin/omri-revision:unidentified_post_process.ipynb > unidentified_post_process.ipynb` and execute it.")
    require_path(LABEL_REFERENCE,'Protein dot-plot label reference image',
                 "Not in this repo (Omri's 'protein_dotplot_reference' input); place the PNG at this path.")
    nb=json.loads(notebook.read_text())
    cells=[c for c in nb['cells'] if 'Dot plot of mean protein expression per predicted cell type' in ''.join(c.get('source',[]))]
    assert len(cells)==1
    encoded=next(o['data']['image/png'] for o in cells[0]['outputs'] if 'image/png' in o.get('data',{}))
    source=base64.b64decode(''.join(encoded) if isinstance(encoded,list) else encoded)
    pixels=np.array(Image.open(io.BytesIO(source)).convert('RGB'))
    assert pixels.shape[:2]==(790,1291),pixels.shape
    (OUT/'original_notebook_dotplot.png').write_bytes(source)
    # Exact channel order from the notebook plotting cell's source feature list.
    features=['CD11c','CD14','CD163','CD20','CD206','CD21','CD3','CD31','CD4','CD45','CD45RA','CD45RO',
              'CD56','CD68','CD69','CD8','COL1A1','DC-SIGN','Foxp3','Granzyme B','HLA-DR-DP-DQ',
              'HLA-class-1-A-B-C','IDO-1','Ki67','LAG-3','MECA-79','MelanA','PD-1','S100A9-Calprotectin',
              'SMA','SOX10','TCF1TCF7','TIM-3','Tox-Tox2','anti-Biotin','dsDNA']
    boxes=[]
    for profile,markers,y,color in [('HEV',['CD31','MECA-79'],339.4,GREEN),
                                   ('DC/APC',['CD11c','HLA-DR-DP-DQ'],618.5,RED)]:
        for marker in markers:
            x=221.2+25.0*features.index(marker)
            boxes.append(dict(profile=profile,marker=marker,x=x,y=y))
    enlarged=large_tick_figure(pixels,features,boxes)
    (OUT/'provenance.json').write_text(json.dumps(dict(
        notebook=str(notebook),notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
        original_png_sha256=hashlib.sha256(source).hexdigest(),
        operation='Original notebook plot-interior pixels plus native axes, matched cell-type labels, vector boxes and channel-label bars.',
        expression_data='All original plotted measurements, row/channel order, dot sizes, colors and normalization retained.',
        profile_boxes=boxes,comparison_channel=None,nuclear_context='dsDNA',
        cell_type_label_reference=str(LABEL_REFERENCE),
        cell_type_label_reference_sha256=hashlib.sha256(LABEL_REFERENCE.read_bytes()).hexdigest(),
        large_tick_variant=enlarged,
        caption='Only channels displayed in the accompanying microscopy are highlighted. CD68 has no comparison annotation.'),indent=2))
    print(OUT/'protein_dotplot_microscopy_channels_large_ticks.png')


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
