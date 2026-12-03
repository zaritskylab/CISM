"""All protein channels, additional motif cells and same-FOV annotated references."""

# Support direct execution from the repository or any working directory.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import argparse
from analysis._paths import REPO_ROOT as _REPO_ROOT

from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import re

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from analysis.marker_ownership import figure_marker_ownership as base

OUT=base.OUT/'all_channel_ownership_review'
KEY=base.study.KEY
TYPE=['CD11c','DC-SIGN','CD45','CD14','CD68','CD163','CD206','CD3','CD4','CD8','CD20','CD21','CD56',
      'Foxp3','CD45RA','CD45RO','S100A9-Calprotectin','CD31','MECA-79','SMA','COL1A1','SOX10','MelanA']
STATE=['CCR7','HLA-DR-DP-DQ','HLA-class-1-A-B-C','IDO-1','TIM-3','CD69','PD-1','LAG-3','TCF1TCF7',
       'Tox-Tox2','Granzyme B','Ki67','Bax']
CONTEXT=['dsDNA','anti-Biotin','Alexa Fluor 488']
CHANNELS=TYPE+STATE+CONTEXT
assert len(CHANNELS)==len(set(CHANNELS))==39
LABEL={'HLA-DR-DP-DQ':'HLA-II','HLA-class-1-A-B-C':'HLA-I','S100A9-Calprotectin':'S100A9 / Calprotectin','dsDNA':'DNA'}


def bounds(mask,cid,side):
    y,x=np.where(mask==cid)
    if not len(y):raise ValueError(f'Mask {cid} missing')
    cy,cx=y.mean(),x.mean()
    y0=max(0,min(int(round(cy-(side-1)/2)),mask.shape[0]-side))
    x0=max(0,min(int(round(cx-(side-1)/2)),mask.shape[1]-side))
    return slice(y0,y0+side),slice(x0,x0+side)


def prepare():
    ranking=pd.read_csv(base.OUT/'central_marker_examples/max_aggregation/selected_examples.csv')
    targets=ranking.copy()  # All 7 saved max-aggregation examples, not a new visual selection.
    geom=pd.read_csv(base.OUT/'cell_geometry.csv.gz')
    targets=targets.merge(geom[KEY+['centroid-0','centroid-1','pred_mapped']],on=KEY,validate='one_to_one')
    targets['role']='unidentified';targets['source_selection']='Saved max-centrality examples; both ranks where available'
    records=targets.to_dict('records');links=[]
    for target in targets.to_dict('records'):
        kinds=['DC','mac']+(['hevs'] if target['candidate_kind']=='HEV' else [])
        for label in kinds:
            pool=geom[geom.fov.eq(target['fov'])&geom['patient number'].eq(target['patient number'])&
                      geom.geometry_valid&geom.bright_dna_components.eq(1)&geom.pred_mapped.eq(label)].copy()
            if pool.empty:raise ValueError(f'No eligible {label} reference in {target["fov"]}')
            pool['distance']=np.hypot(pool['centroid-0']-target['centroid-0'],pool['centroid-1']-target['centroid-1'])
            ref=pool.sort_values(['distance','cell_id']).iloc[0].to_dict()
            ref.update(role='annotated_reference',motif='reference',candidate_kind=target['candidate_kind'],source_selection='Nearest eligible annotated reference in the existing geometry table; no marker-intensity selection')
            records.append(ref)
            links.append(dict(target_fov=target['fov'],target_cell_id=target['cell_id'],reference_label=label,reference_cell_id=int(ref['cell_id']),distance_px=float(ref['distance'])))
    cases=pd.DataFrame(records).drop_duplicates(KEY).copy()
    cases['case_id']=[f'{r.fov}_cell{int(r.cell_id)}' for r in cases.itertuples()]
    cases.to_csv(OUT/'case_manifest.csv',index=False);pd.DataFrame(links).to_csv(OUT/'reference_links.csv',index=False)
    return cases,pd.DataFrame(links)


def outline(ax,mask,cid,color='white',style='--',width=.65):
    binary=mask==cid
    if binary.any() and (~binary).any():ax.contour(binary.astype(float),levels=[.5],colors=[color],linestyles=style,linewidths=width)


def draw(ax,case,marker,neighbors=False):
    region=case['context'] if marker in ['Context','Masks'] else case['zoom']
    mask=region['mask'];cid=case['row']['cell_id']
    if marker=='Masks':
        intensity=np.clip(region['images']['dsDNA']/case['limits']['dsDNA'],0,1)
        ax.imshow(intensity,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ids=np.unique(mask)
        for other in ids:
            if other>0 and other!=cid:outline(ax,mask,other,'#55b9cb','-',.4)
    elif marker=='Context':
        is_hev=case['row']['candidate_kind']=='HEV'
        rgb=np.zeros(mask.shape+(3,))
        for m,color in [('dsDNA',np.array([.15,.3,1.])),('CD31' if is_hev else 'CD11c',np.array([1.,.1,.1])),('MECA-79' if is_hev else 'CD68',np.array([.1,1.,.1]))]:
            rgb+=np.clip(region['images'][m]/case['limits'][m],0,1)[:,:,None]*color
        ax.imshow(np.clip(rgb,0,1),interpolation='nearest')
    else:
        if marker not in region['images']:
            ax.set_facecolor('#222222');ax.text(.5,.5,'Channel missing',ha='center',va='center',color='white',transform=ax.transAxes)
        else:
            ax.imshow(np.clip(region['images'][marker]/case['limits'][marker],0,1),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            donor=case['donors'].get(marker)
            if donor:outline(ax,mask,donor,'#ffae35','-',.65)
    outline(ax,mask,cid)
    h,w=mask.shape;length=20 if marker in ['Context','Masks'] else 10
    ax.plot([w*.06,w*.06+length],[h*.92,h*.92],color='white',lw=1.4)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def all_channels_figure(case):
    fig,axes=plt.subplots(7,6,figsize=(13.2,15.8))
    order=['Context','Masks']+CHANNELS
    for ax,marker in zip(axes.flat,order):
        draw(ax,case,marker)
        prefix='P/S' if marker=='HLA-DR-DP-DQ' else 'P' if marker in TYPE else 'S' if marker in STATE else 'C'
        title=f'{prefix}: {LABEL.get(marker,marker)}'
        if marker=='Context':title+='\n'+('CD31 / MECA-79 / DNA (RGB)' if case['row']['candidate_kind']=='HEV' else 'CD11c / CD68 / DNA (RGB)')
        ax.set_title(title,fontsize=8.8,pad=3,
                     color='#334d78' if prefix=='P' else '#8a5737' if prefix=='S' else '#444444')
    for ax in list(axes.flat)[len(order):]:ax.axis('off')
    row=case['row'];title=f'Motif {row["motif"]} unidentified' if row['role']=='unidentified' else f'Annotated {row["pred_mapped"]} reference (provisional)'
    fig.suptitle(f'{title} | P{int(row["patient number"])} · {row["fov"]} · cell {int(row["cell_id"])}',fontsize=14,y=.985)
    fig.text(.02,.029,'P: lineage/phenotype-associated; S: state/function-associated; C: nuclear/technical context. Groups overlap: HLA-II supports APC identity and state.',fontsize=8)
    fig.text(.02,.017,'White dashed: focal cell. Orange: brightest mask within 3 px for that channel. Cyan (Masks): local neighbors. Bars: context 20 px; zoom 10 px.',fontsize=8)
    fig.text(.02,.005,'Original raw pixels; display limits fixed per FOV/channel. No manual spillover verdict is assigned. Both favorable and unfavorable channels are retained.',fontsize=8)
    fig.subplots_adjust(left=.015,right=.99,top=.955,bottom=.055,wspace=.055,hspace=.20)
    return fig


def process_fov(frame,annotations):
    fov=frame.iloc[0].fov;case_rows=frame.to_dict('records');cases=[];measurements=[];display=[]
    print(f'{fov}: opening original image archive',flush=True)
    path=base.study.DATA/'raw_data'/f'{fov}.zip'
    with ZipFile(path) as archive:
        mask=base.imaging.read_image(archive,'TIFs/segmentation_labels.tiff')
        area=np.bincount(mask.ravel());n=len(area)
        side=80
        for row in case_rows:
            y,x=np.where(mask==row['cell_id'])
            side=max(side,int(max(np.ptp(y),np.ptp(x))+24))
        side=min(side,*mask.shape);context_side=min(max(140,side*2),*mask.shape)
        for row in case_rows:
            cid=int(row['cell_id']);row['cell_id']=cid
            zoom=bounds(mask,cid,side);context=bounds(mask,cid,context_side)
            assert np.sum(mask[zoom]==cid)==area[cid]
            near=ndi.binary_dilation(mask==cid,structure=np.fromfunction(lambda i,j:(i-3)**2+(j-3)**2<=9,(7,7)))
            proximal=np.unique(mask[near]);proximal=proximal[(proximal>0)&(proximal!=cid)]
            cases.append(dict(row=row,zoom=dict(mask=mask[zoom],images={}),context=dict(mask=mask[context],images={}),
                slices={'zoom':zoom,'context':context},proximal=proximal,limits={},donors={}))
        for marker in CHANNELS:
            name=f'TIFs/{marker}.tif'
            if name not in archive.namelist():
                for case in cases:measurements.append({**{k:case['row'][k] for k in KEY},'marker':marker,'quality':'missing_channel'})
                continue
            im=base.imaging.read_image(archive,name)
            if im.shape!=mask.shape:raise ValueError(f'Dimension mismatch: {fov} {marker}')
            positive=im[im>0];limit=max(float(np.quantile(positive,.995)),1) if len(positive) else 1
            display.append(dict(fov=fov,marker=marker,display_max=limit))
            means=np.bincount(mask.ravel(),weights=im.ravel(),minlength=n)/np.maximum(area,1)
            for case in cases:
                cid=case['row']['cell_id'];case['limits'][marker]=limit
                for region in ['zoom','context']:case[region]['images'][marker]=im[case['slices'][region]].copy()
                proximal=case['proximal'];donor=int(proximal[np.argmax(means[proximal])]) if len(proximal) and np.max(means[proximal])>0 else None
                case['donors'][marker]=donor
                own=case['zoom']['mask']==cid;inner=ndi.binary_erosion(own,structure=np.ones((3,3),bool),iterations=2)
                crop=case['zoom']['images'][marker]
                measurements.append({**{k:case['row'][k] for k in KEY},'marker':marker,'whole_mean':float(means[cid]),
                    'interior2_mean':float(crop[inner].mean()) if inner.any() else np.nan,
                    'brightest_proximal_cell_id':donor,'donor_mean':float(means[donor]) if donor else np.nan,
                    'donor_annotation':annotations.get(donor,'') if donor else '',
                    'mask_area':int(area[cid]),'interior2_pixels':int(inner.sum()),'quality':'ok' if inner.any() else 'inadequate_interior'})
    for case in cases:
        arrays={f'{region}__{marker}':pixels for region in ['zoom','context'] for marker,pixels in case[region]['images'].items()}
        arrays.update({f'{region}__mask':case[region]['mask'] for region in ['zoom','context']})
        arrays['metadata_json']=np.array(json.dumps({k:case[k] for k in ['row','limits','donors']}))
        np.savez_compressed(OUT/'raw_crop_cache'/f'{case["row"]["case_id"]}.npz',**arrays)
        fig=all_channels_figure(case);fig.savefig(OUT/'cells'/f'{case["row"]["case_id"]}.png',dpi=170,facecolor='white');plt.close(fig)
        case.pop('slices');case.pop('proximal')
    return cases,measurements,display,dict(fov=fov,archive=str(path),archive_size=path.stat().st_size,archive_mtime_ns=path.stat().st_mtime_ns)


def comparison(target,dc,mac):
    hev=target['row']['candidate_kind']=='HEV'
    channels=['Context','CD31','MECA-79','SMA','CD45','CD3','CD20','dsDNA'] if hev else ['Context','CD11c','DC-SIGN','CD14','CD68','CD163','CD206','dsDNA']
    fig,axes=plt.subplots(3,8,figsize=(18,8))
    for i,case in enumerate([target,dc,mac]):
        for j,marker in enumerate(channels):
            draw(axes[i,j],case,marker)
            if i==0:
                title=LABEL.get(marker,marker)
                if marker=='Context':title+='\n'+('CD31 / MECA-79 / DNA (RGB)' if hev else 'CD11c / CD68 / DNA (RGB)')
                axes[i,j].set_title(title,fontsize=8.5 if marker=='Context' else 11,pad=4)
        row=case['row'];label=f'Motif {row["motif"]}: unidentified' if i==0 else f'Annotated {row["pred_mapped"]} reference'
        pos=axes[i,0].get_position()
        # Labels are placed after layout below.
    r=target['row'];fig.suptitle(f'Type-associated channels | Motif {r["motif"]} | {r["fov"]}, cell {r["cell_id"]}',fontsize=15,y=.985)
    fig.subplots_adjust(left=.01,right=.99,top=.905,bottom=.09,wspace=.035,hspace=.22)
    for i,case in enumerate([target,dc,mac]):
        row=case['row'];pos=axes[i,0].get_position()
        label=f'Motif {row["motif"]}: unidentified' if i==0 else f'Annotated {row["pred_mapped"]} reference'
        fig.text(pos.x0,pos.y0-.024,f'{label} · cell {row["cell_id"]}',fontsize=10)
    fig.text(.015,.035,'White dashed: focal mask. Orange: brightest proximal cell for each channel. Matched FOV; references selected by proximity, not favorable staining.',fontsize=9)
    fig.text(.015,.015,'Same raw display limits per FOV/channel. DNA is retained in context merges and the review column. Images do not independently exclude spillover.',fontsize=9)
    return fig


def image_pdf(paths,path):
    with PdfPages(path) as pdf:
        for source in paths:
            with Image.open(source) as im:pixels=np.array(im)
            h,w=pixels.shape[:2];fig=plt.figure(figsize=(12,12*h/w));ax=fig.add_axes([0,0,1,1]);ax.imshow(pixels);ax.axis('off');pdf.savefig(fig,dpi=200);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'cells').mkdir(exist_ok=True);(OUT/'comparisons').mkdir(exist_ok=True);(OUT/'raw_crop_cache').mkdir(exist_ok=True)
    manifest,links=prepare();spatial=pd.read_csv(base.OUT/'cell_geometry.csv.gz')
    print(f'Prepared {len(manifest)} cells in {manifest.fov.nunique()} FOVs',flush=True)
    cases=[];measurements=[];limits=[];archives=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(process_fov,g,spatial[spatial.fov.eq(fov)].set_index('cell_id').pred_mapped.to_dict()):fov for fov,g in manifest.groupby('fov')}
        for job in as_completed(jobs):
            c,m,l,a=job.result();cases.extend(c);measurements.extend(m);limits.extend(l);archives.append(a)
            print(f'{jobs[job]}: all 39 channels rendered',flush=True)
    pd.DataFrame(measurements).to_csv(OUT/'measurements.csv',index=False);pd.DataFrame(limits).to_csv(OUT/'display_limits.csv',index=False)
    lookup={(c['row']['fov'],c['row']['cell_id']):c for c in cases}
    targets=manifest[manifest.role.eq('unidentified')].sort_values(['motif','motif_rank']);comparison_paths=[]
    for row in targets.to_dict('records'):
        link=links[links.target_fov.eq(row['fov'])&links.target_cell_id.eq(row['cell_id'])]
        label='hevs' if row['candidate_kind']=='HEV' else 'DC'
        primary=int(link[link.reference_label.eq(label)].iloc[0].reference_cell_id);mac=int(link[link.reference_label.eq('mac')].iloc[0].reference_cell_id)
        fig=comparison(lookup[(row['fov'],row['cell_id'])],lookup[(row['fov'],primary)],lookup[(row['fov'],mac)])
        path=OUT/'comparisons'/f'motif_{row["motif"]}_{row["case_id"]}.png';fig.savefig(path,dpi=200,facecolor='white');plt.close(fig);comparison_paths.append(path)
    image_pdf(comparison_paths,OUT/'type_associated_comparisons.pdf')
    ordered=list(targets.case_id)+sorted(set(manifest.case_id)-set(targets.case_id))
    image_pdf([OUT/'cells'/f'{cid}.png' for cid in ordered],OUT/'all_channels_atlas.pdf')
    page='<!doctype html><meta charset="utf-8"><title>All-channel ownership review</title><style>body{font:16px/1.5 system-ui;max-width:1600px;margin:30px auto}img{max-width:100%}</style>'
    page+='<h1>Signal ownership: all channels and type-associated comparisons</h1><p>Seven motif-associated unidentified cells plus same-FOV annotated references. All 39 non-isotope image channels: 36 proteins, DNA and two technical controls. No new labels or manual spillover verdicts are assigned.</p>'
    page+='<p><a href="all_channels_atlas.pdf">All-channel atlas</a> · <a href="type_associated_comparisons.pdf">Type-associated comparison sheets</a> · <a href="measurements.csv">Measurements</a> · <a href="case_manifest.csv">Cell manifest</a></p>'
    for path in comparison_paths:page+=f'<img src="comparisons/{path.name}" alt="Same-FOV comparison">'
    page+='<h2>All-channel sheets</h2>'
    for cid in ordered:page+=f'<p><a href="cells/{cid}.png">{cid}: all channels</a></p>'
    (OUT/'index.html').write_text(page)
    (OUT/'provenance.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        channels=CHANNELS,channel_groups={'phenotype_associated':TYPE,'state_function':STATE,'context_technical':CONTEXT},
        cases=len(cases),targets=len(targets),reference_count=int(manifest.role.eq('annotated_reference').sum()),archives=archives,
        display='Linear raw image values; fixed FOV/channel positive-pixel 99.5th percentile; no denoising or local contrast adjustment.',
        donors='Brightest whole-mask mean among masks within 3 pixels; geometric potential donor, not a contamination verdict.',
        reference_selection='Nearest valid annotated cell of each relevant class from existing geometry table; annotation is provisional.',
        conclusion='Review samples, not a random accuracy audit or proof that spillover is absent.'),indent=2))
    print(f'Complete: {len(cases)} cell sheets; {len(targets)} type-associated comparison sheets.',flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
