"""Post-process existing YOLO UAV RGB region feature CSVs (NO retraining/inference).

Outputs: Table7_RGB_vegetation_by_class.csv, TableS1_texture_geometry_by_class.csv,
Fig13_region_crop_green_mask.png/.svg, Fig14_RGB_feature_distributions.png/.svg,
FigS10_texture_uniformity.png/.svg, and extraction_dataset_audit.csv.

Example:
  python Analyze_YOLO_Extracted_Features.py --input "YOLO_Comparison/information_extraction" --model yolov10s --dpi 600

The chosen model is analysed only once: do not pool same objects predicted by eight models.
All measurements are RGB proxies within predicted rectangular detection boxes, NOT ground-truth crop area.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageOps

CLASSES = ['Bean', 'Corn', 'GCP', 'Harvested']
COLORS = {'Bean':'#3674AB','Corn':'#D89B20','GCP':'#16896D','Harvested':'#9063A3'}
FEATURES = {
    'mean_R_0_255':'Mean R', 'mean_G_0_255':'Mean G', 'mean_B_0_255':'Mean B',
    'mean_ExG':'Mean ExG', 'mean_VARI':'Mean VARI',
    'green_fraction_pct_proxy':'Green fraction (%)',
    'glcm_contrast':'GLCM contrast', 'glcm_homogeneity':'GLCM homogeneity',
    'glcm_energy':'GLCM energy', 'gray_entropy_bits':'Gray entropy (bits)',
    'gray_local_variance':'Local gray variance',
    'std_ExG':'ExG SD', 'green_index_cv':'ExG CV',
    'green_patch_count_proxy':'Green patch count',
    'bbox_area_px2':'Box area (pixels²)', 'bbox_compactness':'Box compactness',
}

def prettify_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='0.9', linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)

def save_fig(fig, root, stem, dpi):
    for fmt in ('png', 'svg'):
        fig.savefig(root / f'{stem}.{fmt}', dpi=dpi if fmt=='png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def read_data(inp, model):
    path = inp / model / 'region_features.csv'
    if not path.is_file():
        path = inp / 'all_models_region_features.csv'
    if not path.is_file():
        raise FileNotFoundError(
            f'No region feature CSV found under {inp}.\n'
            'Run YOLO10_YOLO11_Agricultural_UAV(4).py --mode extract with trained checkpoints first.\n'
            'Expected: YOLO_Comparison/information_extraction/all_models_region_features.csv')
    df = pd.read_csv(path, low_memory=False)
    required = {'model','class_name','image','region_image','green_mask_image'}
    missing = required - set(df.columns)
    if missing: raise ValueError(f'Missing columns in {path}: {sorted(missing)}')
    models = sorted(df['model'].dropna().astype(str).unique())
    if model not in models:
        raise ValueError(f'Model {model!r} not in extracted data; available: {models}. '
                         'Pass --model with one of these values.')
    df = df[df['model'].astype(str)==model].copy()
    df['class_name'] = df['class_name'].astype(str)
    for col in FEATURES:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
    return df, path

def summary(df, columns):
    rows=[]
    for cls in CLASSES:
        sub=df[df['class_name']==cls]
        if sub.empty: continue
        row={'Class':cls,'Regions (n)':len(sub),'Images (n)':sub['image'].nunique()}
        for col in columns:
            if col not in df.columns: continue
            v=pd.to_numeric(sub[col],errors='coerce').dropna()
            key=FEATURES.get(col,col)
            row[key + ' mean'] = round(float(v.mean()),4) if len(v) else np.nan
            row[key + ' SD'] = round(float(v.std(ddof=1)),4) if len(v)>1 else np.nan
            row[key + ' valid n'] = len(v)
        rows.append(row)
    return pd.DataFrame(rows)

def draw_distributions(df, out, dpi, columns, stem, labels):
    have=[c for c in columns if c in df and df[c].notna().any()]
    if not have:
        print(f'SKIP {stem}: no usable values')
        return
    n=len(have)
    fig,axes=plt.subplots(1,n,figsize=(4.0*n+0.5,4.3),squeeze=False)
    for i,col in enumerate(have):
        ax=axes[0,i]
        groups=[]; positions=[]; classlabels=[]
        for j,cls in enumerate(CLASSES):
            vals=df.loc[df['class_name']==cls,col].dropna().to_numpy(dtype=float)
            if len(vals):
                groups.append(vals);positions.append(j+1);classlabels.append(cls)
        if not groups: continue
        b=ax.boxplot(groups,positions=positions,widths=0.6,patch_artist=True,showfliers=False,medianprops={'color':'black','linewidth':1.3})
        for patch, cls in zip(b['boxes'],classlabels):
            patch.set(facecolor=COLORS[cls], alpha=.62,edgecolor='#30343A',linewidth=.9)
        for j,vals in enumerate(groups):
            ax.scatter(np.full(len(vals),positions[j]),np.full(len(vals),np.median(vals)),color='#20242B',s=8,zorder=5)
        ax.set_xticks(positions,classlabels,rotation=22,ha='right')
        ax.set_ylabel(labels.get(col, FEATURES.get(col,col)))
        ax.text(.03,.96,f'({chr(ord("a")+i)})',transform=ax.transAxes,va='top',weight='bold')
        prettify_axes(ax)
    fig.tight_layout(w_pad=2)
    save_fig(fig,out,stem,dpi)

def context_crop(img, bbox, target=(460,330)):
    x1,y1,x2,y2=[int(round(v)) for v in bbox]
    iw,ih=img.size
    bw=max(1,x2-x1);bh=max(1,y2-y1)
    cx=(x1+x2)/2;cy=(y1+y2)/2
    cw=max(200,2.3*bw);ch=max(160,2.3*bh)
    x0=max(0,min(iw-int(cw),int(cx-cw/2)))
    y0=max(0,min(ih-int(ch),int(cy-ch/2)))
    cropped=img.crop((x0,y0,min(iw,x0+int(cw)),min(ih,y0+int(ch))))
    d=ImageDraw.Draw(cropped)
    d.rectangle((x1-x0,y1-y0,x2-x0,y2-y0),outline='#F7A600',width=max(2,int(max(cropped.size)/140)))
    return ImageOps.pad(cropped,target,color='white',method=Image.Resampling.BILINEAR)

def image_cell(path, shape, grayscale=False):
    p=Path(str(path))
    if not p.is_file(): return None
    with Image.open(p) as im:
        if grayscale:
            im=im.convert('L')
            # Green = heuristic vegetation pixels. Black = all others.
            a=np.asarray(im)>0
            rgb=np.zeros((*a.shape,3),dtype=np.uint8)
            rgb[a] = (35,145,75)
            im=Image.fromarray(rgb,'RGB')
        else: im=im.convert('RGB')
        return ImageOps.pad(im,shape,color='white',method=Image.Resampling.BILINEAR)

def example_figure(df,out,dpi):
    fig,axes=plt.subplots(4,3,figsize=(11.6,10.8))
    shown=0
    for i,cls in enumerate(CLASSES):
        sub=df[df['class_name']==cls]
        # Select a reasonable confidence detection with valid images.
        sub=sub.sort_values('confidence',ascending=False) if 'confidence' in sub else sub
        chosen=None
        for _,r in sub.iterrows():
            if all(Path(str(r[k])).is_file() for k in ('image','region_image','green_mask_image')):
                chosen=r;break
        for j in range(3):
            ax=axes[i,j];ax.axis('off')
        if chosen is None:
            axes[i,1].text(.5,.5,'No saved example',ha='center',va='center',transform=axes[i,1].transAxes)
            continue
        try:
            with Image.open(str(chosen['image'])) as original:
                original=original.convert('RGB')
                bbox=[chosen[k] for k in ('bbox_x1_px','bbox_y1_px','bbox_x2_px','bbox_y2_px')]
                context=context_crop(original,bbox)
            crop=image_cell(chosen['region_image'],(460,330))
            mask=image_cell(chosen['green_mask_image'],(460,330),True)
            for j,im in enumerate((context,crop,mask)):
                axes[i,j].imshow(im)
                axes[i,j].set_aspect('auto')
            axes[i,0].set_ylabel(cls,fontsize=11,rotation=90,labelpad=15,fontweight='medium')
            shown+=1
        except Exception as exc:
            print(f'WARNING: Cannot draw {cls} example: {exc}')
    for j,t in enumerate(['(a) Original UAV context + box','(b) Extracted RGB region','(c) RGB greenness mask (proxy)']):
        axes[0,j].set_title(t,fontsize=11,pad=12)
    if shown:
        fig.tight_layout(w_pad=1.1,h_pad=1.5)
        save_fig(fig,out,'Fig13_region_crop_green_mask',dpi)
    else:
        plt.close(fig)
        print('SKIP Fig13: no matching source/crop/mask image paths. Check source image paths if data moved to another computer.')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input',default='YOLO_Comparison/information_extraction',help='Directory with all_models_region_features.csv')
    p.add_argument('--model',default='yolov10s',help='ONE trained model only, avoid duplicated detections')
    p.add_argument('--output',default=None,help='Optional output dir')
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    inp=Path(a.input).expanduser().resolve()
    df,path=read_data(inp,a.model)
    out=Path(a.output).resolve() if a.output else inp / 'manuscript_results' / a.model
    out.mkdir(parents=True,exist_ok=True)
    print(f'Loaded {len(df)} regions from {path} for {a.model}; unique image paths: {df.image.nunique()}')
    maincols=['mean_R_0_255','mean_G_0_255','mean_B_0_255','mean_ExG','mean_VARI','green_fraction_pct_proxy']
    supcols=['glcm_contrast','glcm_homogeneity','glcm_energy','gray_entropy_bits','gray_local_variance',
             'std_ExG','green_index_cv','green_patch_count_proxy','bbox_area_px2','bbox_compactness']
    summary(df,maincols).to_csv(out/'Table7_RGB_vegetation_by_class.csv',index=False)
    summary(df,supcols).to_csv(out/'TableS1_texture_geometry_by_class.csv',index=False)
    audit=df.groupby('class_name',sort=False).agg(detections=('class_name','size'),images=('image','nunique')).reset_index()
    audit.to_csv(out/'extraction_dataset_audit.csv',index=False)
    draw_distributions(df,out,a.dpi,['mean_ExG','mean_VARI','green_fraction_pct_proxy'],
                       'Fig14_RGB_feature_distributions',{'mean_ExG':'Mean ExG','mean_VARI':'Mean VARI','green_fraction_pct_proxy':'Green fraction (%) — RGB proxy'})
    draw_distributions(df,out,a.dpi,['glcm_contrast','glcm_homogeneity','gray_entropy_bits','green_index_cv'],
                       'FigS10_texture_uniformity',{'glcm_contrast':'GLCM contrast','glcm_homogeneity':'GLCM homogeneity',
                         'gray_entropy_bits':'Grayscale entropy (bits)','green_index_cv':'ExG coefficient of variation'})
    example_figure(df,out,a.dpi)
    print('\nCOMPLETE. Outputs in:',out)
    for file in sorted(out.iterdir()): print('  ',file.name)
    print('\nCAUTION: Feature values are from predicted bounding-box crops, not manually segmented crop regions.')
    print('CAUTION: Do not pool eight models as independent field samples or claim crop health without validation.')

if __name__=='__main__': main()
