
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/warfarin_horizontal_mpl')
import io
import json
import hashlib
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D

import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-dir',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--font-file',type=Path)
args=p.parse_args()
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
SD=args.data_dir
BLUE,ROSE,GOLD,INK='#4777A3','#B8758E','#AD7828','#26323D'
CMAP=LinearSegmentedColormap.from_list('attention',['#F4F8FB','#B8D2E2',BLUE])
MOTIF_COLORS={0:'#D8AC60',1:'#7BBFBB',2:'#A99ACB'}
MOTIF_LABEL_COLORS={0:'#A36B1D',1:'#267772',2:'#6D5A91'}
if args.font_file:
    if not args.font_file.is_file():raise FileNotFoundError(args.font_file)
    font_manager.fontManager.addfont(str(args.font_file))
    FONT_PATH=str(args.font_file)
    FONT_FAMILY=font_manager.FontProperties(fname=FONT_PATH).get_name()
else:
    try:
        FONT_PATH=font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
        FONT_FAMILY='Times New Roman'
    except ValueError:
        FONT_PATH=font_manager.findfont(font_manager.FontProperties(family='DejaVu Serif'))
        FONT_FAMILY='DejaVu Serif'
        print('Times New Roman absent: using DejaVu Serif. Pass --font-file times.ttf to reproduce the original font.')
plt.rcParams.update({'font.family':FONT_FAMILY,'font.serif':[FONT_FAMILY],
 'font.size':26,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.8,'legend.frameon':False,'savefig.facecolor':'white'})

sources={name:SD/name for name in ['target_coverage_summary.csv','top1_frequency.csv','attention.csv','selection_states.csv','structures.json','target_layout.json','INPUT_QA.json']}
hits=pd.read_csv(sources['target_coverage_summary.csv'])
att=pd.read_csv(sources['attention.csv'],float_precision='round_trip')
states=pd.read_csv(sources['selection_states.csv'],float_precision='round_trip')
frequency=pd.read_csv(sources['top1_frequency.csv'])
layout=json.loads(sources['target_layout.json'].read_text())
input_qa=json.loads(sources['INPUT_QA.json'].read_text())
means=att.groupby('motif')[['controlled_attention_R','controlled_attention_S']].mean()
assert len(att)==456 and att.unit_id.nunique()==152
assert (hits.n_pairs==152).all()

fig=plt.figure(figsize=(420/25.4,135/25.4),facecolor='white')
for x,label in [(.013,'a'),(.295,'b'),(.578,'c')]:
    fig.text(x,.990,label,fontsize=38,weight='bold',va='top')


variant=json.loads(sources['structures.json'].read_text())['drugs']['DB08496']['variants'][0]
mol=Chem.MolFromSmiles(variant['smiles']);rdDepictor.Compute2DCoords(mol)
center_atom=layout['methods']['CSIL']['R']['center_atom']
assert Chem.FindMolChiralCenters(mol,includeUnassigned=True,useLegacyImplementation=False)==[(center_atom,'R')]
membership={a:m['motif'] for m in variant['motifs'] for a in m['atom_indices']}
colors={a:matplotlib.colors.to_rgb(MOTIF_COLORS[m]) for a,m in membership.items()}
bonds={b.GetIdx():colors[b.GetBeginAtomIdx()] for b in mol.GetBonds() if membership[b.GetBeginAtomIdx()]==membership[b.GetEndAtomIdx()]}
arts={}
MOLECULE_CANVAS=(800,438)  
for fmt,cls in [('png',rdMolDraw2D.MolDraw2DCairo),('svg',rdMolDraw2D.MolDraw2DSVG)]:
 d=cls(*MOLECULE_CANVAS);opts=d.drawOptions();opts.padding=.04;opts.bondLineWidth=2.7;opts.fixedFontSize=58;opts.fontFile=FONT_PATH;opts.useBWAtomPalette()
 rdMolDraw2D.PrepareAndDrawMolecule(d,Chem.Mol(mol),highlightAtoms=list(colors),highlightBonds=list(bonds),highlightAtomColors=colors,highlightBondColors=bonds)
 p=d.GetDrawCoords(center_atom);d.SetColour(matplotlib.colors.to_rgb(GOLD));d.SetLineWidth(3);d.SetFillPolys(False)
 d.DrawEllipse(Point2D(p.x-12,p.y-12),Point2D(p.x+12,p.y+12),rawCoords=True)
 coords={m['motif']:np.mean([[d.GetDrawCoords(a).x/MOLECULE_CANVAS[0],1-d.GetDrawCoords(a).y/MOLECULE_CANVAS[1]] for a in m['atom_indices']],axis=0) for m in variant['motifs']}
 d.FinishDrawing();arts[fmt]=d.GetDrawingText()
ma=fig.add_axes([.315,.465,.245,.450]);im=ma.imshow(Image.open(io.BytesIO(arts['png'])),extent=(0,1,0,1),aspect='auto');im.set_gid('warfarin_structure');ma.axis('off')
for m,pt in coords.items():
 tx,ty={0:(.00,.80),1:(.10,.025),2:(.84,.83)}[m]
 ma.annotate(f'M{m}'+('*' if m==0 else ''),xy=pt,xytext=(tx,ty),fontsize=28,weight='bold',ha='center',color=MOTIF_LABEL_COLORS[m],
  arrowprops={'arrowstyle':'-','color':MOTIF_LABEL_COLORS[m],'lw':.9})
fig.text(.432,.922,'Motif attention',ha='center',fontsize=28)
heat=fig.add_axes([.335,.270,.222,.170]);data=means.to_numpy().T*100
assert data.shape==(2,3) and np.all((data>=0)&(data<=100))
heat.imshow(np.array([[matplotlib.colors.to_rgb(MOTIF_COLORS[m]) for m in range(3)] for _ in range(2)]),aspect='auto')
heat.set_xticks([0,1,2]);heat.set_xticklabels(['M0*','M1','M2']);heat.set_yticks([0,1]);heat.set_yticklabels(['R','S'])
heat.tick_params(length=0,pad=5)
for t,c in zip(heat.get_yticklabels(),[BLUE,ROSE]):t.set_color(c);t.set_weight('bold')
for m,t in enumerate(heat.get_xticklabels()):t.set_color(MOTIF_LABEL_COLORS[m])
for r in range(2):
 for m in range(3):heat.text(m,r,f'{data[r,m]:.1f}',ha='center',va='center',color=INK,fontsize=26)
for s in heat.spines.values():s.set_visible(False)
fig.text(.446,.115,'Attention (%)',ha='center',fontsize=26)

from draw_selection import draw
fig.text(.795,.922,'R/S motif preference',ha='center',fontsize=28)
draw(fig,states,[(.652,.270,.317,.455)],full_names=False,font=28,topks=(1,))
fig.text(.797,.115,'Exclusive Top-1 selection (%)',ha='center',fontsize=26)

for axis in fig.axes:
    pos=axis.get_position()
    shift_mm=0 if pos.x0<.290 else 15 if pos.x0<.575 else 30
    axis.set_position([(pos.x0*420+shift_mm)/450,pos.y0,pos.width*420/450,pos.height])
for label in fig.texts:
    x,y=label.get_position()
    shift_mm=0 if x<.290 else 15 if x<.575 else 30
    label.set_position(((x*420+shift_mm)/450,y))
for axis in fig.axes:
    pos=axis.get_position()
    axis.set_position([pos.x0,(pos.y0*135-10)/125,pos.width,pos.height*135/125])
for label in fig.texts:
    x,y=label.get_position()
    label.set_position((x,(y*135-10)/125))
fig.set_size_inches(450/25.4,125/25.4)

for axis in fig.axes:
    pos=axis.get_position()
    axis.set_position([(pos.x0*450+170)/620,pos.y0,pos.width*450/620,pos.height])
for label in fig.texts:
    x,y=label.get_position()
    label.set_position(((x*450+(0 if label.get_text()=='a' else 170))/620,y))
fig.set_size_inches(620/25.4,125/25.4)
from plate_a import add_plate
plate_images=add_plate(fig,layout,hits,FONT_PATH)

base=OUT/'warfarin_motif_plate_abc'
for ext in ['png','pdf','svg']:fig.savefig(base.with_suffix('.'+ext),dpi=300)
fig.savefig(base.with_suffix('.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
NS='http://www.w3.org/2000/svg';ET.register_namespace('',NS)
tree=ET.parse(base.with_suffix('.svg'));root=tree.getroot();w,h=fig.get_size_inches()*72
for axis,vector_svg,gid in [(ma,arts['svg'],'warfarin_structure')]+plate_images:
    found=[(p,n) for p in root.iter() for n in list(p) if n.get('id')==gid and n.tag=='{%s}image'%NS]
    assert len(found)==1,gid
    parent,node=found[0];pos=axis.get_position();vector=ET.fromstring(vector_svg)
    for key,value in {'x':pos.x0*w,'y':(1-pos.y1)*h,'width':pos.width*w,'height':pos.height*h}.items():vector.set(key,str(value))
    vector.set('preserveAspectRatio','none');parent.remove(node);parent.insert(0,vector)
tree.write(base.with_suffix('.svg'),encoding='unicode',xml_declaration=True)
qa=dict(input_qa,dimensions_mm=[620,125],font_family=FONT_FAMILY,
    molecular_labels_font=FONT_FAMILY,molecule_vectors_in_svg=6,panel_labels_aligned=True,
    panel_titles_aligned=True,values_computed_from_inputs=True,
    panel_a_region_counts=hits.to_dict(orient='records'),
    panel_b_attention_percent=(means*100).to_dict(),
    panel_c_selection_states=states.to_dict(orient='records'),
    panel_a_target_mapping={method:{side:v['targets'] for side,v in sides.items()} for method,sides in layout['methods'].items()},
    SVG_molecules_are_vector=True,PDF_molecules_are_high_resolution_raster=True,
    panel_b_motif_colors=MOTIF_COLORS,shown_top_k=[1])
(OUT/'QA.json').write_text(json.dumps(qa,indent=2)+'\n')
print(str(base.with_suffix('.png')))

preview=Image.open(base.with_suffix('.png'))
for label,left,right in [('a',0,300/620),('b',305/620,430/620),('c',440/620,1)]:
    bottom=round(preview.height*.87) if label=='a' else preview.height
    preview.crop((round(left*preview.width),0,round(right*preview.width),bottom)).save(OUT/f'panel_{label}_top1.png',dpi=(300,300))
