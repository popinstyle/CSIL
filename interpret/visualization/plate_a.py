
import io
import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

INK='#26323D'
M0='#D8AC60'
M2='#A99ACB'
REF='#9BABB9'
KETONE_SMARTS='[C;X3](=O)-[CH2]'
BENZENE_SMARTS='c1ccccc1'
CONTEXT_KETONE_SMARTS='[#6]-[C;X3:1](=[O:2])-[CH2:3]-[CH;X4]'
CONTEXT_BENZENE_SMARTS='c1c(O)[c:1]2[c:2][c:3][c:4][c:5][c:6]2oc1=O'
BODY_SHIFT=-.055


def _molecule(smiles, atom_groups, font_path, remove_stereo=False):
    mol=Chem.MolFromSmiles(smiles)
    assert mol is not None
    if remove_stereo:
        Chem.RemoveStereochemistry(mol)
    rdDepictor.Compute2DCoords(mol)
    color={a:matplotlib.colors.to_rgb(hue) for indices,hue in atom_groups for a in indices}
    bond_colors={}
    for bond in mol.GetBonds():
        a,b=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if a in color and b in color and color[a]==color[b]:
            bond_colors[bond.GetIdx()]=color[a]
    result={}
    for fmt,cls in [('png',rdMolDraw2D.MolDraw2DCairo),('svg',rdMolDraw2D.MolDraw2DSVG)]:
        drawer=cls(800,460)
        options=drawer.drawOptions()
        options.padding=.06
        options.bondLineWidth=2.8
        options.fixedFontSize=51
        options.fontFile=font_path
        options.useBWAtomPalette()
        rdMolDraw2D.PrepareAndDrawMolecule(drawer,mol,highlightAtoms=list(color),highlightBonds=list(bond_colors),
            highlightAtomColors=color,highlightBondColors=bond_colors)
        drawer.FinishDrawing()
        result[fmt]=drawer.GetDrawingText()
    return result


def add_plate(fig, layout, summary, font_path):
    
    variants=layout['methods']['CSIL']
    n=int(summary.n_pairs.iloc[0])
    def caption(method, side):
        row=summary[(summary.method==method)&(summary.drug==side+'-warfarin')].iloc[0]
        def number(value):
            return str(int(round(value))) if abs(value-round(value))<1e-8 else f'{value:.2f}'
        return tuple([side+'-warfarin']+[f'{number(row[key])}/{n}' for key in ['ketone','fused_benzene','total']])
    def highlighted(method, side):
        groups=[]
        for item in layout['methods'][method][side]['displayed_motifs']:
            hue=M0 if 'ketone' in item['targets'] else M2 if 'fused_benzene' in item['targets'] else REF
            groups.append((item['atom_indices'],hue))
        return groups

    fig.text(150/620,.916,'Top-1 target coverage',ha='center',fontsize=28,color=INK)
    fig.text(41.5/620,.835+BODY_SHIFT,'Target-region SMARTS',ha='center',fontsize=23,color=INK)
    fig.text(126/620,.835+BODY_SHIFT,'MeTDDI',ha='center',fontsize=27,color=INK)
    fig.text(238/620,.835+BODY_SHIFT,'CSIL',ha='center',fontsize=27,color=INK)

    cards=[
      (11,61,'CSIL','R',[(variants['R']['targets']['ketone'],M0),(variants['R']['targets']['fused_benzene'],M2)],None),
      (75,49,'MeTDDI','R',highlighted('MeTDDI','R'),caption('MeTDDI','R')),
      (128,49,'MeTDDI','S',highlighted('MeTDDI','S'),caption('MeTDDI','S')),
      (187,49,'CSIL','R',highlighted('CSIL','R'),caption('CSIL','R')),
      (240,49,'CSIL','S',highlighted('CSIL','S'),caption('CSIL','S')),
    ]
    images=[]
    for i,(x,w,method,short,groups,captions) in enumerate(cards):
        art=_molecule(layout['methods'][method][short]['smiles'],groups,font_path,remove_stereo=(i==0))
        gid=f'plate_{i}'
        y=(.485 if i==0 else .525)+BODY_SHIFT
        h=.32 if i==0 else .26
        ax=fig.add_axes([x/620,y,w/620,h]);ax.axis('off')
        im=ax.imshow(Image.open(io.BytesIO(art['png'])),extent=(0,1,0,1),aspect='auto')
        im.set_gid(gid)
        images.append((ax,art['svg'],gid))
        center=(x+w/2)/620
        if i==0:
            fig.text(center,.427+BODY_SHIFT,'Shared R/S targets',ha='center',fontsize=22,color=INK)
            fig.text(center,.350+BODY_SHIFT,KETONE_SMARTS,ha='center',fontsize=22,color='#A36B1D')
            fig.text(center,.288+BODY_SHIFT,BENZENE_SMARTS,ha='center',fontsize=22,color='#6D5A91')
            fig.text(center,.227+BODY_SHIFT,'Total',ha='center',fontsize=22,color=INK,weight='bold')
            continue
        fig.text(center,.421+BODY_SHIFT,captions[0],ha='center',fontsize=22,color=INK)
        fig.text(center,.350+BODY_SHIFT,captions[1],ha='center',fontsize=22,color='#A36B1D')
        fig.text(center,.288+BODY_SHIFT,captions[2],ha='center',fontsize=22,color='#6D5A91')
        fig.text(center,.227+BODY_SHIFT,captions[3],ha='center',fontsize=22,color=INK,weight='bold')
    return images
