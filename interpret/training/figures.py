
import io
import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'axes.spines.right': False, 'axes.spines.top': False})
NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
R_COLOR, S_COLOR = '#4875A6', '#C18A66'


def _embedded_svg(content, x, y, width, height):
    node = ET.fromstring(content)
    node.set('x', str(x)); node.set('y', str(y))
    node.set('width', str(width)); node.set('height', str(height))
    return node


def _molecule(mol, variant, scores, center, kind):
    drawer = (rdMolDraw2D.MolDraw2DSVG if kind == 'svg' else rdMolDraw2D.MolDraw2DCairo)(680, 330)
    drawer.drawOptions().padding = .09
    drawer.drawOptions().baseFontSize = .65
    mol = Chem.Mol(mol)
    mol.GetAtomWithIdx(center).SetProp('atomNote', mol.GetAtomWithIdx(center).GetProp('_CIPCode'))
    colors = {a: tuple(plt.get_cmap('Blues')(float(scores[m['motif']]))[:3])
              for m in variant['motifs'] for a in m['atom_indices']}
    membership = {a: m['motif'] for m in variant['motifs'] for a in m['atom_indices']}
    bonds = {b.GetIdx(): colors[b.GetBeginAtomIdx()] for b in mol.GetBonds()
             if membership[b.GetBeginAtomIdx()] == membership[b.GetEndAtomIdx()]}
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(colors), highlightBonds=list(bonds),
                                     highlightAtomColors=colors, highlightBondColors=bonds)
    point = drawer.GetDrawCoords(center)
    drawer.SetColour((.72, .42, .08)); drawer.SetLineWidth(3)
    drawer.SetFillPolys(False)
    drawer.DrawEllipse(Point2D(point.x - 13, point.y - 13), Point2D(point.x + 13, point.y + 13), rawCoords=True)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_pair(data, path, epoch):
    r, s = Chem.MolFromSmiles(data['R_variant']['smiles']), Chem.MolFromSmiles(data['S_variant']['smiles'])
    rdDepictor.Compute2DCoords(r)
    s.RemoveAllConformers(); s.AddConformer(Chem.Conformer(r.GetConformer()), assignId=True)
    drawings = {}
    for name, mol in (('R', r), ('S', s)):
        for fmt in ('svg', 'png'):
            drawings[(name, fmt)] = _molecule(mol, data[name + '_variant'], data['attention_' + name], data['center_atom'], fmt)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 3.25), layout='constrained')
    x = np.arange(len(data['attention_R']))
    labels = ['M%d%s' % (i, '*' if i == data['center_motif'] else '') for i in x]
    axes[0].bar(x - .19, data['attention_R'], .38, color=R_COLOR, label='R')
    axes[0].bar(x + .19, data['attention_S'], .38, color=S_COLOR, label='S')
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel='Ordinary motif attention share', title='a   Paired attention at fixed C')
    axes[0].legend(frameon=False)
    coupling = np.asarray(data['coupling'])
    axes[1].bar(x, coupling, color=[R_COLOR if v >= 0 else S_COLOR for v in coupling])
    axes[1].axhline(0, color='#666666', lw=.7)
    axes[1].set(xticks=x, xticklabels=labels, ylabel='Signed interaction (target logit)', title='b   Motif x center representation intervention')
    if np.max(np.abs(coupling)) < 1e-8:
        axes[1].set_ylim(-1e-8, 1e-8)
    chart_png, chart_svg = io.BytesIO(), io.StringIO()
    fig.savefig(chart_png, format='png', dpi=100)
    fig.savefig(chart_svg, format='svg')
    plt.close(fig)
    width, height = 1400, 870
    root = ET.Element('{%s}svg' % NS, width=str(width), height=str(height), viewBox='0 0 %d %d' % (width, height))
    ET.SubElement(root, '{%s}rect' % NS, width='100%', height='100%', fill='white')
    canvas = Image.new('RGB', (width, height), 'white')
    pen = ImageDraw.Draw(canvas)
    font_path = font_manager.findfont('DejaVu Sans')
    def text(x, y, value, size=17):
        el = ET.SubElement(root, '{%s}text' % NS, x=str(x), y=str(y + size),
                           attrib={'font-family': 'DejaVu Sans', 'font-size': str(size), 'fill': '#222222'})
        el.text = value
        pen.text((x, y), value, font=ImageFont.truetype(font_path, size), fill='#222222')
    prefix = 'QA ONLY | ' if data.get('smoke_test_only') else ''
    text(22, 12, prefix + '%s | C: %s | epoch %d' % (data['family'], data['fixed_drug_id'], epoch), 21)
    text(22, 43, 'Unit: %s | common target class: %d | matched mirror ensembles' % (data['unit_id'], data['target_class']), 15)
    text(22, 76, data['R_name'] + ' (R)', 20)
    text(718, 76, data['S_name'] + ' (S)', 20)
    for name, offset in (('R', 20), ('S', 710)):
        root.append(_embedded_svg(drawings[(name, 'svg')], offset, 108, 680, 330))
        canvas.paste(Image.open(io.BytesIO(drawings[(name, 'png')])), (offset, 108))
    root.append(_embedded_svg(chart_svg.getvalue(), 20, 460, 1360, 325))
    canvas.paste(Image.open(chart_png).convert('RGB'), (20, 460))
    effect = data['center_result']['controlled_logit_R_minus_S']
    text(22, 438, 'Center R-S logit effect: %.5g | * = center-containing motif | gold circle = structural center' % effect, 15)
    text(22, 804, 'Blue scale: motif attention 0-1. Atom colors inherit motif scores; they are not atom attribution.', 15)
    text(22, 831, 'Both reference ensembles averaged per C. Masking tests model representations; no enzyme mechanism is inferred.', 15)
    path.with_suffix('.svg').write_text(ET.tostring(root, encoding='unicode'))
    canvas.save(path.with_suffix('.png'))
    path.with_suffix('.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def render_all(pairs, statistics, directory, epoch):
    directory = Path(directory)
    index = []
    for pair in pairs:
        name = pair['unit_id']
        if Path(name).name != name:
            raise ValueError('Unsafe figure identifier')
        render_pair(pair, directory / name, epoch)
        index.append('<li><a href="%s.svg">%s — C %s</a> · <a href="%s.json">source data</a></li>' %
                     tuple(map(escape, (name, pair['family'], pair['fixed_drug_id'], name))))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout='constrained')
    families = ['warfarin', 'niguldipine']
    rng = np.random.default_rng(0)
    for ax, metric, title in zip(axes, ['controlled_logit_R_minus_S', 'mean_absolute_center_logit_effect'],
                                  ['Signed center effect', 'Absolute center sensitivity']):
        labels = []
        for i, family in enumerate(families):
            values = [p['center_result'][metric] for p in pairs if p['family'] == family]
            ax.scatter(i + rng.uniform(-.10, .10, len(values)), values, s=9, color=R_COLOR, alpha=.5)
            stat = next(s for s in statistics if s['family'] == family and s['region'] == 'center' and s['metric'] == metric)
            ax.plot([i - .12, i + .12], [stat['mean']] * 2, color='#222222', lw=1.5)
            if stat['ci95_low'] is not None:
                ax.vlines(i, stat['ci95_low'], stat['ci95_high'], color='#222222', lw=1.2)
            labels.append('%s\nn=%d C groups' % (family, len(values)))
        ax.axhline(0, color='#aaaaaa', lw=.6)
        ax.set(xticks=[0, 1], xticklabels=labels, ylabel='Target logit', title=title)
        ax.tick_params(axis='x', labelsize=8)
    for fmt in ('svg', 'pdf', 'png'):
        fig.savefig(directory / ('cohort_summary.' + fmt), dpi=300)
    plt.close(fig)
    (directory / 'index.html').write_text('<!doctype html><html><meta charset="utf-8"><title>Motif and center interventions</title><body><h1>Epoch %d</h1><p>Fresh model forwards. Dots represent common-C groups. Summary lines show means and paired-group bootstrap 95%% intervals. No atom attribution or enzyme mechanism claim.</p><img src="cohort_summary.svg" width="850"><ul>%s</ul></body></html>' % (epoch, '\n'.join(index)))
