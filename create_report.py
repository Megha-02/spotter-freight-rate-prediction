from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT=Path(__file__).resolve().parent
metrics=json.loads((ROOT/'outputs/validation_metrics.json').read_text())
train=pd.read_csv(ROOT/'data/train_test.csv')
val=pd.read_csv(ROOT/'data/validation.csv')
dec=pd.read_csv(ROOT/'outputs/december_predictions.csv')
imp=pd.read_csv(ROOT/'outputs/feature_importance.csv').head(10).sort_values('importance')
# Feature importance figure
fig,ax=plt.subplots(figsize=(7.2,3.4),dpi=180)
ax.barh(imp.feature,imp.importance)
ax.set_xlabel('CatBoost feature importance (%)')
ax.set_title('Top 10 model features')
ax.grid(axis='x',alpha=.25)
fig.tight_layout(); fig.savefig(ROOT/'scorer_results/feature_importance.png',bbox_inches='tight'); plt.close(fig)

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Sub',parent=styles['Normal'],fontSize=9,leading=13,textColor=colors.HexColor('#425466')))
styles.add(ParagraphStyle(name='H1x',parent=styles['Heading1'],fontSize=19,leading=23,textColor=colors.HexColor('#073B4C'),spaceAfter=8))
styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],fontSize=12,leading=15,textColor=colors.HexColor('#064A56'),spaceBefore=9,spaceAfter=5))
styles.add(ParagraphStyle(name='Bodyx',parent=styles['BodyText'],fontSize=9,leading=13,spaceAfter=6))
styles.add(ParagraphStyle(name='Smallx',parent=styles['BodyText'],fontSize=8,leading=10,textColor=colors.HexColor('#425466')))

out=ROOT/'report.pdf'
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=15*mm,bottomMargin=15*mm)
story=[]
story += [Paragraph('Freight Rate Prediction',styles['H1x']),Paragraph('Machine Learning Engineer Assessment | Technical approach and validation report',styles['Sub']),Spacer(1,5*mm)]
story += [Paragraph('Executive summary',styles['H2x']),Paragraph('A leakage-safe CatBoost regression model was trained on 48,000 labelled loads from January–October 2025. Two chronological validation folds were used to estimate performance on future periods. The final model was refit on all labelled rows and used to generate 12,000 required validation predictions and 31 fixed December scenario predictions.',styles['Bodyx'])]
# key stats
summary=[['Development rows','48,000','Unseen prediction rows','12,000'],['Development dates','2025-01-01 to 2025-10-31','Scoring dates','2025-11-01 to 2025-12-31'],['December scenario rows','31','Target','posted_rate (USD)']]
t=Table(summary,colWidths=[35*mm,52*mm,38*mm,52*mm])
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#F1F6F7')),('TEXTCOLOR',(0,0),(-1,-1),colors.HexColor('#173B43')),('FONTNAME',(0,0),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D5E0E3')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [t,Paragraph('Data exploration and quality',styles['H2x']),Paragraph(f'The training target is complete and strictly positive (mean ${train.posted_rate.mean():,.2f}; median ${train.posted_rate.median():,.2f}; range ${train.posted_rate.min():,.2f}–${train.posted_rate.max():,.2f}). Training data contains {int(train.weight.isna().sum())} missing weight values ({train.weight.isna().mean()*100:.2f}%) and {int(train.market_index.isna().sum())} missing market-index values ({train.market_index.isna().mean()*100:.2f}%). The unseen validation data contains {int(val.weight.isna().sum())} missing weights and {int(val.market_index.isna().sum())} missing market-index values. There are no missing target values or duplicate training load IDs.',styles['Bodyx'])]
story += [Paragraph('The equipment mix is Dry Van (27,202 rows), Reefer (12,045) and Flatbed (8,753). Pickup and delivery each contain 64 distinct city names in the labelled data. The target is strongly right-skewed, so MAE and WAPE are included alongside RMSE and R².',styles['Bodyx'])]
story += [Paragraph('Feature and serving considerations',styles['H2x']),Paragraph('Features include operational distance, great-circle distance derived from coordinates, origin/destination/equipment categories, weight, route identifiers and calendar variables. The target (posted_rate) and identifier (load_id) are explicitly excluded from the feature matrix. Numeric missing weights are retained for CatBoost native handling; categorical nulls use a sentinel.',styles['Bodyx'])]
story += [Paragraph('The December scenario file does not contain coordinates, market_index or quote_signal. To avoid train/serve skew, market_index and quote_signal are excluded from all model fits. December coordinates are recovered from a deterministic city-to-coordinate lookup built from the labelled data; the scenario cities Lexington and Fort Wayne are represented in that data.',styles['Bodyx'])]
story += [PageBreak(),Paragraph('Validation methodology',styles['H1x']),Paragraph('A chronological walk-forward strategy was selected because the intended deployment is prediction on future loads. No random row split was used. Each fold trains only on dates strictly earlier than its validation window.',styles['Bodyx'])]
rows=[['Fold','Train period','Validation period','Train rows','Valid rows','Best iter.','MAE','RMSE','R²','WAPE']]
for m in metrics:
    fold=m['fold']
    trainperiod='Jan–Jun' if fold.startswith('Jan-Jun') else 'Jan–Aug'
    validperiod='Jul–Aug' if fold.startswith('Jan-Jun') else 'Sep–Oct'
    rows.append([fold,trainperiod,validperiod,f"{m['train_rows']:,}",f"{m['validation_rows']:,}",str(m['best_iteration']),f"${m['mae']:,.2f}",f"${m['rmse']:,.2f}",f"{m['r2']:.3f}",f"{m['wape_pct']:.2f}%"])
t=Table(rows,colWidths=[35*mm,18*mm,21*mm,17*mm,17*mm,15*mm,17*mm,18*mm,12*mm,16*mm],repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#064A56')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),6.5),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D5E0E3')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F8F8')]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [t,Spacer(1,3*mm),Paragraph('Model choice',styles['H2x']),Paragraph('CatBoost Regressor was selected for its native categorical-feature support, nonlinear modelling capacity and native handling of missing numeric values. The model uses MAE as its training objective, depth 6, learning rate 0.05, L2 regularization 5 and random seed 42. The final model is trained on all 48,000 labelled rows for 330 iterations.',styles['Bodyx']),Image(str(ROOT/'scorer_results/feature_importance.png'),width=165*mm,height=78*mm),Paragraph('Distance and great-circle distance dominate feature importance, followed by equipment. Feature importance is a model diagnostic, not a causal explanation.',styles['Smallx'])]
story += [PageBreak(),Paragraph('December 2025 scenario forecast',styles['H1x']),Paragraph('The provided scorer validated all 12,000 final predictions and all 31 December rows. The chart below is generated by the supplied-style scoring script from the completed December input file. Only date changes across the scenario rows; pickup, delivery, distance, equipment and weight remain fixed.',styles['Bodyx']),Image(str(ROOT/'scorer_results/candidate_december.png'),width=174*mm,height=86*mm)]
story += [Paragraph(f'December predicted rates range from ${dec.predicted_rate.min():,.2f} to ${dec.predicted_rate.max():,.2f}, with a mean of ${dec.predicted_rate.mean():,.2f}. Historical support exists for this lane: the labelled data contains {(train.pickup.eq("Lexington") & train.delivery.eq("Fort Wayne") & train.equipment.eq("Dry Van")).sum()} prior Dry Van loads on the exact Lexington–Fort Wayne route. The forecast remains a model estimate, not a guaranteed market quote.',styles['Bodyx'])]
story += [Paragraph('Limitations and interpretation',styles['H2x']),Paragraph('The assessment does not provide ground-truth labels for the 12,000 unseen loads, so their final error cannot be calculated locally; Spotter will calculate the official submission metric. Validation scores are historical estimates and can differ from November–December performance due to market drift, route mix and outliers. RMSE is materially higher than MAE, indicating that large residuals on expensive loads remain an area to monitor.',styles['Bodyx']),Paragraph('Reproducibility: install requirements.txt, then run train.py followed by score.py as documented in README.md. The model artifact, feature importance, validation metrics, prediction CSV and December chart are included in the submission bundle.',styles['Smallx'])]

def footer(canvas,doc):
    canvas.saveState(); canvas.setFont('Helvetica',8); canvas.setFillColor(colors.HexColor('#60747A'))
    canvas.drawString(17*mm,8*mm,'Spotter Freight Rate Prediction | Technical Assessment')
    canvas.drawRightString(A4[0]-17*mm,8*mm,f'Page {doc.page}')
    canvas.restoreState()
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
