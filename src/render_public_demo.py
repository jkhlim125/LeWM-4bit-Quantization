"""English public-demo compositor. Uses recorded pixels/states only; no models.
Keeps historical evaluations separate from selected illustrative trajectories.
"""
from __future__ import annotations
import argparse, json, math, subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor
from render_showcase import Episode, Panel, read_json, sha256, validate_pairing

ROOT=Path(__file__).resolve().parents[1]
FONT='/System/Library/Fonts/HelveticaNeue.ttc'
BG='#121418';CARD='#1c2027';INK='#eff2f6';MUTED='#a7b0bf';GRID='#353c48'
GRAY='#929aa8';BLUE='#338ced';ORANGE='#e76624';TEAL='#00a88a';YELLOW='#e8ab42'
GREEN='#26ce8c';RED='#ff6b70'
W,H=1920,1080
@dataclass(frozen=True)
class Spec:
    name:str;kind:str;title:str;subtitle:str;index:int;panels:tuple;colors:tuple;speed:float;reason:str;notes:tuple

def P(run,cid,title,detail):return Panel(run,cid,title,detail)
FP=P('precision_pusht_fp','pusht_fp','Original precision','FP reference')
SPECS=[
 Spec('01_task','pusht','Push the block. Match the goal.','A learned world model scores candidate actions; the planner executes the chosen action.',0,(FP,),(GRAY,),.5,'Retained original task illustration at index 0.',('Match the gray block','and the blue manipulator.','The green T is a native','environment marker.')),
 Spec('02_precision','pusht','Same model. Four-bit precision. Different outcomes.','Whole-model fake quantization: min/max and percentile ranges compared from the same start.',16,(FP,P('precision_pusht_all_minmax','pusht_all_minmax','W4A4 / min-max','Whole model'),P('precision_pusht_all_p999','pusht_all_p999','W4A4 / percentile','Whole model / p99.9')),(GRAY,ORANGE,TEAL),.5,'Post-capture illustrative selection: index 16 shows different outcomes; all recorded candidates retained.',('One recorded example.','The min/max run fails;','FP and percentile finish.','All candidates are retained.')),
 Spec('03_intervention','pusht','Erase small negatives. Restore them.','Top row: reference range. Bottom row: wide range. Only the stated intervention changes within each row.',0,(P('intervention_pusht_predictor_fixed','pusht_predictor_fixed','Reference range','Predictor W4A4'),P('intervention_pusht_predictor_negzero','pusht_predictor_negzero','Reference + erase negatives','adaLN input: negative values set to zero'),P('intervention_pusht_collapsed','pusht_collapsed','Wide range','Predictor W4A4 / c4_7'),P('intervention_pusht_collapsed_negfp','pusht_collapsed_negfp','Wide + restore negatives','adaLN input: negatives kept in FP')),(BLUE,ORANGE,YELLOW,TEAL),.5,'Retained index 0 intervention illustration.',('Two controlled comparisons.','Erase negatives in row 1.','Restore negatives in row 2.','The two ranges differ.')),
 Spec('04_countercase','tworoom','The same intervention does not always cause failure.','TwoRoom / Predictor W4A4 / fixed upper bound 7.12 / 30 CEM iterations.',0,(P('countercase_tworoom_fixedclip','tworoom_fixedclip','Reference range','Negative values retained'),P('countercase_tworoom_fixedclip_negzero','tworoom_fixedclip_negzero','Erase negatives','Same range / same start and goal')),(BLUE,ORANGE),1.,'Retained index 0 counterexample; both runs succeed.',('Move the red agent','through the opening','to the recorded goal.','Both shown runs succeed.')),
 Spec('05_reacher','reacher','Visual encoder quantization: loss and recovery.','Reacher / match two target joint angles / same start, goal, and planning settings.',33,(P('reacher_reacher_fp','reacher_fp','Original precision','FP reference'),P('reacher_reacher_encoder','reacher_encoder','Encoder W4A4','Visual encoder quantized'),P('reacher_reacher_ecal','reacher_ecal','Calibrated encoder','Encoder calibration / W4A4')),(GRAY,ORANGE,TEAL),.1,'Post-capture illustrative selection: index 33 shows encoder failure and calibrated success; all candidates retained.',('Match the target pose.','Both joints must be','within 0.05 rad of goal.','Commands are joint torques.')),
]

# Preserve exact original labels/settings as provenance; display names are public aliases.
TECHNICAL_SPECS={s.name:asdict(s) for s in SPECS}
def readable_specs():
 result=[]
 for s in SPECS:
  panels=list(s.panels);title=s.title;subtitle=s.subtitle;notes=s.notes;colors=s.colors
  if s.name=='01_task':
   subtitle='Match the gray block and blue pusher to the pink goal outline and ring.'
   notes=('Pink outline + ring:', 'the actual evaluation goal.', 'Match both the block', 'and the blue pusher.')
  elif s.name=='02_precision':
   title='Four-bit precision: the range changes the outcome.'
   subtitle='Same model, start, and goal. Only the precision and rounding range change.'
   names=[('Original model','Original precision'),('4-bit / full range','Whole model / full observed range'),('4-bit / trimmed range','Whole model / extreme values trimmed')]
   panels=[Panel(p.run,p.condition,*n) for p,n in zip(panels,names)]
   notes=('Pink = actual goal.', 'Full-range rounding fails.', 'Trimming extreme values', 'succeeds in this example.')
  elif s.name=='03_intervention':
   title='Small negative inputs can change behavior.'
   subtitle='Wide 4-bit rounding can erase small negative inputs; keeping negative inputs at original precision helps recover behavior here.'
   names=[('Keep small negatives','4-bit prediction model / reference range'),('Set negatives to zero','Only negative values at one input changed'),('Wide rounding range','Small negatives round to zero'),('Restore only negatives','Those values use original precision')]
   panels=[Panel(p.run,p.condition,*n) for p,n in zip(panels,names)]
   colors=('#42a5ff','#ff8b5b','#b58af7','#32d6b0')
   notes=('Wide 4-bit range:', 'small negatives -> zero.', 'Restore those values', 'in original precision.')
  elif s.name=='04_countercase':
   subtitle='TwoRoom: keep the setup fixed and remove the same negative model inputs.'
  elif s.name=='05_reacher':
   subtitle='Same starting pose and goal; change only the part of the model that processes images.'
   names=[('Original model','Original precision'),('4-bit image encoder','Image-processing part at lower precision'),('Calibrated image encoder','Adjusted to match original model features')]
   panels=[Panel(p.run,p.condition,*n) for p,n in zip(panels,names)]
  result.append(Spec(s.name,s.kind,title,subtitle,s.index,tuple(panels),tuple(colors),s.speed,s.reason,tuple(notes)))
 return result
SPECS=readable_specs()

def flat(z,key):return np.asarray(z[key],dtype=float).reshape(-1)
class Telemetry:
 def __init__(self,ep,kind):
  self.ep=ep;self.kind=kind;self.states=[]
  base=ep.run/f'episode_{ep.index:03d}'
  with np.load(base/'initial_physical.npz') as z:
   initial=flat(z,'physics_qpos' if kind=='reacher' else 'env_observation')
   physical_goal=flat(z,'target_qpos') if kind=='reacher' else (initial[2:4].copy() if kind=='tworoom' else None)
  with np.load(base/'goal.npz') as z:
   self.goal=flat(z,'goal_state') if kind=='pusht' else (physical_goal if physical_goal is not None else flat(z,'goal_pos_agent'))
  for i,row in enumerate(ep.rows):
   if i==0:s=initial
   else:
    with np.load(ep.run/row['state_path']) as z:s=flat(z,'qpos' if kind=='reacher' else ('observation' if kind=='tworoom' else 'state'))
   self.states.append(s.copy())
  self.xy=np.asarray([s[:2] for s in self.states])
  if kind=='pusht':
   self.errors=np.asarray([np.linalg.norm(s[:4]-self.goal[:4]) for s in self.states]);self.threshold=20.;self.unit='sim px'
   self.angles=np.asarray([math.degrees(abs((s[4]-self.goal[4]+math.pi)%(2*math.pi)-math.pi)) for s in self.states])
   self.target=self.goal[:2]
  elif kind=='tworoom':
   self.errors=np.linalg.norm(self.xy-self.goal[:2],axis=1);self.threshold=16.;self.unit='sim px';self.target=self.goal[:2]
  else:
   # Environment uses raw absolute joint differences, not wrapped angles.
   self.errors=np.max(np.abs(self.xy-self.goal[:2]),axis=1);self.threshold=.05;self.unit='rad';self.target=self.goal[:2]
 def audit(self):
  return dict(initial_state_source='initial_physical.npz after callbacks',post_step_source='trace state_path observations',
              error_formula={'pusht':'L2 norm of agent+block XY error (4 coordinates); block angle is a separate requirement',
                             'tworoom':'L2 norm of actual agent XY minus fixed post-callback target XY',
                             'reacher':'max absolute raw joint-angle difference (no wrapping)'}[self.kind],
              units=self.unit,threshold=self.threshold,task_success_from='recorded environment outcome; no new success classification',
              action_overlay='last normalized action; arrows in 2D plots show direction at previous state with fixed display length, not displacement; Reacher uses torque bars only',
              initial_error=float(self.errors[0]),final_error=float(self.errors[-1]),
              goal=self.goal.tolist(),initial_physics_vs_policy_frame='frame 0 is dataset policy input; telemetry starts at callback-restored physics')

class Composer:
 def __init__(self,spec,eps):
  self.s=spec;self.eps=eps;self.ts=[Telemetry(e,spec.kind) for e in eps];self.fonts={};self.maxstep=max(e.final_step for e in eps)
  self.source_hz=float(eps[0].hz) if eps[0].hz else 8.
  self.plot_bounds=self.bounds()
  self.goal_overlay=None
  if spec.kind=='pusht':
   from pusht_presentation import prepare_goal
   self.goal_overlay=prepare_goal(eps[0].goal)
 def scene(self,e,step):
  pic=e.image(step)
  if self.goal_overlay is not None:
   from pusht_presentation import present
   pic=present(pic,self.goal_overlay)
  return pic
 def goal_image(self):
  return self.goal_overlay.clean_image if self.goal_overlay is not None else self.eps[0].goal
 def font(self,size,bold=False):
  k=(size,bold)
  if k not in self.fonts:self.fonts[k]=ImageFont.truetype(FONT,size,index=1 if bold else 0)
  return self.fonts[k]
 def text(self,d,xy,t,size=22,color=INK,bold=False,width=None):
  while width and d.textbbox((0,0),t,font=self.font(size,bold))[2]>width and size>14:size-=1
  d.text(xy,t,font=self.font(size,bold),fill=color)
 def bounds(self):
  a=np.concatenate([t.xy for t in self.ts]+[self.ts[0].target[None]],axis=0)
  lo=a.min(axis=0);hi=a.max(axis=0);pad=np.maximum((hi-lo)*.18,.08 if self.s.kind=='reacher' else 10.)
  lo-=pad;hi+=pad
  if self.s.kind!='reacher':
   center=(hi+lo)/2;span=hi-lo;span[0]=max(span[0],span[1]*510/284);span[1]=max(span[1],span[0]*284/510);lo=center-span/2;hi=center+span/2
  return (lo[0],hi[0],lo[1],hi[1])
 def point(self,p,box):
  x,y,w,h=box;a,b,c,e=self.plot_bounds
  u=(p[0]-a)/(b-a);v=(p[1]-c)/(e-c)
  return (x+u*w,y+(1-v if self.s.kind=='reacher' else v)*h)
 def arrow(self,d,origin,command,color):
  v=np.asarray(command,dtype=float);norm=np.linalg.norm(v)
  if norm<1e-8:return
  # Fixed display length shows command direction, not distance traveled.
  end=np.asarray(origin)+v/norm*30
  d.line((*origin,*end),fill=color,width=3)
  theta=math.atan2(v[1],v[0])
  for a in [theta+.55,theta-.55]:
   head=end-8*np.array([math.cos(a),math.sin(a)]);d.line((*end,*head),fill=color,width=3)
 def cross(self,d,p,color=INK,r=7):
  x,y=p;d.line((x-r,y,x+r,y),fill=color,width=3);d.line((x,y-r,x,y+r),fill=color,width=3)
 def image(self,im,pic,xy,size):im.paste(pic.resize((size,size),Image.Resampling.LANCZOS),xy)
 def status(self,d,e,step,box):
  x,y,w,h=box;done=step>=e.final_step
  label=('SUCCESS' if e.success else 'FAILED / STEP LIMIT') if done else 'RUNNING'
  color=(GREEN if e.success else RED) if done else MUTED
  d.rounded_rectangle((x,y,x+w,y+h),radius=5,fill=color if done else GRID)
  self.text(d,(x+10,y+6),label,21,BG if done else INK,True,width=w-20)
 def actionbars(self,d,e,step,x,y,w):
  row=e.rows[min(step,e.final_step)];a=row.get('action')
  self.text(d,(x,y),'LAST ACTION [-1, 1]',16,MUTED,True)
  for j,label in enumerate(('joint 1','joint 2') if self.s.kind=='reacher' else ('x','y')):
   yy=y+29+j*32;v=float(a[j]) if a is not None else None
   self.text(d,(x,yy),label,18,MUTED)
   l=x+65;r=x+w-66;c=(l+r)/2
   d.rectangle((l,yy+5,r,yy+17),fill=GRID);d.line((c,yy+1,c,yy+21),fill=MUTED,width=1)
   if v is not None:
    q=c+np.clip(v,-1,1)*(r-l)/2;d.rectangle((min(c,q),yy+5,max(c,q),yy+17),fill=INK)
   self.text(d,(r+10,yy-2),'--' if v is None else f'{v:+.2f}',18,INK)
 def panel(self,im,d,e,t,color,step,box):
  x,y,w,h=box;d.rounded_rectangle((x,y,x+w,y+h),radius=8,fill=CARD)
  d.rectangle((x,y,x+w,y+43),fill=color)
  self.text(d,(x+14,y+8),e.panel.title,25,BG,True,width=w-28)
  self.text(d,(x+14,y+49),e.panel.detail,17,MUTED,width=w-28)
  if h<500:sz=304;ix=x+12;iy=y+83;tx=x+334;ty=y+90;tw=w-350
  elif w>900:sz=714;ix=x+16;iy=y+88;tx=x+766;ty=y+108;tw=w-790
  else:sz=w-64;ix=x+32;iy=y+83;tx=x+16;ty=y+sz+100;tw=w-32
  self.image(im,self.scene(e,step),(ix,iy),sz)
  self.status(d,e,step,(tx,ty,tw,38))
  cur=min(step,e.final_step)
  clock=f'{cur/e.hz:.2f} s' if e.hz else f'step {cur}'
  self.text(d,(tx,ty+49),f'{clock}  /  {e.final_step/e.hz:.2f} s' if e.hz else f'Step {cur} / {e.final_step}',21,MUTED)
  if h>600 and w<900:
   self.text(d,(tx+tw*.54,ty+49),f'Goal error {t.errors[cur]:.1f} {t.unit}',20,INK,width=tw*.46)
   self.actionbars(d,e,step,tx,ty+82,tw)
   return
  self.text(d,(tx,ty+91),'GOAL ERROR',16,MUTED,True)
  self.text(d,(tx,ty+117),f'{t.errors[cur]:.3f} {t.unit}' if self.s.kind=='reacher' else f'{t.errors[cur]:.1f} {t.unit}',29,INK,True)
  if self.s.kind=='pusht':
   self.text(d,(tx,ty+156),f'Block angle: {t.angles[cur]:.1f} deg',19,MUTED)
  else:self.text(d,(tx,ty+156),f'Tolerance: < {t.threshold:g} {t.unit}',19,MUTED)
  self.actionbars(d,e,step,tx,ty+205,tw)
  if w>900:
   for j,line in enumerate(['The blue manipulator pushes the gray block.','Match both to the goal observation on the right.','Position and block angle must satisfy the task.']):
    self.text(d,(tx,ty+354+j*34),line,21,MUTED,width=tw)
 def info_card(self,im,d,box):
  x,y,w,h=box;d.rounded_rectangle((x,y,x+w,y+h),radius=8,fill=CARD)
  self.text(d,(x+24,y+22),'WHAT CHANGES?',26,INK,True)
  lines=({'pusht':['Same start and goal.','Same planner settings.','Only precision / range selection changes.','The shown case is an illustrative example.'],
          'reacher':['Same start, target pose, and planner.','Only the visual encoder condition changes.','Both joints must be within 0.05 rad.','The shown case is an illustrative example.']}[self.s.kind])
  for j,line in enumerate(lines):self.text(d,(x+24,y+82+j*46),line,22,MUTED,width=w-48)

 def sidebar(self,im,d,step):
  x=1332;w=564
  self.text(d,(x,140),'ACTUAL GOAL' if self.s.kind=='pusht' else 'GOAL OBSERVATION',23,INK,True)
  self.image(im,self.goal_image(),(x,181),164)
  for j,line in enumerate(self.s.notes):self.text(d,(x+184,186+j*31),line,21,MUTED,width=w-184)
  self.text(d,(x,361),'JOINT-ANGLE TRAJECTORIES' if self.s.kind=='reacher' else 'MANIPULATOR PATHS' if self.s.kind=='pusht' else 'AGENT PATHS',23,INK,True)
  box=(x+30,410,w-54,284);bx,by,bw,bh=box
  d.rectangle((bx,by,bx+bw,by+bh),outline=GRID,width=2)
  for frac in [.25,.5,.75]:
   d.line((bx+frac*bw,by,bx+frac*bw,by+bh),fill=GRID);d.line((bx,by+frac*bh,bx+bw,by+frac*bh),fill=GRID)
  order=sorted(range(len(self.ts)),key=lambda i:self.ts[i].ep.success) if self.s.name=='03_intervention' else range(len(self.ts))
  for j in order:
   t,col=self.ts[j],self.s.colors[j]
   faint=self.s.name=='03_intervention' and not t.ep.success
   pen=ImageColor.getrgb(col)+(85,) if faint else col
   weight=2 if faint else (6 if self.s.name=='03_intervention' else 4)
   pts=[self.point(p,box) for p in t.xy[:min(step,t.ep.final_step)+1]]
   if len(pts)>1:d.line(pts,fill=pen,width=weight)
   xx,yy=pts[0];d.ellipse((xx-5,yy-5,xx+5,yy+5),outline=INK,width=2)
   xx,yy=pts[-1];d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=pen)
   cur=min(step,t.ep.final_step);command=t.ep.rows[cur].get('action')
   if self.s.kind!='reacher' and cur>0 and command is not None:
    self.arrow(d,self.point(t.xy[cur-1],box),command,pen)
  self.cross(d,self.point(self.ts[0].target,box))
  axis='q1 / q2 [rad]' if self.s.kind=='reacher' else 'x / y [simulator pixels]'
  legend=f'{axis} | ring: start | +: goal' if self.s.kind=='reacher' else 'x/y [sim px] | +: goal | arrow: command direction'
  self.text(d,(x,701),legend,16,MUTED)
  if self.s.name=='03_intervention':self.text(d,(x,721),'Bold: successful runs / faint: unsuccessful runs',15,MUTED)
  for j,(e,c) in enumerate(zip(self.eps,self.s.colors)):
   xx=x+(j%2)*282;yy=742+(j//2)*28;d.rectangle((xx,yy+5,xx+13,yy+18),fill=c)
   self.text(d,(xx+21,yy),e.panel.title,16,INK,width=255)
  self.text(d,(x,816),'GOAL ERROR OVER THE ROLLOUT',20,INK,True)
  cx,cy,cw,ch=x+30,855,w-54,100
  ymax=max(max(t.errors) for t in self.ts)*1.05;ymax=max(ymax,self.ts[0].threshold*1.5)
  d.line((cx,cy,cx,cy+ch,cx+cw,cy+ch),fill=GRID,width=2)
  threshold=self.ts[0].threshold;yy=cy+ch*(1-threshold/ymax)
  for xx in range(cx,int(cx+cw),12):d.line((xx,yy,min(xx+6,cx+cw),yy),fill=MUTED,width=1)
  for j in order:
   t,col=self.ts[j],self.s.colors[j]
   faint=self.s.name=='03_intervention' and not t.ep.success
   pen=ImageColor.getrgb(col)+(85,) if faint else col
   pts=[(cx+i/max(1,self.maxstep)*cw,cy+ch*(1-v/ymax)) for i,v in enumerate(t.errors[:min(step,t.ep.final_step)+1])]
   if len(pts)>1:d.line(pts,fill=pen,width=2 if faint else 4)
  self.text(d,(x,960),f'x: environment step 0-{self.maxstep} / y: 0-{ymax:.2f} {self.ts[0].unit}',15,MUTED)
  note=f'Dashed: {threshold:g} tolerance' + (' / also requires block angle < 20 deg' if self.s.kind=='pusht' else '')
  self.text(d,(x,981),note,14,MUTED,width=w)
 def compact(self,step,chapter=0):
  """A separately designed GIF canvas; no plot, telemetry bars, or tiny detail."""
  if self.s.name not in ('02_precision','03_intervention'):
   return self.render(step).resize((960,540),Image.Resampling.LANCZOS)
  im=Image.new('RGB',(960,540),BG);d=ImageDraw.Draw(im,'RGBA')
  if self.s.name=='02_precision':
   selected=[0,1,2];names=['Original','4-bit / full range','4-bit / trimmed range']
   title='4-bit precision: the range matters.'
   subtitle='Same starting state and goal; compare the outcomes.'
   message='Pink outline + ring = the actual goal to match.'
  else:
   selected=[0,1] if chapter==0 else [2,3]
   names=['Keep negatives','Erase negatives'] if chapter==0 else ['Wide 4-bit range','Restore negatives']
   title='1. Erase small negative inputs.' if chapter==0 else '2. Restore only those inputs.'
   subtitle='Reference range: change only negative inputs.' if chapter==0 else 'Wide range: keep only negative inputs at original precision.'
   message='Erasing small negative inputs breaks behavior here.' if chapter==0 else 'Wide rounding erases tiny negatives; keep negatives at full precision.'
  self.text(d,(20,12),title,34,INK,True,width=920)
  self.text(d,(20,59),subtitle,22,MUTED,width=920)
  n=len(selected);gap=16;cw=(920-gap*(n-1))//n
  for j,(i,name) in enumerate(zip(selected,names)):
   e=self.eps[i];col=self.s.colors[i];x=20+j*(cw+gap)
   d.rounded_rectangle((x,100,x+cw,440),radius=7,fill=CARD)
   d.rectangle((x,100,x+cw,139),fill=col)
   self.text(d,(x+10,106),name,25,BG,True,width=cw-20)
   size=224 if n==3 else 240
   self.image(im,self.scene(e,step),(x+(cw-size)//2,147),size)
   cur=min(step,e.final_step);done=step>=e.final_step
   label=('SUCCESS' if e.success else 'FAILED') if done else 'RUNNING'
   color=(GREEN if e.success else RED) if done else GRID
   d.rounded_rectangle((x+10,397,x+cw-10,432),radius=4,fill=color)
   self.text(d,(x+20,400),label,26,BG if done else INK,True,width=cw-40)
  self.text(d,(20,451),message,23,INK,width=920)
  rates=' | '.join(f'{name}: {self.eps[i].historical_rate:.1f}%' for i,name in zip(selected,names))
  self.text(d,(20,486),'Reference eval (3 seeds x 50): '+rates,20,MUTED,width=920)
  chosen='selected after capture' if self.s.name=='02_precision' else 'fixed recorded example'
  self.text(d,(20,516),f'Illustrative case {self.s.index+1}/50 / {chosen} / {self.s.speed:g}x replay',18,MUTED,width=920)
  return im
 def render(self,step):
  im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im,'RGBA')
  self.text(d,(24,15),'LeWM / FAKE QUANTIZATION STUDY / RECORDED SIMULATOR ROLLOUT',16,TEAL,True)
  self.text(d,(24,44),self.s.title,36,INK,True,width=W-48)
  self.text(d,(24,94),self.s.subtitle,21,MUTED,width=W-48)
  n=len(self.eps)
  for i,(e,t,c) in enumerate(zip(self.eps,self.ts,self.s.colors)):
   box=(24,140,1280,832) if n==1 else ((24+i*648,140,632,845) if n==2 else (24+(i%2)*648,140+(i//2)*424,632,408))
   self.panel(im,d,e,t,c,step,box)
  if n==3:self.info_card(im,d,(672,564,632,408))
  self.sidebar(im,d,step)
  timing=f'{self.s.speed:g}x replay / environment control time' if self.eps[0].hz else '8 environment steps / display second (no physical clock)'
  footer=(f'Initial image: dataset policy input. Telemetry starts from physics after goal restoration. | Illustrative case {self.s.index+1}/50' if step==0 else f'Same start + goal | {timing} | illustrative case {self.s.index+1}/50 | recorded outcomes, not an inference-speed benchmark')
  self.text(d,(24,1005),footer,18,MUTED,width=W-48)
  refs=' / '.join(f'{e.panel.title}: {e.historical_rate:.1f}%' for e in self.eps)
  self.text(d,(24,1037),'Separate reference evaluation (3 seeds x 50 episodes): '+refs,18,MUTED,width=W-48)
  return im

def encode(composer,output,fps):
 import imageio.v2 as imageio
 duration=(composer.maxstep+1)/(composer.source_hz*composer.s.speed)
 motion=math.ceil(duration*fps);intro=round(1.5*fps);outro=round(2*fps)
 with imageio.get_writer(str(output),fps=fps,codec='libx264',macro_block_size=8,ffmpeg_params=['-crf','18','-preset','fast','-threads','1','-movflags','+faststart']) as writer:
  # Cache frames: resampling repeats existing frames, never interpolates states.
  cached={}
  def get(k):
   if k not in cached:cached[k]=np.asarray(composer.render(k))
   return cached[k]
  for _ in range(intro):writer.append_data(get(0))
  for i in range(motion):writer.append_data(get(min(composer.maxstep,int(i/fps*composer.source_hz*composer.s.speed))))
  for _ in range(outro):writer.append_data(get(composer.maxstep))
 return dict(fps=fps,motion_frames=motion,intro_frames=intro,outro_frames=outro,duration_s=(intro+motion+outro)/fps)

def encode_compact_gif(composer,out):
 import imageio.v2 as imageio
 gif=out/f'{composer.s.name}.gif'
 if composer.s.name not in ('02_precision','03_intervention'):
  subprocess.run(['/opt/homebrew/bin/ffmpeg','-v','error','-n','-i',str(out/f'{composer.s.name}.mp4'),'-threads','1','-filter_complex_threads','1','-filter_complex','fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3','-loop','0',str(gif)],check=True)
  duration=(composer.maxstep+1)/(composer.source_hz*composer.s.speed)+3.5
  return dict(layout='full interface, minimal edits for secondary clip',dimensions=[960,540],fps=10,duration_s=round(math.ceil(duration*20)/20,3),chapters=1)
 fps=10;intro=15;outro=20;motion=math.ceil((composer.maxstep+1)/(composer.source_hz*composer.s.speed)*fps)
 chapters=2 if composer.s.name=='03_intervention' else 1
 source_dir=out/'gif-sources';source_dir.mkdir(exist_ok=True);source=source_dir/f'{composer.s.name}.mp4'
 with imageio.get_writer(str(source),fps=fps,codec='libx264',macro_block_size=4,ffmpeg_params=['-crf','18','-preset','fast','-threads','1']) as writer:
  for chapter in range(chapters):
   cache={}
   def get(k):
    if k not in cache:cache[k]=np.asarray(composer.compact(k,chapter))
    return cache[k]
   for _ in range(intro):writer.append_data(get(0))
   for j in range(motion):writer.append_data(get(min(composer.maxstep,int(j/fps*composer.source_hz*composer.s.speed))))
   for _ in range(outro):writer.append_data(get(composer.maxstep))
 subprocess.run(['/opt/homebrew/bin/ffmpeg','-v','error','-n','-i',str(source),'-threads','1','-filter_complex_threads','1','-filter_complex','split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3','-loop','0',str(gif)],check=True)
 return dict(layout='dedicated compact GIF; two sequential paired comparisons' if chapters==2 else 'dedicated three-condition compact GIF',dimensions=[960,540],fps=fps,duration_s=(intro+motion+outro)/fps*chapters,frames=(intro+motion+outro)*chapters,chapters=chapters,chapter_conditions=[[0,1],[2,3]] if chapters==2 else [[0,1,2]],source=str(source.relative_to(out)),notes='GIF intentionally differs from MP4 layout; chapter order disclosed; all original outcomes and reference percentages preserved.')

def main():
 ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--preview',action='store_true');ap.add_argument('--clips',nargs='+',default=['02_precision','03_intervention','01_task','04_countercase','05_reacher']);ap.add_argument('--fps',type=int,default=20)
 args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 work=ROOT/'reproduction/20261216-seeded-recordings';bundle=ROOT/'reproduction/20261216-three-task-prep/bundle.json';rates={c['id']:c['mean_success_rate_percent'] for c in read_json(bundle)['conditions']}
 manifest=dict(schema_version=1,language='en',style='English public demo with measured telemetry',sources_workspace=str(work),case_selection='Illustrative post-capture selections disclosed per clip. All 40 recorded condition-episode candidates (subsets of a 50-start pool per condition) and earlier index-0 edits are preserved.',clips=[])
 for name in args.clips:
  s=next(s for s in SPECS if s.name==name)
  print('PREPARE',s.name,flush=True);eps=[Episode(work,p,s.index,rates[p.condition]) for p in s.panels];validate_pairing(eps);c=Composer(s,eps)
  for phase,step in [('start',0),('middle',c.maxstep//2),('end',c.maxstep)]:
   c.render(step).save(out/f'{s.name}_{phase}.png')
   c.compact(step,0).save(out/f'{s.name}_gif_{phase}.png')
  if s.name=='03_intervention':c.compact(c.maxstep,1).save(out/f'{s.name}_gif_restore_end.png')
  if args.preview:continue
  video=out/f'{s.name}.mp4';timing=encode(c,video,args.fps)
  gif=out/f'{s.name}.gif'
  gif_timing=encode_compact_gif(c,out)
  # Compact GIF source is rendered separately; no full-interface downsampling.
  manifest['clips'].append(dict(name=s.name,title=s.title,video=video.name,video_sha256=sha256(video),gif=gif.name,gif_sha256=sha256(gif),dimensions=[W,H],**timing,gif_timing=gif_timing,technical_settings=TECHNICAL_SPECS[s.name],plot_bounds=list(c.plot_bounds),presentation_overlay=c.goal_overlay.audit if c.goal_overlay else None,evaluation_index=s.index,selection_reason=s.reason,playback_speed=s.speed if eps[0].hz else None,display_step_hz=c.source_hz*s.speed,physical_clock=bool(eps[0].hz),sources=[e.audit() for e in eps],telemetry=[t.audit() for t in c.ts]))
  (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
