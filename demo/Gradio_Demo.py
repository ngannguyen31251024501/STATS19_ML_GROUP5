# STATS19 demo (2026: quan sát ở tab 1, số đánh giá bổ sung của nghiên cứu ở tab 3–5; demo không huấn luyện trên 2026). Số nghiên cứu nằm ở stats19_results.json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, gradio as gr
ASSETS = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(ASSETS, 'stats19_demo_data.csv.gz')): ASSETS = os.path.join(ASSETS, 'Required_Assets')
DATA = os.path.join(ASSETS, 'stats19_demo_data.csv.gz')
if not os.path.exists(DATA): raise SystemExit('Thiếu stats19_demo_data.csv.gz (đặt cạnh app.py).')
print('Đang huấn luyện mô hình (một lần), vui lòng chờ...')
df = pd.read_csv(DATA)
assert df.shape == (513801, 33), df.shape
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, roc_curve
from lightgbm import LGBMClassifier

CAT = ['road_type','junction_detail','junction_control','first_road_class','second_road_class','pedestrian_crossing','light_conditions','weather_conditions','road_surface_conditions','special_conditions_at_site','carriageway_hazards','urban_or_rural_area','day_of_week','trunk_road_flag']
NUM = ['speed_limit','number_of_vehicles','month','hour','n_cyc','n_mot','n_car','n_bus','n_hgv','drv_min','drv_max']
FEATS = NUM + CAT + ['latitude','longitude','n_ped','n_kid','cas_min','cas_max']   # đúng thứ tự notebook gốc
tr = df[df.collision_year < 2025]; te = df[df.collision_year == 2025].reset_index(drop=True)
cat = [c for c in FEATS if c in CAT]; num = [c for c in FEATS if c not in CAT]

def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
        max_features=0.8, random_state=seed, categorical_features=[c in CAT for c in FEATS]).fit(tr[FEATS], tr.ksi)

models = {'HistGradientBoosting': hgb(0)}
models['LogisticRegression'] = make_pipeline(ColumnTransformer([
    ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=50), cat),
    ('n', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num)]), LogisticRegression(max_iter=300)).fit(tr[FEATS], tr.ksi)
models['LightGBM'] = LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=31, reg_lambda=1.0, colsample_bytree=0.8,
    subsample=0.8, subsample_freq=1, random_state=0, verbose=-1).fit(tr[FEATS], tr.ksi, categorical_feature=cat)

P = {n: m.predict_proba(te[FEATS])[:, 1] for n, m in models.items()}
TH = float(tr.ksi.mean())   # ngưỡng minh họa = tỷ lệ KSI của train (không chọn trên test)
metrics = pd.DataFrame([{'Mô hình': n, 'ROC-AUC': roc_auc_score(te.ksi, p), 'PR-AUC': average_precision_score(te.ksi, p),
    'Brier': brier_score_loss(te.ksi, p), 'CITL': p.mean() - te.ksi.mean()} for n, p in P.items()]).round(4)
print(metrics)

LABEL = {'speed_limit':'Tốc độ giới hạn (mph)','number_of_vehicles':'Số phương tiện','month':'Tháng','hour':'Giờ (0–23)','n_cyc':'Số xe đạp','n_mot':'Số xe máy','n_car':'Số ô tô con','n_bus':'Số xe buýt','n_hgv':'Số xe tải','drv_min':'Tuổi tài xế nhỏ nhất','drv_max':'Tuổi tài xế lớn nhất','road_type':'Loại đường','junction_detail':'Chi tiết nút giao','junction_control':'Điều khiển nút giao','first_road_class':'Cấp đường thứ nhất','second_road_class':'Cấp đường thứ hai','pedestrian_crossing':'Lối qua đường','light_conditions':'Ánh sáng','weather_conditions':'Thời tiết','road_surface_conditions':'Mặt đường','special_conditions_at_site':'Điều kiện đặc biệt','carriageway_hazards':'Chướng ngại trên đường','urban_or_rural_area':'Đô thị / nông thôn','day_of_week':'Thứ trong tuần','trunk_road_flag':'Đường trục (mã cờ)','latitude':'Vĩ độ','longitude':'Kinh độ','n_ped':'Số nạn nhân đi bộ','n_kid':'Số nạn nhân dưới 16 tuổi','cas_min':'Tuổi nạn nhân nhỏ nhất','cas_max':'Tuổi nạn nhân lớn nhất'}
CODES = {'road_type':{1:'Vòng xuyến',2:'Một chiều',3:'Đường đôi',6:'Đường một dải xe',7:'Đường nhánh',9:'Không rõ'},
 'light_conditions':{1:'Ban ngày',4:'Tối, có đèn',5:'Tối, đèn không sáng',6:'Tối, không có đèn',7:'Tối, không rõ đèn'},
 'weather_conditions':{1:'Đẹp, không gió mạnh',2:'Mưa',3:'Tuyết',4:'Đẹp, gió mạnh',5:'Mưa, gió mạnh',6:'Tuyết, gió mạnh',7:'Sương mù',8:'Khác',9:'Không rõ'},
 'road_surface_conditions':{1:'Khô',2:'Ướt',3:'Tuyết',4:'Băng giá',5:'Ngập'},
 'urban_or_rural_area':{1:'Đô thị',2:'Nông thôn',3:'Chưa phân loại'},
 'day_of_week':{1:'Chủ nhật',2:'Thứ hai',3:'Thứ ba',4:'Thứ tư',5:'Thứ năm',6:'Thứ sáu',7:'Thứ bảy'}}
GROUPS = {'🕒 Thời gian và vị trí': ['month','day_of_week','hour','latitude','longitude','urban_or_rural_area'],
 '🛣️ Đường và môi trường': ['speed_limit','road_type','first_road_class','second_road_class','junction_detail','junction_control','pedestrian_crossing','light_conditions','weather_conditions','road_surface_conditions','special_conditions_at_site','carriageway_hazards','trunk_road_flag'],
 '🚗 Phương tiện và tài xế (ghi nhận sau va chạm)': ['number_of_vehicles','n_cyc','n_mot','n_car','n_bus','n_hgv','drv_min','drv_max'],
 '🧍 Nạn nhân (ghi nhận sau va chạm)': ['n_ped','n_kid','cas_min','cas_max']}
ORDER = [c for g in GROUPS.values() for c in g]
assert sorted(ORDER) == sorted(FEATS)

def choices(c):
    out = []
    for stored in sorted(df[c].dropna().unique()):   # dữ liệu lưu mã gốc + 1
        raw = int(stored) - 1
        out.append(('Thiếu / không áp dụng (-1)' if raw == -1 else f"{raw} · {CODES.get(c, {}).get(raw, 'mã DfT')}", raw))
    return out

def load(i):
    r = te.iloc[int(min(max(i or 0, 0), len(te) - 1))]
    return [int(r[c]) - 1 if c in CAT else (None if pd.isna(r[c]) else float(r[c])) for c in ORDER]

def to_row(vals):
    d = {c: (np.nan if v is None else float(v) + (1 if c in CAT else 0)) for c, v in zip(ORDER, vals)}
    return pd.DataFrame([d])[FEATS]

RANGE = {'month':(1,12),'hour':(0,23),'speed_limit':(-1,70),'latitude':(49,61),'longitude':(-9,2)}
def check(vals):
    bad = []
    for c, v in zip(ORDER, vals):
        if c in CAT or v is None: continue
        lo, hi = RANGE.get(c, (0, 120 if c in ('drv_min','drv_max','cas_min','cas_max') else 1000))
        if not lo <= v <= hi: bad.append(f'{LABEL[c]}: phải trong khoảng {lo}…{hi}')
    d = dict(zip(ORDER, vals))
    for a, b in (('drv_min','drv_max'), ('cas_min','cas_max')):
        if d[a] is not None and d[b] is not None and d[a] > d[b]: bad.append(f'{LABEL[a]} không được lớn hơn {LABEL[b]}')
    if bad: raise gr.Error('; '.join(bad))

import random
def pall(vals):
    row = to_row(vals)
    return row, {n: float(m.predict_proba(row)[0, 1]) for n, m in models.items()}

# ---------------- GIAO DIỆN ----------------
import json
from sklearn.metrics import precision_recall_curve
R = json.load(open(os.path.join(ASSETS, 'stats19_results.json'), encoding='utf-8'))
YEARS = {int(k): v for k, v in R['years'].items()}
NAVY,BLUE,CYAN,TEAL,AMBER,CORAL,INK,SUB,LINE = '#17365D','#2878D0','#00A6C7','#159D91','#F2A900','#E65F5C','#1C2B3A','#607286','#DCE5EF'
MODELS = ['HistGradientBoosting','LogisticRegression','LightGBM']
vn = lambda v, d=4: '—' if v is None else f'{v:.{d}f}'.replace('.', ',').replace('-', '−')
num = lambda v: f'{v:,}'.replace(',', '.')
pct = lambda v: f'{v*100:.1f}%'.replace('.', ',')
plt.rcParams.update({'figure.facecolor':'white','font.size':11,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':LINE,'axes.titleweight':'bold','axes.titlecolor':NAVY})
def fig(n=1, w=11, h=3.3):
    f, a = plt.subplots(1, n, figsize=(w, h))
    for x in np.atleast_1d(a): x.spines[['top','right']].set_visible(False)
    return f, a
def done(f): f.tight_layout(); plt.close(f); return f
def title(t, s): return f"<div class='hd'><h2>{t}</h2><span>{s}</span></div>"
def step(n, t): return f"<div class='step'><b>{n}</b>{t}</div>"
def kpis(*c): return "<div class='kpis'>" + ''.join(f"<div class='kpi' style='border-left-color:{col}' title='{tip}'><span>{t}</span><b>{v}</b></div>" for v, t, col, tip in c) + "</div>"

# ----- 1. Xem dữ liệu -----
FEATV = {'Giờ xảy ra':'hour', 'Tốc độ giới hạn (mph)':'speed_limit', 'Ánh sáng':'light_conditions', 'Thời tiết':'weather_conditions', 'Mặt đường':'road_surface_conditions', 'Đô thị / nông thôn':'urban_or_rural_area', 'Loại đường':'road_type'}
def decode(c, k):
    if k == -1: return 'Thiếu'
    return CODES.get(c, {}).get(int(k), f'{int(k)}')
def dashboard():
    import json, html
    dims = ['collision_year','hour','speed_limit','light_conditions','weather_conditions','urban_or_rural_area']
    d = df[dims + ['ksi']].copy()
    for c in dims[1:]:
        v = (d[c] - 1 if c in CAT else d[c]).fillna(-1).astype(int)
        d[c] = v
    d['h1'] = (df.month <= 6).astype(int)
    a = d.groupby(dims + ['h1']).ksi.agg(['size','sum']).reset_index()
    b = pd.read_csv(os.path.join(ASSETS, 'stats19_2026_h1_cube.csv')).assign(h1=1)   # tạm thời, tháng 1–6
    cube = pd.concat([a, b])[dims + ['size','sum','h1']].values.astype(int).tolist()
    names = [{}, {}, {-1:'Thiếu'}] + [{**CODES[c], -1:'Thiếu'} for c in dims[3:]]
    x = d.sample(3000, random_state=0)[dims + ['ksi','h1']]
    y = pd.read_csv(os.path.join(ASSETS, 'stats19_2026_h1_sample.csv')).assign(h1=1)
    sample = pd.concat([x, y])[dims + ['ksi','h1']].sample(frac=1, random_state=1).values.astype(int).tolist()
    page = """<!doctype html><meta charset=utf-8><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{font-family:system-ui;margin:0;background:#F3F6FB;color:#17365D}h3{margin:18px 0 8px;font-size:18px}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:10px}.c,#k div,#i{background:#fff;border:1px solid #DCE5EF;border-radius:10px}
#k{display:flex;gap:10px}#k div{flex:1;padding:8px 14px}#k b{display:block;font-size:24px}#i{padding:4px 16px;margin:10px 0;border-left:6px solid #F2A900}
button,select{padding:6px 10px;cursor:pointer;margin:0 6px 6px 0}.on{background:#17365D;color:#fff}small{color:#607286}
table{width:100%;border-collapse:collapse;background:#fff;font-size:14px}td,th{border:1px solid #DCE5EF;padding:5px 8px;text-align:left}</style>
<div><button id=m0 onclick="setM(0)">Cả năm, 2021–2025</button><button id=m1 onclick="setM(1)">Tháng 1–6, 2021–2026 (so cùng kỳ)</button></div>
<div id=fl></div><small>Chọn ở danh sách hoặc bấm vào cột biểu đồ. Biểu đồ của chính biến đang lọc vẫn hiện mọi nhóm để so sánh.</small>
<h3>Tổng quan</h3><div id=k></div><div id=i></div>
<div class=c id=sev></div>
<h3>Theo năm: quy mô và tỷ lệ KSI</h3><div class=g><div class=c id=c0></div><div class=c id=r0></div></div>
<h3>So sánh giữa các nhóm</h3><small>Mỗi biến có biểu đồ số vụ (n) và biểu đồ tỷ lệ KSI ghi nhận = số vụ KSI / tổng số vụ của chính nhóm đó. † (gạch chéo hoặc chấm rỗng): nhóm dưới 500 vụ, không đưa vào xếp hạng. Ánh sáng và thời tiết: xếp theo tỷ lệ, nhóm † hoặc thiếu/không rõ đặt cuối. Giờ, tốc độ, khu vực: thứ tự cố định. ▶ nhóm đang lọc.</small><div id=g></div>
<h3>Tỷ lệ thiếu hoặc không rõ theo năm</h3><small>Tính trên bộ lọc hiện tại.</small><div id=q></div>
<h3>Bản ghi mẫu</h3><small id=sn></small><div id=tb></div><button onclick="P--;table()">Trang trước</button><button onclick="P++;table()">Trang sau</button>
<script>const C=__C__,N=__N__,S=__S__,T=['Năm','Giờ','Tốc độ giới hạn (mph)','Ánh sáng','Thời tiết','Đô thị / nông thôn'];let F={},M=0,P=0;
const lab=(j,v)=>j==0&&v==2026?'2026*':N[j][v]??String(v),pc=(a,b)=>b?100*a/b:0,f=x=>x.toLocaleString('vi-VN',{maximumFractionDigits:1});
const base_=()=>C.filter(r=>M?r[8]:r[0]<2026),ok=(r,skip)=>Object.entries(F).every(([j,v])=>j==skip||r[j]==v),rows=skip=>base_().filter(r=>ok(r,skip));
const sum=R=>R.reduce((a,r)=>[a[0]+r[6],a[1]+r[7]],[0,0]),grp=(R,j)=>{const m={};R.forEach(r=>{const a=m[r[j]]??=[0,0];a[0]+=r[6];a[1]+=r[7]});return m},keys=m=>Object.keys(m).map(Number).sort((a,b)=>a-b);
const unk=(j,v)=>v<0||(j==3&&v==7)||(j==4&&v==9)||(j==5&&v==3);
const setF=(j,v)=>{v===''?delete F[j]:F[j]=+v;P=0;draw()},setM=m=>{M=m;F={};P=0;draw()},cfg={responsive:true,displayModeBar:false};
[1,2,3,4,5].forEach(j=>g.insertAdjacentHTML('beforeend','<div class=g style="margin-top:10px'+(j==1?';grid-template-columns:1fr':'')+'"><div class=c id=c'+j+'></div><div class=c id=r'+j+'></div></div>'));
const MIN=500,rt=(a,b)=>a?f(pc(b,a))+'%':'—';
function draw(){const R=rows(),[n,s]=sum(R),base=pc(...sum(base_()).reverse());
m0.className=M?'':'on';m1.className=M?'on':'';
fl.innerHTML=T.map((t,j)=>'<select onchange="setF('+j+',this.value)"><option value="">'+t+': tất cả</option>'+keys(grp(base_(),j)).map(v=>'<option value="'+v+'"'+(F[j]===v?' selected':'')+'>'+t+': '+lab(j,v)+'</option>').join('')+'</select>').join('')+'<button onclick="F={};P=0;draw()">Đặt lại bộ lọc</button>';
k.innerHTML=[['Số vụ va chạm',f(n)],['Số vụ KSI (chết / nặng)',f(s)],['Tỷ lệ KSI ghi nhận',rt(n,s)],['So với cả kỳ đang xem',n?(pc(s,n)>=base?'+':'')+f(pc(s,n)-base)+' điểm %':'—']].map(a=>'<div>'+a[0]+'<b>'+a[1]+'</b></div>').join('');
const per=M?'Tháng 1–6, 2021–2026':'Cả năm, 2021–2025',ttl=(a,b)=>({text:a+'<br><sup>'+b+'</sup>',font:{size:16}});
Plotly.react(sev,[{type:'pie',hole:.58,sort:false,labels:['Slight (nhẹ)','KSI (chết / nặng)'],values:[n-s,s],text:[f(n-s)+' vụ',f(s)+' vụ'],texttemplate:'%{label}<br>%{text} (%{percent:.1%})',textposition:'outside',hoverinfo:'label+text+percent',marker:{colors:['#2878D0','#17365D'],pattern:{shape:['','/']}}}],{title:ttl('Cơ cấu mức độ va chạm',per+' · tổng = '+f(n)+' vụ'),height:340,separators:',.',showlegend:false,margin:{l:40,r:40,t:70,b:40}},cfg);
const G=[0,1,2,3,4,5].map(j=>grp(rows(j),j)),top=Math.max(1,...G.flatMap(m=>Object.values(m).map(a=>pc(a[1],a[0]))));
let best;
T.forEach((t,j)=>{const m={...G[j]},p_=v=>m[v][0]?pc(m[v][1],m[v][0]):null,small=v=>m[v][0]<MIN;let key=keys(m);
key.forEach(v=>{const [a,b]=m[v],p=pc(b,a);if(!(j in F)&&j>0&&a>=MIN&&!unk(j,v)&&(!best||p>best.p))best={p,a,t,l:lab(j,v)+(j==1?' giờ':j==2?' mph':'')}});
if(j==1&&key.length){for(let h=0;h<24;h++)m[h]??=[0,0];key=keys(m)}
if(j==1||j==2||j==5)key.sort((a,b)=>(a<0)-(b<0)||a-b);
if(j==3||j==4){const last=v=>+(small(v)||unk(j,v));key.sort((a,b)=>last(a)-last(b)||p_(b)-p_(a))}
const names=key.map(v=>(F[j]===v?'▶ ':'')+lab(j,v)+(j==2&&v>=0?' mph':'')+(small(v)?' †':'')),cnt=key.map(v=>m[v][0]),rate=key.map(p_),pt=key.map(v=>m[v][0]?f(p_(v))+'%':''),tip=key.map((v,i)=>names[i]+(j==1?' giờ':'')+': '+f(m[v][1])+' KSI / '+f(cnt[i])+' vụ'+(cnt[i]?' = '+pt[i]:''));
const col=c=>key.map(v=>F[j]!=null&&F[j]!=v?'#A9BCD6':c),mk=c=>({color:col(c),pattern:{shape:key.map(v=>small(v)?'/':'')}}),dot=key.map(v=>small(v)?'circle-open':'circle');
const t1=ttl('Số vụ theo '+t.toLowerCase(),per),t2=ttl('Tỷ lệ KSI ghi nhận theo '+t.toLowerCase(),per+(j==1?' · n của từng giờ xem biểu đồ cột phía trên':' · n = mẫu số của nhóm'));
let d1,d2,l1,l2;const base_l={height:340,separators:',.',showlegend:false,margin:{l:75,r:20,t:60,b:50}};
const ny={title:{text:'Số vụ va chạm'},tickformat:',d',range:[0,Math.max(1,...cnt)*(j==1?1.35:1.15)]},py={title:{text:'Tỷ lệ KSI (%)'},ticksuffix:'%',range:[0,top*1.3]};
if(j==0){const x=names,ax={type:'category',title:{text:M?'Năm (chỉ tháng 1–6; * tạm thời)':'Năm (đủ 12 tháng)'}};
d1=[{type:'bar',x,y:cnt,text:cnt.map(f),textposition:'auto',hovertext:tip,hoverinfo:'text',marker:mk('#2878D0')}];
d2=[{type:'scatter',mode:'lines+markers+text',x,y:rate,text:key.map((v,i)=>f(rate[i])+'%<br>n='+f(cnt[i])),textposition:'top center',cliponaxis:false,hovertext:tip,hoverinfo:'text',line:{color:'#17365D'},marker:{size:9,symbol:key.map(v=>v==2026?'diamond-open':'circle')}}];
l1={...base_l,title:t1,xaxis:ax,yaxis:{title:{text:'Số vụ va chạm'},tickformat:',d',rangemode:'tozero'}};
l2={...base_l,title:t2,xaxis:ax,yaxis:{title:{text:'Tỷ lệ KSI (%)'},ticksuffix:'%',range:[0,top*1.3]}}}
else if(j==3||j==4){const h=Math.max(280,key.length*30+110),ya={type:'category',autorange:'reversed',automargin:true};
d1=[{type:'bar',orientation:'h',y:names,x:cnt,text:cnt.map(f),textposition:'outside',cliponaxis:false,hovertext:tip,hoverinfo:'text',marker:mk('#2878D0')}];
d2=[{type:'scatter',mode:'markers+text',y:names,x:rate,text:key.map((v,i)=>pt[i]+' (n='+f(cnt[i])+')'),textposition:'middle right',cliponaxis:false,hovertext:tip,hoverinfo:'text',marker:{size:13,color:col('#17365D'),symbol:dot}}];
l1={...base_l,title:t1,height:h,yaxis:ya,xaxis:{title:{text:'Số vụ va chạm'},tickformat:',d',range:[0,Math.max(1,...cnt)*1.25]}};
l2={...base_l,title:t2,height:h,yaxis:ya,xaxis:{title:{text:'Tỷ lệ KSI (%)'},ticksuffix:'%',range:[0,top*1.6]}}}
else{const ax={type:'category',automargin:true,title:{text:j==1?'Giờ trong ngày (0–23)':j==2?'Tốc độ giới hạn':'Khu vực'},...(j==1?{dtick:1}:{})},bar={type:'bar',x:names,textposition:'outside',cliponaxis:false,hovertext:tip,hoverinfo:'text'};
d1=[{...bar,y:cnt,text:cnt.map(f),textangle:j==1?-90:0,marker:mk('#2878D0')}];
d2=j==1?[{type:'scatter',mode:'lines+markers+text',x:names,y:rate,text:pt,textposition:'top center',textfont:{size:10},cliponaxis:false,hovertext:tip,hoverinfo:'text',line:{color:'#17365D'},marker:{size:8,symbol:dot}}]
:[{...bar,y:rate,text:key.map((v,i)=>pt[i]+'<br>n='+f(cnt[i])),width:.55,marker:mk('#17365D')}];
l1={...base_l,title:t1,xaxis:ax,yaxis:ny};l2={...base_l,title:t2,xaxis:ax,yaxis:py}}
[['c',d1,l1],['r',d2,l2]].forEach(([id,d,l])=>{const el=document.getElementById(id+j);Plotly.react(el,d,l,cfg);
el.keys=key;if(!el.on_){el.on_=1;el.on('plotly_click',e=>{const v=el.keys[e.points[0].pointIndex];setF(j,F[j]===v?'':v)})}})});
const ym=grp(rows(0),0),ys=keys(ym).filter(y=>ym[y][0]>=500),a=ys[0],z=ys[ys.length-1],r=y=>pc(ym[y][1],ym[y][0]);
let h='';if(best)h+='<p><b>Theo '+best.t.toLowerCase()+':</b> nhóm “'+best.l+'” ghi nhận tỷ lệ KSI cao nhất trong mọi nhóm (của tất cả biến chưa lọc, trừ năm) có ít nhất 500 vụ: '+f(best.p)+'% ('+f(best.a)+' vụ).</p>';
if(ys.length>1&&!(0 in F)){const u=r(z)-r(a);h+='<p><b>Theo thời gian'+(M?' (tháng 1–6)':'')+':</b> tỷ lệ KSI '+(Math.abs(u)<0.05?'không đổi, ':u>0?'tăng, ':'giảm, ')+'từ '+f(r(a))+'% năm '+a+' ('+f(ym[a][0])+' vụ) đến '+f(r(z))+'% năm '+z+' ('+f(ym[z][0])+' vụ).</p>'}
i.innerHTML='<p><b>ĐIỂM ĐÁNG CHÚ Ý</b> theo bộ lọc hiện tại</p>'+(h||'<p>Chưa đủ quan sát để đưa ra nhận xét.</p>')+'<p><small>Tỷ lệ ghi nhận trong dữ liệu, không xác định nguyên nhân.'+(M?' * 2026 là số tạm thời.':'')+'</small></p>';
const qy=grp(R,0);q.innerHTML='<table><tr><th>Năm<th>Số vụ<th>'+T.slice(2).join('<th>')+'</tr>'+keys(qy).map(y=>'<tr><td>'+lab(0,y)+'<td>'+f(qy[y][0])+[2,3,4,5].map(j=>'<td>'+f(pc(R.reduce((a,r)=>a+(r[0]==y&&unk(j,r[j])?r[6]:0),0),qy[y][0]))+'%').join('')).join('')+'</table>';
table();setTimeout(()=>{try{frameElement.style.height=document.body.scrollHeight+40+'px'}catch(e){}},200)}
function table(){const R=S.filter(r=>(M?r[7]:r[0]<2026)&&ok(r)),n=Math.max(1,Math.ceil(R.length/15));P=Math.min(Math.max(P,0),n-1);
sn.textContent='Mẫu ngẫu nhiên (không phải toàn bộ): '+f(R.length)+' dòng khớp bộ lọc, trang '+(P+1)+'/'+n+'.';
tb.innerHTML='<table><tr><th>'+T.join('<th>')+'<th>Mức độ</tr>'+R.slice(P*15,P*15+15).map(r=>'<tr>'+T.map((t,j)=>'<td>'+lab(j,r[j])).join('')+'<td>'+(r[6]?'KSI':'Slight')).join('')+'</table>'}
draw()</script>"""
    page = page.replace('__S__', json.dumps(sample)).replace('__C__', json.dumps(cube)).replace('__N__', json.dumps(names, ensure_ascii=False))
    return f'<iframe srcdoc="{html.escape(page)}" style="width:100%;height:2800px;border:0"></iframe>'


# ----- 2. Thử dự đoán -----
KEY = ['speed_limit','hour','number_of_vehicles','light_conditions','weather_conditions','road_surface_conditions','urban_or_rural_area','road_type','n_mot']
INFO = {'speed_limit':'mph; 30 mph ≈ 48 km/h','n_mot':'Ghi nhận sau va chạm','road_type':'Mã DfT'}
REST = {'Vị trí & thời gian':['month','day_of_week','latitude','longitude'],
        'Đường & nút giao':['first_road_class','second_road_class','junction_detail','junction_control','pedestrian_crossing','special_conditions_at_site','carriageway_hazards','trunk_road_flag'],
        'Phương tiện & tài xế':['n_cyc','n_car','n_bus','n_hgv','drv_min','drv_max'], 'Nạn nhân':['n_ped','n_kid','cas_min','cas_max']}
assert sorted(KEY + sum(REST.values(), [])) == sorted(FEATS)
PORDER = KEY + sum(REST.values(), [])
FIRST = {k: int(np.flatnonzero(te.ksi.values == k)[0]) for k in (1, 0)}
def vals_of(i): return dict(zip(ORDER, load(i)))
def record_html(i):
    k = te.ksi[i]
    return f"<div class='rec {'k' if k else 's'}'><div><span>Vụ va chạm có thật</span><b>#{i} · năm 2025</b></div><div><span>Thực tế</span><b class='pill'>{'KSI' if k else 'Slight'}</b></div></div>"
EMPTY = "<div class='empty'><b>Chưa có kết quả</b>Bấm <em>DỰ ĐOÁN</em> để mô hình đoán vụ đang chọn.</div>"
def choose(i):
    d = vals_of(i)
    return [i, record_html(i), EMPTY, *[d[c] for c in PORDER]]
def run(i, *v):
    d = dict(zip(PORDER, v)); vals = [d[c] for c in ORDER]; check(vals); i = int(i)
    row, p = pall(vals)
    changed = [c for c in ORDER if not ((d[c] is None and vals_of(i)[c] is None) or (d[c] is not None and vals_of(i)[c] is not None and np.isclose(d[c], vals_of(i)[c])))]
    m = p['HistGradientBoosting']; lab = 'KSI' if m >= TH else 'Slight'; true = 'KSI' if te.ksi[i] else 'Slight'
    if changed:
        o = P['HistGradientBoosting'][i]
        status = f"<div class='badge what'>ĐANG THỬ GIẢ SỬ · đã sửa {len(changed)} thông tin</div>"
        comp = f"<p>Vụ gốc <b>{pct(o)}</b> → sau khi đổi <b>{pct(m)}</b> ({'+' if m >= o else '−'}{vn(abs(m-o)*100,1)} điểm %). Đây là vụ giả sử nên không có đáp án thật, cũng không chứng minh thông tin vừa sửa làm vụ va chạm nặng hơn.</p>"
    else:
        ok = lab == true
        status = f"<div class='badge {'ok' if ok else 'no'}'>{'✓ ĐÚNG' if ok else '✗ SAI'} · thực tế là {true}</div>"
        comp = ''
    bars = ''.join(f"<div class='bar'><span>{n}</span><div><i style='width:{v*100:.1f}%;background:{CORAL if v >= TH else TEAL}'></i><u style='left:{TH*100:.1f}%'></u></div><b>{pct(v)}</b><em>{'KSI' if v >= TH else 'Slight'}</em></div>" for n, v in p.items())
    return f"<div class='res'><div class='verdict {'k' if lab == 'KSI' else 's'}'><div><span>Mô hình chính đoán</span><b>{lab}</b></div><div><span>Khả năng là vụ nặng (KSI)</span><b>{pct(m)}</b></div></div>{status}{comp}<h4>So sánh 3 mô hình</h4>{bars}<p class='note'>Vạch đứng = ngưỡng {pct(TH)} (tỷ lệ vụ nặng trong dữ liệu đã học). Từ vạch này trở lên thì mô hình đoán là KSI.</p></div>"

# ----- 3. Kiểm tra qua các năm -----
MET = {'ROC-AUC':'auc', 'PR-AUC':'pr', 'Brier':'brier', 'Brier Skill Score':'bss', 'CITL':'citl', 'ECE':'ece'}
def res(model, y):
    r = YEARS[y]
    if model == 'HistGradientBoosting': return r
    if model == 'LogisticRegression': return R['lr'][str(y)]
    return {'auc': r['lgbm']}
def temporal(y, model, met):
    tl = "<div class='tl'>" + ''.join(f"<div class='{'test' if t == y else 'train' if t < y else 'off'}'><b>{t}</b><span>{'KIỂM TRA' if t == y else 'ĐỂ HỌC' if t < y else 'không dùng'}</span></div>" for t in range(2021, 2026)) + "</div>"
    r = res(model, y); ntr, nte = int((df.collision_year < y).sum()), int((df.collision_year == y).sum())
    info = tl + kpis((num(ntr), f"vụ để học · {YEARS[y]['train']}", BLUE, ''), (num(nte), f'vụ để kiểm tra · {y}', AMBER, ''), (vn(r.get('auc'), 3 if model == 'LightGBM' else 4), 'ROC-AUC', CYAN, 'Khả năng phân biệt hai nhóm'))
    k = MET[met]; f = go.Figure()
    for n, c in zip(MODELS, (BLUE, NAVY, CYAN)):
        v = [res(n, t).get(k) for t in YEARS]
        if None not in v: f.add_scatter(x=[str(t) for t in YEARS], y=v, name=n, line=dict(color=c, width=5 if n == model else 2))
    f.update_layout(title=f'{met} theo năm kiểm tra', hovermode='x unified', legend_orientation='h', template='plotly_white')
    tbl = pd.DataFrame([{'Chỉ số': m, **{str(t): vn(res(model, t).get(q), 3 if model == 'LightGBM' else 4) for t in YEARS}} for m, q in MET.items()])
    return info, f, tbl

# ----- 2026: đánh giá bổ sung (số của nghiên cứu, không tính lại trong demo) -----
Y26 = R['y2026']
NOTE26 = "<div class='badge what'>BỔ SUNG · 2026 chỉ gồm tháng 1–6, số tạm thời · 49.589 vụ rõ mức độ · không gộp vào kết quả chính 2021–2025</div>"
def table26():
    rows = []
    for n in MODELS:
        a, b = res(n, 2025), Y26['models'][n]
        for m, q in MET.items():
            d = 3 if (n == 'LightGBM' or q == 'bss') else 4
            rows.append({'Mô hình': n, 'Chỉ số': m, '2025 (cả năm)': vn(a.get(q), d), '2026 (tháng 1–6)': vn(b[q], 4)})
    return pd.DataFrame(rows)
def calib26():
    a, b = YEARS[2025], Y26['models']['HistGradientBoosting']
    f = make_subplots(1, 2, subplot_titles=('CITL (dương = đoán cao hơn thực tế)', 'ECE (thấp là tốt)'))
    for i, q in enumerate(('citl', 'ece')):
        f.add_bar(x=['2025', '2026 (T1–6)'], y=[a[q], b[q]], text=[vn(a[q], 3), vn(b[q], 3)], marker_color=[BLUE, AMBER], row=1, col=i+1)
    f.update_layout(showlegend=False, height=340, template='plotly_white'); return f
def html_table(head, rows):
    return "<div class='res' style='overflow-x:auto'><table style='width:100%'><tr>" + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</table></div>'

# ----- 4. Chất lượng mô hình (mô hình demo) -----
def evaluate(model, t):
    p = P[model]; y = te.ksi.values; base = np.full(len(y), tr.ksi.mean())
    b = brier_score_loss(y, p)
    q = pd.qcut(p, 10, labels=False, duplicates='drop'); g = pd.DataFrame({'p':p,'y':y,'q':q}).groupby('q').agg(p=('p','mean'), y=('y','mean'), n=('y','size'))
    ece = float((g.n * (g.p - g.y).abs()).sum() / g.n.sum())
    info = kpis((vn(roc_auc_score(y, p)), 'ROC-AUC ⓘ', BLUE, 'Khả năng phân biệt hai nhóm'), (vn(average_precision_score(y, p)), 'PR-AUC ⓘ', CYAN, 'Nhận diện lớp KSI (lớp ít hơn)'),
        (vn(b), 'Brier ⓘ', TEAL, 'Sai số của xác suất, thấp là tốt'), (vn(1-b/brier_score_loss(y, base), 3), 'Brier Skill ⓘ', TEAL, 'Lớn hơn 0 là tốt hơn mốc đoán tỷ lệ chung'),
        (vn(p.mean()-y.mean()), 'CITL ⓘ', AMBER, 'Xác suất trung bình trừ tỷ lệ thật'), (vn(ece), 'ECE ⓘ', AMBER, 'Độ lệch hiệu chỉnh theo 10 nhóm bằng số vụ'))
    x, z, _ = roc_curve(y, p); j = confusion_matrix(y, p >= t); (tn, fp), (fn, tp) = j
    f = make_subplots(1, 3, subplot_titles=('Đường ROC', f'Đúng / sai · ngưỡng {t:.2f}', 'Xác suất có đúng không?'), horizontal_spacing=.09)
    f.add_scatter(x=x[::20], y=z[::20], name='ROC', row=1, col=1)
    f.add_scatter(x=[fp/(fp+tn)], y=[tp/(tp+fn)], name='Ngưỡng', marker=dict(size=14, color=AMBER), row=1, col=1)
    f.add_heatmap(z=j, x=['Đoán Slight','Đoán KSI'], y=['Thật Slight','Thật KSI'], texttemplate='%{z}', colorscale='Blues', showscale=False, row=1, col=2)
    f.add_scatter(x=g.p, y=g.y, name='Hiệu chỉnh', line_color=TEAL, row=1, col=3)
    m = float(max(g.p.max(), g.y.max()))
    for col, hi in ((1, 1), (3, m)): f.add_scatter(x=[0, hi], y=[0, hi], line=dict(dash='dash', color=SUB), hoverinfo='skip', row=1, col=col)
    f.update_layout(height=380, showlegend=False, template='plotly_white')
    line = f"<div class='strip'>Ở ngưỡng <b>{t:.2f}</b>: tìm được <b>{pct(tp/(tp+fn))}</b> số vụ KSI  · báo KSI đúng <b>{pct(tp/max(tp+fp,1))}</b>  · Slight bị báo nhầm <b>{pct(fp/(fp+tn))}</b></div>"
    return info, f, line

# ----- 5. Kết quả nghiên cứu -----
def upd_fig():
    n = ['Học lại mỗi năm', 'Chỉ học 2 năm gần', 'Không học lại']
    f = make_subplots(1, 2, subplot_titles=('ROC-AUC 2025', 'CITL 2025 (gần 0 là tốt)'))
    for i, key in enumerate(('auc', 'citl')):
        v = R['update_2025'][key]; f.add_bar(x=n, y=v, text=[vn(a) for a in v], marker_color=[BLUE, CYAN, AMBER], row=1, col=i+1)
    f.update_yaxes(range=[.65, .74], row=1, col=1); f.update_layout(showlegend=False, template='plotly_white'); return f
def ibrs_fig():
    v, lo, hi = np.array(R['ibrs_dauc']).T
    f = go.Figure(go.Scatter(x=['Chuyển trước 2023 (26)', 'Chưa chuyển (5)', 'Chuyển 2024–25 (11)'], y=v, mode='markers', marker=dict(size=13, color=NAVY),
        error_y=dict(type='data', array=hi-v, arrayminus=v-lo)))
    f.add_hline(y=0, line_dash='dash'); f.update_layout(title='AUC thay đổi 2023→2025 theo nhóm lực lượng', template='plotly_white'); return f

INSIGHT = "<div class='ins'>" + ''.join(f"<div style='border-top-color:{c}'><b>{t}</b><p>{s}</p></div>" for t, s, c in (
    ('Khả năng phân biệt giảm nhẹ', f"ROC-AUC (HGB) {vn(YEARS[2023]['auc'])} → {vn(YEARS[2025]['auc'])} từ 2023 đến 2025.", BLUE),
    ('Không học lại thì xác suất bị lệch (2025)', f"Chỉ học 2021–22 rồi dùng cho 2025: CITL {vn(R['update_2025']['citl'][2],3)}, so với {vn(R['update_2025']['citl'][0],3)} khi học lại mỗi năm.", AMBER),
    ('IBRS: chưa kết luận nhân quả', 'IBRS đổi cách ghi mức độ thương tích. Nhóm chuyển 2024–25 giảm AUC rõ hơn, nhưng chênh lệch với nhóm đã chuyển trước chưa chắc chắn (khoảng 95% chứa 0). Số tạm thời nửa đầu 2026 cho kết quả lẫn lộn.', CORAL))) + "</div>"

CSS = f"""
:root, .gradio-container{{--body-text-color:{INK};--block-label-text-color:{NAVY};--block-title-text-color:{NAVY};--block-info-text-color:{SUB};--border-color-primary:{LINE}}}
body, .gradio-container{{background:#F3F6FB!important;color:{INK}}} .gradio-container{{max-width:1380px!important}} footer{{display:none!important}}
.top{{background:{NAVY};border-radius:14px;padding:14px 22px;display:flex;justify-content:space-between;align-items:center;border-bottom:5px solid {CYAN}}} .top *{{color:#fff!important}} .top{{gap:20px}} .top b{{font-size:20px;line-height:1.4}} .top span{{white-space:nowrap}} .top span{{font-size:14px}}
#tabs [role=tablist]{{background:#fff;border-radius:12px;padding:6px;gap:6px;height:auto;border:1px solid {LINE}}} #tabs [role=tablist]::after{{display:none}}
#tabs [role=tab]{{font-size:16px;font-weight:700;color:{NAVY};border-radius:8px;padding:9px 20px;height:auto}} #tabs [role=tab][aria-selected=true]{{background:{BLUE};color:#fff}} #tabs [role=tab][aria-selected=true]::after{{display:none}}
.hd h2{{margin:0;color:{NAVY}!important;font-size:24px}} .hd span{{color:{SUB}}}
.kpis{{display:flex;gap:10px}} .kpi{{flex:1;background:#fff;border:1px solid {LINE};border-left:6px solid;border-radius:10px;padding:8px 14px}} .kpi span{{display:block;font-size:13px;color:{SUB}}} .kpi b{{font-size:25px;color:{NAVY}}}
.step{{font-weight:700;font-size:16px;color:{NAVY}}} .step b{{display:inline-block;width:26px;height:26px;line-height:26px;text-align:center;border-radius:50%;background:{BLUE};color:#fff;margin-right:8px}}
.rec{{display:flex;justify-content:space-between;background:#fff;border:2px solid;border-radius:10px;padding:10px 16px}} .rec.k{{border-color:{CORAL}}} .rec.s{{border-color:{TEAL}}} .rec span{{display:block;font-size:12.5px;color:{SUB}}} .rec b{{color:{INK};font-size:17px}}
.rec.k .pill,.rec.s .pill{{color:#fff;padding:1px 14px;border-radius:20px;display:inline-block}} .rec.k .pill{{background:{CORAL}}} .rec.s .pill{{background:{TEAL}}}
#run{{background:{BLUE}!important;color:#fff!important;font-size:19px;font-weight:800;padding:14px}} #bk{{background:{CORAL}!important;color:#fff!important}} #bs{{background:{TEAL}!important;color:#fff!important}}
.empty{{background:#E8F1FF;border:2px dashed {BLUE};border-radius:14px;padding:90px 20px;text-align:center;color:{NAVY}}} .empty b{{display:block;font-size:22px}} .empty em{{font-weight:700}}
.res{{background:#fff;border:1px solid {LINE};border-radius:14px;padding:14px;color:{INK}}} .res p,.res h4,.res span,.res b,.res em{{color:{INK}}}
.verdict{{display:flex;justify-content:space-around;text-align:center;border-radius:12px;padding:16px}} .verdict.k{{background:{CORAL}}} .verdict.s{{background:{TEAL}}} .verdict span{{display:block;color:#fff;font-size:13px}} .verdict b{{color:#fff;font-size:40px}}
.badge{{text-align:center;font-weight:800;border-radius:8px;padding:9px;margin-top:10px;border:2px solid}} .badge.ok{{background:#E3F5F2;border-color:{TEAL}}} .badge.no{{background:#FDECEB;border-color:{CORAL}}} .badge.what{{background:#FFF3D1;border-color:{AMBER}}}
.bar{{display:grid;grid-template-columns:160px 1fr 58px 48px;gap:8px;margin:9px 0;align-items:center;font-size:14px}} .bar div{{background:{LINE};height:14px;border-radius:7px;position:relative}} .bar i{{display:block;height:100%;border-radius:7px}} .bar u{{position:absolute;top:-4px;bottom:-4px;width:3px;background:{NAVY}}} .bar em{{font-style:normal;font-weight:700}} .note{{font-size:13px}}
.tl{{display:flex;gap:8px;margin-bottom:10px}} .tl div{{flex:1;text-align:center;border-radius:10px;padding:10px}} .tl b{{display:block;font-size:20px}} .tl span{{font-size:12px;font-weight:700}} .tl .train{{background:{BLUE}}} .tl .train *{{color:#fff}} .tl .test{{background:{AMBER}}} .tl .test *{{color:{INK}}} .tl .off{{background:#fff;border:2px dashed {LINE}}} .tl .off *{{color:{SUB}}}
.strip{{background:#E8F1FF;border-radius:10px;padding:10px 16px;color:{INK}}} .strip b{{color:{NAVY}}}
.ins{{display:flex;gap:12px}} .ins>div{{flex:1;background:#fff;border:1px solid {LINE};border-top:6px solid;border-radius:12px;padding:12px 16px}} .ins b{{color:{NAVY};font-size:17px}} .ins p{{color:{INK};margin:6px 0}}
"""
theme = gr.themes.Soft(primary_hue='blue', neutral_hue='slate').set(body_background_fill='#F3F6FB', block_background_fill='#FFFFFF', block_label_background_fill='#E8F1FF', block_label_text_color=NAVY, block_title_background_fill='#E8F1FF', block_title_text_color=NAVY)

with gr.Blocks(title='STATS19 · Phòng thử mô hình') as app:
    gr.HTML("<div class='top' style='display:block'><b style='display:block;font-size:24px;letter-spacing:1px;color:#fff'>ROAD COLLISION SEVERITY ANALYTICS</b><span style='display:block;font-size:16px;color:#fff'>Exploring Model Reliability Over Time · Interactive Machine Learning Application</span><span style='display:block;color:#fff'>Ứng dụng tương tác phân loại mức độ nghiêm trọng của va chạm giao thông và đánh giá độ tin cậy của mô hình qua thời gian.</span></div>")
    with gr.Tabs(elem_id='tabs'):
        with gr.Tab('1 · Xem dữ liệu'):
            gr.HTML(title('Xem dữ liệu', '513.801 vụ 2021–2025, thêm 49.589 vụ tháng 1–6/2026 (tạm thời) để so cùng kỳ.'))
            gr.HTML(dashboard())
        with gr.Tab('2 · Thử dự đoán'):
            gr.HTML(title('Thử dự đoán', 'Đoán một vụ đã xảy ra là nặng hay nhẹ (không dự báo tai nạn). Mô hình minh họa học từ dữ liệu 2021–2024.'))
            idx = gr.State(FIRST[1]); comp = {}; init = vals_of(FIRST[1])
            def field(c):
                if c in CAT: comp[c] = gr.Dropdown(choices(c), value=init[c], label=LABEL[c], info=INFO.get(c), min_width=150, interactive=True)
                else: comp[c] = gr.Number(value=init[c], label=LABEL[c], info=INFO.get(c), min_width=150, interactive=True)
            with gr.Row():
                with gr.Column(scale=7, min_width=560):
                    gr.HTML(step(1, 'Chọn một vụ va chạm có thật năm 2025 (mô hình chưa được học)'))
                    with gr.Row():
                        bk = gr.Button('Vụ nặng có thật (KSI)', elem_id='bk'); bs = gr.Button('Vụ nhẹ có thật (Slight)', elem_id='bs')
                    rec = gr.HTML(record_html(FIRST[1]))
                    gr.HTML(step(2, 'Thông tin vụ va chạm · có thể sửa để thử'))
                    for k in range(0, 9, 3):
                        with gr.Row():
                            for c in KEY[k:k+3]: field(c)
                    with gr.Accordion(f'Xem thêm {len(PORDER)-len(KEY)} thông tin khác', open=False):
                        with gr.Tabs():
                            for gname, cs in REST.items():
                                with gr.Tab(gname):
                                    for k in range(0, len(cs), 3):
                                        with gr.Row():
                                            for c in cs[k:k+3]: field(c)
                with gr.Column(scale=5, min_width=430):
                    gr.HTML(step(3, 'Bấm dự đoán và xem kết quả'))
                    run_btn = gr.Button('▶  DỰ ĐOÁN', elem_id='run'); restore = gr.Button('↺ Khôi phục dữ liệu gốc'); out = gr.HTML(EMPTY)
        with gr.Tab('3 · Kiểm tra qua các năm'):
            gr.HTML(title('Kiểm tra qua các năm', 'Cho mô hình học các năm trước rồi thi ở năm kế tiếp. Số lấy từ nghiên cứu của nhóm.'))
            with gr.Row():
                ty = gr.Radio([2023,2024,2025], value=2023, label='Năm kiểm tra'); tm = gr.Radio(MODELS, value=MODELS[0], label='Mô hình'); tk = gr.Dropdown(list(MET), value='ROC-AUC', label='Chỉ số trên biểu đồ')
            ti = gr.HTML()
            with gr.Row():
                with gr.Column(scale=3): tp = gr.Plot(show_label=False)
                with gr.Column(scale=2):
                    tt = gr.Dataframe(label='Kết quả của mô hình đang chọn', interactive=False)
                    gr.HTML("<p class='note'>— : chưa có số đã xác minh (LightGBM chỉ có ROC-AUC). 2026 nằm ở mục bổ sung bên dưới.</p>")
            gr.HTML("<div class='hd'><h2>Supplementary Evaluation – 2026</h2><span>Học 2021–2025, kiểm tra trên tháng 1–6/2026. Không nối vào đường xu hướng phía trên.</span></div>" + NOTE26)
            gr.Dataframe(table26(), interactive=False)
            gr.HTML("<p class='note'>HGB: trung bình 5 seed · LightGBM: trung bình xác suất 3 seed · 2025 của LightGBM chỉ có ROC-AUC đã xác minh. Nửa năm so với cả năm, chỉ nên đọc để tham khảo.</p>")
        with gr.Tab('4 · Chất lượng mô hình'):
            gr.HTML(title('Chất lượng mô hình', 'Mô hình minh họa (1 seed) được chấm trên các vụ năm 2025. ECE ở đây chia nhóm theo số vụ bằng nhau, khác định nghĩa ECE (khoảng xác suất đều nhau) ở tab 3 và trong paper.'))
            with gr.Row():
                em = gr.Radio(MODELS, value=MODELS[0], label='Mô hình'); th = gr.Slider(.05, .6, value=round(TH, 2), step=.01, label='Từ mức nào thì đoán là vụ nặng (KSI)')
            ei = gr.HTML(); ep = gr.Plot(show_label=False); el = gr.HTML()
            gr.HTML("<div class='hd'><h2>Calibration: 2025 và 2026</h2><span>Mô hình chính của nghiên cứu (HGB, trung bình 5 seed). Không đổi theo nút chọn phía trên, không so trực tiếp với mô hình minh họa 1 seed.</span></div>" + NOTE26)
            gr.Plot(calib26(), show_label=False)
            gr.HTML(f"<div class='strip'>Mô hình học lại đến 2025 chuyển từ đoán gần sát (CITL <b>{vn(YEARS[2025]['citl'],3)}</b>) sang <b>đoán KSI cao hơn thực tế</b> trên tháng 1–6/2026 (CITL <b>+{vn(Y26['models']['HistGradientBoosting']['citl'],3)}</b>). Riêng mô hình học đến 2024 có CITL +0,004 trên 2026 (seed 0), nên đây không phải quy luật cho mọi mô hình; nhóm chưa xác định được lý do.</div>")
        with gr.Tab('5 · Kết quả nghiên cứu'):
            gr.HTML(title('Kết quả nghiên cứu', 'Số từ kết quả nghiên cứu đã có; kết quả chính 2021–2025 ở trên, phát hiện bổ sung 2026 ở dưới.'))
            gr.HTML(INSIGHT)
            with gr.Row():
                with gr.Column(): gr.Plot(upd_fig(), show_label=False)
                with gr.Column(): gr.Plot(ibrs_fig(), show_label=False)
            gr.HTML("<div class='hd'><h2>Phát hiện bổ sung · 2026</h2></div>" + NOTE26)
            gr.HTML(kpis((vn(Y26['models']['HistGradientBoosting']['auc'], 3), 'ROC-AUC 2026 (2025: 0,721)', BLUE, ''), ("+" + vn(Y26['models']['HistGradientBoosting']['citl'], 3), 'CITL 2026: đoán cao hơn thực tế', AMBER, ''), ('26,8%', 'Tỷ lệ KSI T1–6/2026 (T1–6/2025: 26,0%)', CORAL, '')))
            gr.HTML("<h4>ROC-AUC thay đổi, T1–6/2023 → T1–6/2026 (seed 0, khoảng 95%)</h4>" + html_table(['Nhóm lực lượng', 'Thay đổi', 'Khoảng 95%'], Y26['groups']))
            gr.HTML("<h4>Ba cách cập nhật mô hình, kiểm tra trên T1–6/2026 (seed 0)</h4>" + html_table(['Cách làm', 'ROC-AUC', 'Brier', 'CITL'], Y26['update']))
            gr.HTML("<p class='note'>Học lại hằng năm vẫn có AUC cao nhất nhưng lợi thế về hiệu chỉnh ở 2025 không còn. Phân tích thăm dò, chưa hiệu chỉnh đa so sánh, không kết luận nhân quả. Toàn bộ bản ghi 2026 thiếu trunk_road_flag, chưa tách riêng ảnh hưởng.</p>")
            with gr.Accordion('Hạn chế và nguồn số', open=False):
                gr.Markdown('Chỉ gồm vụ cảnh sát đã ghi nhận · có dùng thông tin sau va chạm · chỉ 3 năm kiểm tra · so sánh cập nhật mô hình dùng 1 seed. Lợi thế của việc học lại hằng năm không lặp lại ở dữ liệu tạm tháng 1–6/2026. Kết quả là mối liên hệ quan sát, không phải nhân quả.\n\n' + R['_status'])
    inputs = [comp[c] for c in PORDER]; pick_out = [idx, rec, out, *inputs]
    bk.click(lambda: choose(FIRST[1]), None, pick_out); bs.click(lambda: choose(FIRST[0]), None, pick_out)
    restore.click(choose, idx, pick_out); run_btn.click(run, [idx, *inputs], out)
    for c in inputs: c.input(lambda: "<div class='empty'><b>Thông tin đã được sửa</b>Bấm <em>DỰ ĐOÁN</em> để tính lại.</div>", None, out, queue=False, show_progress='hidden')
    for ev, fn, i_, o_ in ((ty, temporal, [ty, tm, tk], [ti, tp, tt]),
                           (tm, temporal, [ty, tm, tk], [ti, tp, tt]), (tk, temporal, [ty, tm, tk], [ti, tp, tt]), (em, evaluate, [em, th], [ei, ep, el])):
        ev.change(fn, i_, o_)
    th.release(evaluate, [em, th], [ei, ep, el])
    for fn, i_, o_ in ((temporal, [ty, tm, tk], [ti, tp, tt]), (evaluate, [em, th], [ei, ep, el])): app.load(fn, i_, o_)

app.queue().launch(theme=theme, css=CSS, js="() => {const u=new URL(location); if(u.searchParams.get('__theme')!=='light'){u.searchParams.set('__theme','light'); location.replace(u)}}",
                   share=os.environ.get('SHARE', '1') == '1', show_error=True)
