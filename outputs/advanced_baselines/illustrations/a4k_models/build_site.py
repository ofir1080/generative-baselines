"""Build the multi-model A4K transfer page -> site/{index.html, s/*.jpg}.

    python build_site.py            (run from anywhere; needs PIL)

Every card is a reference -> sample dissolve rendered in the browser (WebGL2 Laplacian-pyramid cross-fade, same shader
and timing as the FLUX ControlNet tab of the "Phase Transfer Illustrations" gallery) from two sprite sheets:
ref_<k>.jpg and <model>_<k>.jpg, 50 tiles each (5 columns x 10 rows, 320 px tiles), tile i = pair_id i.
Cards whose sample image does not exist yet are left out (and listed), so the script can be re-run while jobs finish.
"""
import csv
import html
import json
from pathlib import Path

from PIL import Image

R = Path(__file__).resolve().parent
REPO = R.parents[3]
DATA = REPO / "data_release" / "images"
A4K = R.parent / "aesthetic4k"
SITE = R / "site"
TILE, COLS, ROWS = 320, 5, 10
PER = COLS * ROWS

# key, name, settings text, image path for a pair
MODELS = [
    ("flux1", "FLUX.1-dev", "50 steps · S = 0.9", lambda p: A4K / p["result_source"]),
    ("sdedit09", "FLUX.1-dev SDEdit, S = 0.9 (baseline)", "50 steps · noised reference, S = 0.9", None),
    ("sdedit095", "FLUX.1-dev SDEdit, S = 0.95 (baseline)", "50 steps · noised reference, S = 0.95", None),
    ("cn", "FLUX.1-dev + Canny ControlNet (baseline)", "50 steps · reference edges as the condition, scale 0.9", None),
    ("flux2", "FLUX.2 [klein] 4B", "30 steps · S = 0.96", None),
    ("flux3", "FLUX.3 Image Klein", "30 steps · S = 0.93", None),
    ("qwen1", "Qwen-Image", "20 steps · S = 0.913", None),
    ("qwen21", "Qwen-Image-2.1", "40 steps · S = 0.96", None),
    ("sdxl", "SDXL base 1.0", "50 steps · S = 0.85", None),
]


FOLDERS = {"sdedit09": "flux1_sdedit/sdedit_s0.9", "sdedit095": "flux1_sdedit/sdedit_s0.95"}  # else full/<key>
FLUX1_SEEDED = ("cn", "sdedit09", "sdedit095")   # same prompt, seed and noise as FLUX.1: they share its prompt-only image


def path_for(key, p):
    seed = 7000 + int(p["pair_id"])
    return R / "full" / FOLDERS.get(key, key) / f"p{int(p['pair_id']):04d}_r{int(p['ref_index']):04d}_seed{seed}.png"


def seed_for(key, p):
    return 7000 + int(p["pair_id"])


def sheets(name, paths):
    """paths: list of 200 (Path or None) -> s/<name>_<k>.jpg"""
    for k in range(len(paths) // PER):
        sh = Image.new("RGB", (TILE * COLS, TILE * ROWS), (200, 200, 200))
        for j, f in enumerate(paths[k * PER:(k + 1) * PER]):
            if f is not None and f.exists():
                im = Image.open(f).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
                sh.paste(im, ((j % COLS) * TILE, (j // COLS) * TILE))
        sh.save(SITE / "s" / f"{name}_{k}.jpg", quality=80, optimize=True)


def card(key, p, po=None):
    i = int(p["pair_id"])
    k, j = divmod(i, PER)
    c, r = j % COLS, j // COLS
    pos = f"{c * 100 / (COLS - 1):.4f}% {r * 100 / (ROWS - 1):.4f}%"
    title = html.escape(p["title"])
    return (f'<figure><div class="cn" role="img" aria-label="Reference morphing into the {key} sample: {title}" '
            f'data-i="{i}" data-sheet="s/{key}_{k}.jpg" data-ref="s/ref_{k}.jpg" style="background-position:{pos}"></div>'
            f'<div class="sbs{" three" if po else ""}"><div class="t" data-l="reference" data-b="s/ref_{k}.jpg" style="background-position:{pos}"></div>'
            f'<div class="t" data-l="sample" data-b="s/{key}_{k}.jpg" style="background-position:{pos}"></div>'
            + (f'<div class="t" data-l="prompt only" data-b="s/{po}_po_{k}.jpg" style="background-position:{pos}"></div>' if po else "")
            + '</div>'
            f'<figcaption><strong>{title}</strong>'
            f'<span class="id">ref {int(p["ref_index"]):04d} · seed {seed_for(key, p)}</span>'
            f'{html.escape(p["transferred_prompt"])}</figcaption></figure>')

SEED_BASES = [7000, 8000, 9000, 10000]


def seed_files(mode, p):
    """4 files (one per seed) for FLUX.1 method ('m') or prompt-only ('po') on pair p."""
    i, r = int(p["pair_id"]), int(p["ref_index"])
    out = []
    for B in SEED_BASES:
        d = R / "full" / ("flux1" if mode == "m" else "flux1_po") if B == 7000 else R / "full" / "seeds" / f"{mode}_{B}"
        out.append(d / f"p{i:04d}_r{r:04d}_seed{B + i}.png")
    return out


def seed_section(pairs):
    ids = [int(x.split(":")[0]) for x in (R / "pairs_seeds.txt").read_text().split()]
    sel = [pairs[i] for i in ids]
    if not all(f.exists() for p in sel for m in ("m", "po") for f in seed_files(m, p)):
        return None
    W, CH = 5, 15   # sheet = 5 columns (reference + 4 seeds) x up to CH pairs
    for mode in ("m", "po"):
        for k in range(0, len(sel), CH):
            chunk = sel[k:k + CH]
            sh = Image.new("RGB", (TILE * W, TILE * len(chunk)), (200, 200, 200))
            for r, p in enumerate(chunk):
                ref = DATA / "originals" / f"{int(p['ref_index']):04d}_0.png"
                for c, f in enumerate([ref] + seed_files(mode, p)):
                    sh.paste(Image.open(f).convert("RGB").resize((TILE, TILE), Image.LANCZOS), (c * TILE, r * TILE))
            sh.save(SITE / "s" / f"seeds_{mode}_{k // CH}.jpg", quality=82, optimize=True)

    def tile(mode, c, n, p):
        i = int(p["pair_id"])
        k, r = divmod(n, CH)
        H = min(CH, len(sel) - k * CH)
        lab = "reference" if c == 0 else f"{'λ=1' if mode == 'm' else 'λ=0'} · seed {SEED_BASES[c - 1] + i}"
        return (f'<div class="t" data-l="{lab}" style="background-image:url(s/seeds_{mode}_{k}.jpg);background-size:{W * 100}% {H * 100}%;'
                f'background-position:{c * 100 / (W - 1):.4f}% {(r * 100 / (H - 1)) if H > 1 else 0:.4f}%"></div>')
    rows = ""
    for r, p in enumerate(sel):
        top = "".join(tile("m", c, r, p) for c in range(W))
        bot = '<div class="t note">prompt only<br>(λ = 0)<br>no reference</div>' + "".join(tile("po", c, r, p) for c in range(1, W))
        rows += (f'<figure><div class="sbs five">{top}{bot}</div><figcaption><strong>{html.escape(p["title"])}</strong>'
                 f'{html.escape(p["transferred_prompt"])}</figcaption></figure>')
    body = f'<div class="sg">{rows}</div>'
    return ('<section class="model seedsec" id="seeds"><h2><button type="button" class="tog" aria-expanded="true" aria-controls="g-seeds">'
            f'<span class="chev" aria-hidden="true">▾</span>FLUX.1-dev: four seeds, phase transfer above prompt only<small>{len(sel)} pairs · seeds 7000, 8000, 9000, 10000 + pair id · 50 steps</small></button></h2>'
            f'<div class="sgw" id="g-seeds">{body}</div></section>')


CSS = """
:root{--bg:#f6f7f9;--fg:#1b1f24;--muted:#5f6772;--line:#dde1e6;--accent:#3b5bdb;--sans:Inter,system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111418;--fg:#e6e9ee;--muted:#98a1ad;--line:#262b32;--accent:#8ea6ff;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#111418;--fg:#e6e9ee;--muted:#98a1ad;--line:#262b32;--accent:#8ea6ff;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);padding-block:28px 48px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:1200px;margin:0 auto;display:grid;gap:20px}
h1{font-size:1.5rem;margin:0;text-wrap:balance}
p.lead{color:var(--muted);margin:0;max-width:72ch;line-height:1.55}
p.lead a{color:var(--accent)}
code{font-family:var(--mono);font-size:.85em;color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:22px}
figure{margin:0;display:grid;gap:8px;align-content:start;min-width:0}
figcaption{font-size:.8rem;color:var(--muted);line-height:1.45;display:grid;gap:2px}
figcaption strong{color:var(--fg);font-size:.95rem;font-weight:600}
h2{font-size:1.2rem;margin:0}
h2 small{font-family:var(--mono);font-size:.72rem;font-weight:400;color:var(--muted);margin-left:8px}
section.model{display:grid;gap:12px;border-top:1px solid var(--line);padding-top:20px}
.id{font-family:var(--mono);font-size:.72rem;color:var(--accent)}
nav{display:flex;flex-wrap:wrap;gap:8px}
nav a{font-size:.8rem;padding:4px 10px;border:1px solid var(--line);border-radius:999px;color:var(--fg);text-decoration:none}
nav a:hover{border-color:var(--accent);color:var(--accent)}
.cn{position:relative;overflow:hidden;width:100%;aspect-ratio:1;border-radius:6px;background-color:var(--line);background-size:500% 1000%}
.cn canvas{display:none;position:absolute;inset:0;width:100%;height:100%}
.cn canvas.on{display:block}
section.model{scroll-margin-top:64px}
.bar{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;border-bottom:1px solid var(--line)}
.seg{display:flex;gap:4px;align-items:center}
.seg .lab{font-size:.75rem;color:var(--muted);margin-right:4px}
.seg button{font:inherit;font-size:.78rem;padding:4px 10px;border:1px solid var(--line);border-radius:5px;background:transparent;color:var(--muted);cursor:pointer}
.seg button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:var(--bg)}
.tog{font:inherit;font-size:1.2rem;font-weight:600;color:var(--fg);background:none;border:0;padding:0;cursor:pointer;display:flex;align-items:baseline;gap:8px;text-align:left}
.tog:focus-visible,.seg button:focus-visible,nav a:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.tog small{font-family:var(--mono);font-size:.72rem;font-weight:400;color:var(--muted)}
.chev{display:inline-block;transition:transform .15s;font-size:.85rem;color:var(--muted)}
section.collapsed .chev{transform:rotate(-90deg)}
section.collapsed .grid{display:none}
.sbs{display:none;grid-template-columns:1fr 1fr;gap:4px}
.sbs .t{position:relative;aspect-ratio:1;border-radius:6px;background-color:var(--line);background-size:500% 1000%}
.sbs .t::after{content:attr(data-l);position:absolute;left:6px;top:6px;font-size:.68rem;line-height:1.5;background:rgba(0,0,0,.55);color:#fff;padding:0 7px;border-radius:999px}
.mode-sbs .cn{display:none}
.mode-sbs .sbs{display:grid}
.sbs.three{grid-template-columns:1fr 1fr 1fr}
.mode-sbs .grid{grid-template-columns:repeat(auto-fill,minmax(min(440px,100%),1fr))}
section.model.seedsec{display:none}
.mode-sbs section.model.seedsec{display:grid}
nav a.seedsec{display:none}
.mode-sbs nav a.seedsec{display:inline-block}
.sgw{display:grid;gap:28px}
.sh h3{font-size:1rem;margin:0 0 10px}
.sh h3 small{font-family:var(--mono);font-size:.72rem;font-weight:400;color:var(--muted);margin-left:8px}
.sg{display:grid;gap:14px}
.sbs.five{grid-template-columns:repeat(5,1fr);gap:3px}
.sbs.five .t.note{display:flex;align-items:center;justify-content:center;text-align:center;font-size:.72rem;color:var(--muted);line-height:1.4;background:none;border:1px dashed var(--line)}
.sbs.five .t.note::after{display:none}
.sbs.five .t::after{font-size:.62rem;padding:0 6px;left:4px;top:4px}
section.collapsed .sgw{display:none}
.mode-sbs .grid.po{grid-template-columns:repeat(auto-fill,minmax(min(600px,100%),1fr))}
"""

UI = r"""
(function(){
var root=document.querySelector('main');
function each(sel,f){Array.prototype.forEach.call(document.querySelectorAll(sel),f);}
function setView(v){root.classList.toggle('mode-sbs',v==='sbs');
  each('[data-view]',function(b){b.setAttribute('aria-pressed',String(b.getAttribute('data-view')===v));});}
each('[data-view]',function(b){b.onclick=function(){setView(b.getAttribute('data-view'));};});
function setOpen(sec,open){sec.classList.toggle('collapsed',!open);sec.querySelector('.tog').setAttribute('aria-expanded',String(open));}
each('section.model',function(s){s.querySelector('.tog').onclick=function(){setOpen(s,s.classList.contains('collapsed'));};});
each('[data-all]',function(b){b.onclick=function(){var o=b.getAttribute('data-all')==='expand';each('section.model',function(s){setOpen(s,o);});};});
each('nav a',function(a){a.onclick=function(e){var s=document.getElementById(a.getAttribute('href').slice(1));if(!s)return;
  e.preventDefault();setOpen(s,true);s.scrollIntoView({behavior:'smooth',block:'start'});};});
})();
"""

# Same WebGL2 pyramid dissolve as the gallery's ControlNet tab; tiles come from sprite sheets (COLS x ROWS per sheet).
JS = r"""
(function(){
var SPREAD=0.45,TR=2.5,HOLD=0.8,PERIOD=2*(TR+HOLD),TILE=320,COLS=5,PER=50;
var cards=Array.prototype.slice.call(document.querySelectorAll('.cn[data-i]'));
if(!cards.length)return;
// show the sample tile once a card is near the screen (so the sheets of far-away sections are not fetched yet)
function setbg(d){if(!d.style.backgroundImage)d.style.backgroundImage='url('+d.dataset.sheet+')';
  Array.prototype.forEach.call(d.parentNode.querySelectorAll('.t'),function(t){if(!t.style.backgroundImage)t.style.backgroundImage='url('+t.dataset.b+')';});}
if('IntersectionObserver' in window){
  var bg=new IntersectionObserver(function(es){es.forEach(function(e){if(!e.isIntersecting)return;
    var f=e.target;setbg(f.querySelector('.cn'));bg.unobserve(f);});},{rootMargin:'800px'});
  cards.forEach(function(d){bg.observe(d.parentNode);});
}else{cards.forEach(setbg);}
if(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches)return;
var glc=document.createElement('canvas');glc.width=glc.height=TILE;
var gl=glc.getContext('webgl2',{premultipliedAlpha:false,antialias:false});
if(!gl||!('IntersectionObserver' in window))return;
var VS='#version 300 es\nin vec2 p;out vec2 uv;void main(){uv=vec2(p.x*.5+.5,.5-p.y*.5);gl_Position=vec4(p,0.,1.);}';
var FS='#version 300 es\nprecision highp float;in vec2 uv;out vec4 o;uniform sampler2D A,B;uniform float t;\n'+
'float sm(float x){x=clamp(x,0.,1.);return x*x*x*(x*(6.*x-15.)+10.);}\n'+
'void main(){vec3 a[7],b[7];for(int i=0;i<7;i++){a[i]=textureLod(A,uv,float(i)).rgb;b[i]=textureLod(B,uv,float(i)).rgb;}\n'+
'vec3 c=vec3(0.);for(int i=0;i<7;i++){float k=float(6-i)/6.;float al=sm((t-'+SPREAD+'*k)/(1.-'+SPREAD+'));\n'+
'vec3 pa=a[i],pb=b[i];if(i<6){pa-=a[i+1];pb-=b[i+1];}c+=(1.-al)*pa+al*pb;}\n'+
'o=vec4(clamp(c,0.,1.),1.);}';
function sh(type,src){var s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s;}
var prog;
try{prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS));
  gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(prog));}
catch(e){return;}
gl.useProgram(prog);
var buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
var loc=gl.getAttribLocation(prog,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);
gl.uniform1i(gl.getUniformLocation(prog,'A'),0);gl.uniform1i(gl.getUniformLocation(prog,'B'),1);
var uT=gl.getUniformLocation(prog,'t');
var tmp=document.createElement('canvas');tmp.width=tmp.height=TILE;var tctx=tmp.getContext('2d');
var sheets={};
function sheet(name,cb){var s=sheets[name];
  if(s&&s.done){cb();return;}
  if(!s){s=sheets[name]={img:new Image(),done:false,cbs:[]};s.img.onload=function(){s.done=true;s.cbs.splice(0).forEach(function(f){f();});};s.img.src=name;}
  s.cbs.push(cb);}
function tex(unit,name,i){
  var s=sheets[name].img,j=i%PER,tx=gl.createTexture();
  tctx.drawImage(s,(j%COLS)*TILE,Math.floor(j/COLS)*TILE,TILE,TILE,0,0,TILE,TILE);
  gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,tx);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,tmp);gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  return tx;}
cards.forEach(function(d){
  var cv=document.createElement('canvas');cv.width=cv.height=TILE;d.appendChild(cv);
  d._st={d:d,cv:cv,ctx:cv.getContext('2d'),i:+d.dataset.i,vis:false,ta:null,tb:null,t0:0};
});
function release(st){if(st.ta){gl.deleteTexture(st.ta);gl.deleteTexture(st.tb);st.ta=st.tb=null;}st.cv.className='';}
function frameT(ms){var u=(ms/1000)%PERIOD;
  if(u<HOLD)return 0;u-=HOLD;if(u<TR)return u/TR;u-=TR;if(u<HOLD)return 1;u-=HOLD;return 1-u/TR;}
var running=false;
function tick(now){
  var any=false;
  cards.forEach(function(d){var st=d._st;
    if(!st.vis){if(st.ta)release(st);return;}
    any=true;
    if(!st.ta){var r=sheets[d.dataset.ref],c=sheets[d.dataset.sheet];
      if(!r||!r.done||!c||!c.done)return;
      st.ta=tex(0,d.dataset.ref,st.i);st.tb=tex(1,d.dataset.sheet,st.i);st.t0=now;}
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,st.ta);
    gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,st.tb);
    gl.uniform1f(uT,frameT(now-st.t0));
    gl.viewport(0,0,TILE,TILE);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    st.ctx.drawImage(glc,0,0);st.cv.className='on';});
  if(any)requestAnimationFrame(tick);else running=false;}
function wake(){if(!running){running=true;requestAnimationFrame(tick);}}
var io=new IntersectionObserver(function(es){es.forEach(function(e){var st=e.target._st;st.vis=e.isIntersecting;
  if(st.vis){sheet(st.d.dataset.ref,wake);sheet(st.d.dataset.sheet,wake);wake();}});},{rootMargin:'100px'});
cards.forEach(function(d){io.observe(d);});
})();
"""


def main():
    (SITE / "s").mkdir(parents=True, exist_ok=True)
    pairs = list(csv.DictReader(open(DATA / "pairs.csv")))
    assert [int(p["pair_id"]) for p in pairs] == list(range(200))

    sheets("ref", [DATA / "originals" / f"{int(p['ref_index']):04d}_0.png" for p in pairs])
    secs, nav, missing = [], [], {}
    seeds = seed_section(pairs)
    if seeds:
        secs.append(seeds)
        nav.append('<a class="seedsec" href="#seeds">FLUX.1 seeds</a>')
    for key, name, setting, _ in MODELS:
        paths = [path_for(key, p) for p in pairs]
        have = [f.exists() for f in paths]
        missing[key] = 200 - sum(have)
        sheets(key, paths)
        po = "flux1" if key in FLUX1_SEEDED else key
        po_paths = [R / "full" / f"{po}_po" / path_for(key, p).name for p in pairs]
        has_po = all(f.exists() for f in po_paths)
        if has_po:
            sheets(f"{po}_po", po_paths)
        cards = "".join(card(key, p, po if has_po else None) for p, ok in zip(pairs, have) if ok)
        if key == "cn" and not all(have):   # baseline not generated yet: leave the section out
            continue
        secs.append(f'<section class="model" id="{key}"><h2><button type="button" class="tog" aria-expanded="true" aria-controls="g-{key}">'
                    f'<span class="chev" aria-hidden="true">▾</span>{html.escape(name)}<small>{setting}</small></button></h2>'
                    f'<div class="grid{" po" if has_po else ""}" id="g-{key}">{cards}</div></section>')
        nav.append(f'<a href="#{key}">{html.escape(name)}</a>')

    lead1 = ("The same 200 Aesthetic-4K evaluation images and transfer prompts, run through six text-to-image models with "
             "reference-phase injection (<code>λ=1, chroma_direct, phase-only, keep_dc</code>, injected once at the first "
             "noise level ≤ S). Each sample takes its layout from the reference image and its content and colours from the "
             "prompt. The reference is centre-cropped to a square. In each clip the reference morphs into the sample and "
             "back, using a coarse-to-fine pyramid dissolve (rendered in your browser from image sheets): the shared layout "
             "stays still while the content changes. The View switch shows the reference and the sample side by side instead (for FLUX.1, the SDEdit and the ControlNet baselines, which share a seed, also the prompt-only image: same prompt and seed, no reference), "
             "and each model's section can be collapsed. In the side-by-side view a first section also shows FLUX.1-dev on 60 pairs with four seeds each: phase transfer (λ=1) with the prompt-only result (λ=0) directly below it.")
    lead2 = ("All six models get exactly the same treatment: one run per pair with seed <code>7000 + pair id</code>, "
             "the same 200 prompts, no retries and no picking, so failures are included. S is chosen per model from a "
             "5-pair grid: the strongest layout transfer that still gives clean images. Each section's header shows its "
             "steps and S.")
    if 'id="sdedit09"' in "".join(secs):
        lead2 += (" The two SDEdit sections are a second FLUX.1-dev baseline: the reference image's own latent is noised to "
                  "level S and denoised with the new prompt (no phase injection), with the same prompt and seed.")
    if 'id="cn"' in "".join(secs):
        lead2 += (" The ControlNet section is a structure-conditioned baseline for comparison: FLUX.1-dev with a "
                  "Canny ControlNet that receives the edges of the reference (scale 0.9), with the same prompt and seed.")
    page = (f'<!DOCTYPE html><html><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1">'
            f'<title>A4K phase transfer across models</title>'
            '<meta name="claude:search" content="A gallery of 200 pairs × up to 9 setups of reference-to-sample image transitions: 200 Aesthetic-4K evaluation images and their transfer prompts, each run through six text-to-image models (FLUX.1, FLUX.2, FLUX.3, Qwen-Image, Qwen-Image-2.1, SDXL) with reference-phase injection, plus FLUX.1 SDEdit and ControlNet baselines. Each card dissolves the reference into the generated sample and back. Also known as an image structure transfer or layout transfer comparison, shown as a light grid of looping cards.">'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono&display=swap">'
            f'<style>{CSS}</style></head><body><main><h1>Phase transfer across models: the A4K evaluation set</h1>'
            f'<p class="lead">{lead1}</p><p class="lead">{lead2}</p><div class="bar"><div class="seg" role="group" aria-label="View"><span class="lab">View</span>'
            '<button type="button" data-view="trans" aria-pressed="true">Transition</button>'
            '<button type="button" data-view="sbs" aria-pressed="false">Side by side</button></div>'
            f'<nav>{"".join(nav)}</nav><div class="seg"><button type="button" data-all="collapse">Collapse all</button>'
            '<button type="button" data-all="expand">Expand all</button></div></div>'
            f'{"".join(secs)}</main><script>{UI}</script><script>{JS}</script></body></html>')
    (SITE / "index.html").write_text(page)
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print("missing samples per model:", missing)
    print(f"site: {len(list(SITE.rglob('*.jpg')))} sheets + index.html, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
