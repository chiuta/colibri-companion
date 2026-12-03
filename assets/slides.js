/* Slide mode for the presentation page: turns the page into PowerPoint-style slides.
   Nothing is fetched; slides are built from the page itself, so they follow the chosen language.
   Long grids, galleries, FAQ lists and the comparison table are split over several slides,
   and every table slide repeats the table header. */
(function(){
"use strict";
var $=function(s,r){return (r||document).querySelector(s)};
var $$=function(s,r){return [].slice.call((r||document).querySelectorAll(s))};
function tr(k,fb){var l=document.documentElement.lang,I=window.I18N||{};var d=I[l]||{};return d[k]!==undefined?d[k]:((I.en||{})[k]||fb||"")}
var ICON={
 slides:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/></svg>',
 prev:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 5l-7 7 7 7"/></svg>',
 next:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 5l7 7-7 7"/></svg>',
 toc:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h16"/></svg>',
 fs:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
 x:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>'
};

/* ---- button in the header ---- */
var bar=$("header.top .wrap"), btn=document.createElement("button");
btn.type="button"; btn.id="slideBtn"; btn.className="slbtn";
btn.innerHTML=ICON.slides+'<span data-i="sl_on">Slides</span>';
bar.insertBefore(btn,$("#lang"));

/* ---- deck skeleton ---- */
var deck=document.createElement("div");
deck.id="deck"; deck.className="deck"; deck.hidden=true; deck.setAttribute("role","dialog"); deck.setAttribute("aria-modal","true"); deck.tabIndex=-1;
deck.innerHTML=
 '<div class="dk-top"><button type="button" class="dk-ic" id="dkToc" aria-expanded="false" aria-controls="dkNav">'+ICON.toc+'<span data-i="sl_toc">Contents</span></button>'+
 '<div class="dk-ttl" id="dkTtl"></div><div class="dk-cnt" id="dkCnt" aria-live="polite"></div>'+
 '<button type="button" class="dk-ic" id="dkFs">'+ICON.fs+'<span data-i="sl_fs">Full screen</span></button>'+
 '<button type="button" class="dk-ic dk-x" id="dkX">'+ICON.x+'<span data-i="sl_off">Close slides</span></button></div>'+
 '<div class="dk-body"><nav class="dk-nav" id="dkNav" hidden aria-label="Contents"></nav>'+
 '<div class="dk-stage" id="dkStage"><div class="dk-slide" id="dkSlide"></div></div></div>'+
 '<div class="dk-bot"><button type="button" class="dk-arr" id="dkPrev">'+ICON.prev+'<span data-i="sl_prev">Previous</span></button>'+
 '<div class="dk-prog" aria-hidden="true"><i id="dkBar"></i></div>'+
 '<button type="button" class="dk-arr" id="dkNext"><span data-i="sl_next">Next</span>'+ICON.next+'</button></div>';
document.body.appendChild(deck);
var stage=$("#dkStage"), slideEl=$("#dkSlide"), nav=$("#dkNav");

function labels(){[].slice.call(document.querySelectorAll('#deck [data-i], #slideBtn [data-i]')).forEach(function(e){var v=tr(e.getAttribute('data-i'));if(v)e.textContent=v})}
labels();
var slides=[], idx=0, open=false, lastFocus=null;

/* ---- helpers ---- */
function clone(n){var c=n.cloneNode(true); if(c.removeAttribute)c.removeAttribute("id"); $$("[id]",c).forEach(function(e){e.removeAttribute("id")}); return c}
function balanced(n,per){var k=Math.max(1,Math.ceil(n/per)),sz=Math.ceil(n/k),out=[];for(var i=0;i<n;i+=sz)out.push([i,Math.min(n,i+sz)]);return out}
function textOf(el){return el?(el.textContent||"").replace(/\s+/g," ").trim():""}
function sty(sec){var cs=getComputedStyle(sec);return {bg:cs.backgroundImage!=="none"?cs.backgroundImage:"",bgc:cs.backgroundColor,fg:cs.color}}
function wrap(nodes){var d=document.createElement("div");d.className="dk-in";nodes.forEach(function(n){d.appendChild(n)});return d}

/* ---- building the slides from the live page ---- */
function build(){
 var W=stage.clientWidth||innerWidth, H=stage.clientHeight||innerHeight;
 var per=(W>=900&&H>=700)?6:(W>=640?4:3);
 slides=[];
 function add(s){s.i=slides.length;slides.push(s)}
 var hero=$("#top.hero");
 if(hero) add({sec:"top",title:textOf($("h1",hero)),node:wrap([clone(hero)]),cls:"sl-hero"});
 var bad=$(".badges");
 if(bad) add({sec:"top",title:tr("nav_steps","Overview"),node:wrap([clone(bad)]),cls:"sl-badges",nolead:true});
 $$("main > section").forEach(function(sec){
  var id=sec.id, st=sty(sec), wr=$(".wrap",sec), head=$(".sec-head",wr), htxt=textOf($("h2",head));
  var kids=[].slice.call(wr.children).filter(function(k){return k!==head});
  function S(extra){var s={sec:id,title:htxt,bg:st.bg,bgc:st.bgc,fg:st.fg};for(var k in extra)s[k]=extra[k];add(s)}
  function hd(part,tot){var h=clone(head);if(tot>1){var h2=$("h2",h);var sp=document.createElement("span");sp.className="dk-part";sp.textContent=" ("+part+"/"+tot+")";h2.appendChild(sp)}return h}
  if(id==="videos"){
   var tabs=$$(".vtabs button",wr);
   tabs.forEach(function(b,i){
    var v=document.createElement("div");v.className="player";
    var vd=document.createElement("video");vd.controls=true;vd.setAttribute("playsinline","");vd.preload="none";vd.setAttribute("crossorigin","anonymous");
    vd.poster="assets/videos/tutorial-"+b.dataset.v+".jpg";vd.innerHTML='<source src="assets/videos/tutorial-'+b.dataset.v+'.mp4" type="video/mp4"><track kind="subtitles" src="assets/subs/tutorial-'+b.dataset.v+"."+document.documentElement.lang+'.vtt" srclang="'+document.documentElement.lang+'" default>';
    v.appendChild(vd);
    var t=document.createElement("h3");t.className="dk-vt";t.setAttribute("data-i",b.getAttribute("data-i"));t.textContent=b.textContent;
    S({node:wrap([hd(i+1,tabs.length),t,v]),sub:b.textContent});
   });
   return;
  }
  if(id==="compare"){
   var tbl=$("table.cmp",wr), th=$$("thead th",tbl), rows=$$("tbody tr",tbl);
   var intro=kids.filter(function(k){return k.classList.contains("vnote")&&!k.querySelector("a")});
   var legend=intro[1]||intro[0], lead=intro[0];
   S({node:wrap([clone(head)].concat(intro.map(clone))),sub:""});
   var rowsPer=Math.max(4,Math.min(14,Math.floor((H-260)/36)));
   var colsCap=Math.max(2,Math.min(8,Math.floor((W-300-130-80)/118)));
   var others=th.length-2, groups=balanced(others,colsCap), rr=balanced(rows.length,rowsPer);
   groups.forEach(function(g,gi){
    var a=2+g[0], b=2+g[1], cols=[0,1].concat(Array.apply(null,Array(b-a)).map(function(_,i){return a+i}));
    var names=th.slice(a,b).map(textOf), gname=names[0]+(names.length>1?" – "+names[names.length-1]:"");
    rr.forEach(function(r,ri){
     var t=document.createElement("table");t.className="cmp";
     var thd=document.createElement("thead"),h=document.createElement("tr");
     cols.forEach(function(c){h.appendChild(th[c].cloneNode(true))});thd.appendChild(h);t.appendChild(thd);
     var tb=document.createElement("tbody");
     rows.slice(r[0],r[1]).forEach(function(row){var tr2=document.createElement("tr"),cs=row.children;cols.forEach(function(c){tr2.appendChild(cs[c].cloneNode(true))});tb.appendChild(tr2)});
     t.appendChild(tb);
     var w=document.createElement("div");w.className="cmpw";w.appendChild(t);
     var cap=document.createElement("p");cap.className="vnote dk-cap";cap.textContent=gname+" · "+(r[0]+1)+"–"+r[1]+" / "+rows.length;
     var h2=document.createElement("h2");h2.className="dk-h2";h2.setAttribute("data-i","cmp_title");h2.textContent=textOf($("h2",head));
     var nodes=[h2,w,cap];if(legend&&legend!==lead)nodes.push(clone(legend));
     S({node:wrap(nodes),sub:ri===0?gname:null,subTitle:gname});
    });
   });
   return;
  }
  /* generic: flow nodes + chunkable blocks */
  var CH=function(k){return k.classList.contains("grid")||k.classList.contains("gal")||k.classList.contains("faq")||k.classList.contains("dls")};
  var perFor=function(k){if(k.classList.contains("faq"))return W>=900?4:3;if(k.classList.contains("gal"))return W>=900&&H>=700?4:2;if(k.classList.contains("dls"))return W>=900?4:2;return per};
  var lead=[], made=0, pend=[];
  function flush(){ // trailing flow nodes -> slides
   var groups=[];
   lead.forEach(function(n){var big=n.classList&&(n.classList.contains("first")||n.classList.contains("two")||n.classList.contains("tut")||n.tagName==="FIGURE");
    if(big||!groups.length)groups.push([n]);else groups[groups.length-1].push(n)});
   groups.forEach(function(g){pend.push(g)});lead=[];
  }
  var emitted=[];
  kids.forEach(function(k){
   if(CH(k)){
    var items=[].slice.call(k.children), ch=balanced(items.length,perFor(k));
    ch.forEach(function(c,ci){
     var box=k.cloneNode(false);box.removeAttribute("id");items.slice(c[0],c[1]).forEach(function(it){box.appendChild(clone(it))});
     emitted.push({lead:ci===0?lead.slice():[],lead0:lead.slice(),box:box,ci:ci,n:ch.length});
    });
    lead=[];
   }else lead.push(k);
  });
  flush();
  var total=emitted.length+pend.length;
  emitted.forEach(function(e,i){
   var nodes=[hd(i+1,total>1&&emitted.length>1?emitted.length:1)];
   e.lead0.forEach(function(n){nodes.push(clone(n))});nodes.push(e.box);
   S({node:wrap(nodes),sub:null});
  });
  if(!emitted.length&&!pend.length)pend.push([]);
  pend.forEach(function(g){S({node:wrap([clone(head)].concat(g.map(clone))),sub:null})});
 });
 var fin=$(".final");
 if(fin) add({sec:"final",title:textOf($("h2",fin)),node:wrap([clone(fin)]),cls:"sl-final"});
}

/* ---- navigation menu ---- */
function buildNav(){
 nav.innerHTML="";
 var ul=document.createElement("ul"),seen={};
 slides.forEach(function(s,i){
  var first=!seen[s.sec]; seen[s.sec]=true;
  if(!first&&!s.sub)return;
  var li=document.createElement("li");if(!first)li.className="sub";
  var b=document.createElement("button");b.type="button";b.dataset.go=i;
  b.innerHTML='<b></b><span></span>';
  $("b",b).textContent=first?(s.title||"…"):(s.sub||"");
  $("span",b).textContent=String(i+1);
  li.appendChild(b);ul.appendChild(li);
 });
 nav.appendChild(ul);
}

/* ---- showing a slide ---- */
function fit(){
 var inn=$(".dk-in",slideEl);if(!inn)return;
 inn.style.zoom="";
 var h=stage.clientHeight-44,sh=inn.scrollHeight,w=stage.clientWidth-48,sw=inn.scrollWidth;
 var z=Math.min(1,h/Math.max(sh,1),w/Math.max(sw,1));
 if(z<0.98)inn.style.zoom=Math.max(.6,z).toFixed(3);
}
function show(i,noHash){
 if(!slides.length)return;
 idx=Math.max(0,Math.min(slides.length-1,i));
 var s=slides[idx];
 slideEl.className="dk-slide "+(s.cls||"")+" sid-"+s.sec;
 slideEl.style.backgroundImage=s.bg||"";slideEl.style.backgroundColor=s.cls?"":(s.bgc||"");slideEl.style.color=s.cls?"":(s.fg||"");
 slideEl.innerHTML="";slideEl.appendChild(s.node);
 stage.scrollTop=0;
 $("#dkTtl").textContent=(s.subTitle?s.title+" · "+s.subTitle:s.title)||"";
 $("#dkCnt").textContent=(idx+1)+" / "+slides.length;
 $("#dkBar").style.width=((idx+1)/slides.length*100)+"%";
 $("#dkPrev").disabled=idx===0;$("#dkNext").disabled=idx===slides.length-1;
 $$("#dkNav button").forEach(function(b){var on=false;b.removeAttribute("aria-current");
  var g=+b.dataset.go,nx=null;
  var all=$$("#dkNav button");
  var j=all.indexOf(b);nx=all[j+1]?+all[j+1].dataset.go:slides.length;
  if(idx>=g&&idx<nx){b.setAttribute("aria-current","true");}});
 requestAnimationFrame(fit);
 if(!noHash)try{history.replaceState(null,"","#slide-"+(idx+1))}catch(e){}
}
function goSec(id){for(var i=0;i<slides.length;i++)if(slides[i].sec===id){show(i);return true}return false}

/* ---- open / close ---- */
var inertEls=["header.top","main","footer"];
function setInert(v){inertEls.forEach(function(q){var e=$(q);if(e){if("inert" in e)e.inert=v;else e.setAttribute("aria-hidden",v)}})}
function start(at){
 if(open)return;open=true;lastFocus=document.activeElement;
 deck.hidden=false;document.documentElement.classList.add("dk-on");setInert(true);
 btn.setAttribute("aria-pressed","true");
 build();buildNav();
 var n=typeof at==="number"?at:0;show(n);
 deck.focus();
}
function stop(){
 if(!open)return;open=false;
 if(document.fullscreenElement&&document.exitFullscreen)try{document.exitFullscreen()}catch(e){}
 $$("video",deck).forEach(function(v){try{v.pause()}catch(e){}});
 deck.hidden=true;document.documentElement.classList.remove("dk-on");setInert(false);
 btn.setAttribute("aria-pressed","false");
 try{history.replaceState(null,"",location.pathname+location.search)}catch(e){}
 if(lastFocus&&lastFocus.focus)lastFocus.focus();
}
function rebuild(){
 if(!open)return;
 var s=slides[idx],sec=s&&s.sec,rel=0;
 for(var i=0;i<slides.length;i++)if(slides[i].sec===sec){rel=idx-i;break}
 build();buildNav();
 var first=-1,cnt=0;slides.forEach(function(x,i){if(x.sec===sec){if(first<0)first=i;cnt++}});
 show(first<0?0:first+Math.min(rel,cnt-1),true);
}

/* ---- events ---- */
btn.addEventListener("click",function(){start(0)});
$("#dkX").addEventListener("click",stop);
$("#dkPrev").addEventListener("click",function(){show(idx-1)});
$("#dkNext").addEventListener("click",function(){show(idx+1)});
$("#dkToc").addEventListener("click",function(){var h=nav.hidden;nav.hidden=!h;this.setAttribute("aria-expanded",String(h));deck.classList.toggle("dk-toc",h);setTimeout(fit,60)});
$("#dkFs").addEventListener("click",function(){
 if(document.fullscreenElement){document.exitFullscreen()}else if(deck.requestFullscreen){deck.requestFullscreen().catch(function(){})}
});
nav.addEventListener("click",function(e){var b=e.target.closest("button[data-go]");if(!b)return;show(+b.dataset.go);if(innerWidth<760){nav.hidden=true;deck.classList.remove("dk-toc");$("#dkToc").setAttribute("aria-expanded","false")}});
deck.addEventListener("keydown",function(e){
 if(e.target.matches&&e.target.matches("video,input,select,textarea"))return;
 var k=e.key;
 if(k==="Escape"){if(!nav.hidden&&innerWidth<760){$("#dkToc").click()}else stop();e.preventDefault()}
 else if(k==="ArrowRight"||k==="PageDown"||(k===" "&&!e.shiftKey)){show(idx+1);e.preventDefault()}
 else if(k==="ArrowLeft"||k==="PageUp"||(k===" "&&e.shiftKey)){show(idx-1);e.preventDefault()}
 else if(k==="Home"){show(0);e.preventDefault()}
 else if(k==="End"){show(slides.length-1);e.preventDefault()}
 else if(k==="f"||k==="F"){$("#dkFs").click()}
 else if(k==="m"||k==="M"||k==="c"||k==="C"){$("#dkToc").click()}
});
/* swipe */
var tx=null,ty=0;
stage.addEventListener("touchstart",function(e){if(e.touches.length===1){tx=e.touches[0].clientX;ty=e.touches[0].clientY}},{passive:true});
stage.addEventListener("touchend",function(e){if(tx===null)return;var t=e.changedTouches[0],dx=t.clientX-tx,dy=t.clientY-ty;tx=null;
 if(Math.abs(dx)>60&&Math.abs(dx)>Math.abs(dy)*1.5){show(idx+(dx<0?1:-1))}},{passive:true});
/* links and buttons inside cloned slides */
slideEl.addEventListener("click",function(e){
 var a=e.target.closest("a[href]");
 if(a){var h=a.getAttribute("href");if(h.charAt(0)==="#"){e.preventDefault();var id=h.slice(1);if(id==="top"||!goSec(id)){show(0)}}return}
 var z=e.target.closest("[data-zoom]");
 if(z){var dlg=$("#zoom"),im=$("img",dlg),own=z.querySelector("img");im.src="assets/img/"+z.dataset.zoom+".webp";im.alt=own?own.alt:"";dlg.setAttribute("aria-label",im.alt);dlg.showModal();return}
 var c=e.target.closest(".cp");
 if(c){var code=c.parentNode.querySelector("code");if(code&&navigator.clipboard)navigator.clipboard.writeText(code.textContent).then(function(){var o=c.textContent;c.textContent="✓";setTimeout(function(){c.textContent=o},1400)},function(){})}
 var th=e.target.closest(".themes button");
 if(th){var im2=$(".hero-shot img",slideEl);$$(".themes button",slideEl).forEach(function(x){x.setAttribute("aria-pressed",x===th)});if(im2)im2.src="assets/img/"+(th.dataset.theme==="dark"?"dark":"chat")+".webp"}
});
/* language or window size changes while the deck is open */
new MutationObserver(function(){labels();if(open)setTimeout(rebuild,0)}).observe(document.documentElement,{attributes:true,attributeFilter:["lang"]});
var rt=null;
addEventListener("resize",function(){if(!open)return;clearTimeout(rt);rt=setTimeout(rebuild,250)});
document.addEventListener("fullscreenchange",function(){if(open){clearTimeout(rt);rt=setTimeout(rebuild,200)}});
/* deep link */
var m=location.hash.match(/^#slide-(\d+)$/);
if(m)setTimeout(function(){start(Math.max(0,+m[1]-1))},0);
})();
