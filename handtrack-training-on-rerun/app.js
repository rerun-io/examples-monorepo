
(()=>{const root=document.querySelector('.codemap');if(!root)return;const D=JSON.parse(root.dataset.cm);
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches,insp=root.querySelector('.cm-insp'),$$=s=>[...root.querySelectorAll(s)];
const E=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])),N=f=>D.names[f]||f,fmt=n=>n.toLocaleString('en-US');
const clear=()=>{$$('.hl').forEach(e=>e.classList.remove('hl'));root.classList.remove('focus')};
const folder=(f,anim)=>{if(!D.folders[f])return;root.dataset.f=f;$$('.cm-fchip').forEach(b=>b.setAttribute('aria-pressed',b.dataset.f===f));
 root.querySelector('.cm-tmh').textContent=N(f)+' · '+fmt(D.folders[f].lines)+' lines in '+D.folders[f].files+' files';
 if(anim&&!reduced){const t=root.querySelector('.cm-tm');t.classList.remove('tm-anim');void t.getBoundingClientRect();t.classList.add('tm-anim')}};
const imp=l=>'<li><code>'+E(l[0])+':'+l[1]+'</code> '+E(l[2])+(l[3]?' <em>inside a function</em>':'')+'</li>';
const stageBtn=id=>{const s=D.stages[id];return '<button type="button" class="cm-chip" data-stage="'+id+'">'+E(s.title)+'</button>'};
function showFolder(f){clear();folder(f,true);root.querySelector('.cm-node[data-f="'+f+'"]')?.classList.add('hl');const v=D.folders[f];
 const lst=o=>Object.entries(o).sort((a,b)=>b[1]-a[1]).map(([k,n])=>E(N(k))+' '+n+(D.layer[k]<D.layer[f]&&o===v.out?' <b class="up">↑</b>':'')).join(' · ')||'none';
 insp.innerHTML='<h4>'+E(N(f))+'/ <span>'+D.lname[D.layer[f]]+' layer</span></h4><p>'+fmt(v.lines)+' lines in '+v.files+' files · '+v.tests+' tests in '+v.tfiles+' test files ('+fmt(v.tlines)+' lines)</p>'
 +'<p><b>imports</b> '+lst(v.out)+'</p><p><b>imported by</b> '+lst(v.in)+'</p>'}
function showEdge(i,keep){const e=D.edges[i];if(!keep)clear();$$('.cm-e[data-e="'+i+'"]').forEach(p=>p.classList.add('hl'));
 insp.innerHTML='<h4>'+E(N(e.src))+' → '+E(N(e.dst))+' <span>'+e.n+' import'+(e.n>1?'s':'')+(e.kind==='up'?' · <b class="up">goes up a layer</b>':e.kind==='same'?' · same layer':'')+'</span></h4><ul class="cm-imps">'+e.lines.map(imp).join('')+'</ul>'}
function showFile(p){clear();const fo=D.files[p];if(!fo)return;folder(fo.folder,false);root.querySelector('.tm-r[data-p="'+CSS.escape(p)+'"]')?.classList.add('hl');
 root.querySelector('.cm-node[data-f="'+fo.folder+'"]')?.classList.add('hl');
 insp.innerHTML='<h4>'+E(p)+' <span>'+fmt(fo.lines)+' lines'+(fo.lines>D.big?' · <b class="up">over '+D.big+'</b>':'')+'</span></h4>'
 +(fo.stages.length?'<p>Serves '+fo.stages.length+' pipeline stage'+(fo.stages.length>1?'s':'')+':</p><div class="cm-chips">'+fo.stages.map(id=>stageBtn(id)+'<a class="cm-chip go" href="#'+D.stages[id].section+'">section ↗</a>').join('')+'</div>':'<p>No pipeline stage on this page points here.</p>')}
function showStage(id){clear();const s=D.stages[id];root.classList.add('focus');$$('.cm-schip').forEach(b=>b.setAttribute('aria-pressed',b.dataset.stage===id));
 let first=null;s.refs.forEach(r=>{if(r.folder){first=first||r.folder;root.querySelector('.cm-node[data-f="'+r.folder+'"]')?.classList.add('hl')}else root.querySelector('.cm-ext')?.classList.add('hl')});
 if(first){folder(first,true);s.refs.forEach(r=>root.querySelector('.tm-r[data-p="'+CSS.escape(r.path)+'"]')?.classList.add('hl'))}
 insp.innerHTML='<h4>'+E(s.title)+' <span>pipeline stage</span></h4><ul class="cm-imps">'+s.refs.map(r=>'<li><code>'+E(r.folder?'handtrack/'+r.path:r.path)+(r.lines?':'+E(r.lines):'')+'</code>'+(r.folder?'':' <em>outside handtrack</em>')+'</li>').join('')
 +'</ul><div class="cm-chips"><a class="cm-chip go" href="#'+s.section+'">Go to its section ↗</a></div>'}
function showUps(){clear();D.ups.forEach(i=>$$('.cm-e[data-e="'+i+'"]').forEach(p=>p.classList.add('hl')));
 insp.innerHTML='<h4>'+D.n_up_imports+' imports go back up a layer <span>'+D.ups.length+' folder pairs</span></h4><ul class="cm-imps">'
 +D.ups.map(i=>{const e=D.edges[i];return e.lines.map(l=>'<li><b class="up">'+E(N(e.src))+' → '+E(N(e.dst))+'</b> <code>'+E(l[0])+':'+l[1]+'</code> '+E(l[2])+(l[3]?' <em>inside a function</em>':'')+'</li>').join('')}).join('')+'</ul>'}
root.addEventListener('click',ev=>{const t=ev.target.closest('[data-e],[data-f],[data-p],[data-stage],.cm-upbtn');if(!t||t===root||!root.contains(t))return;
 if(t.classList.contains('cm-upbtn'))showUps();else if(t.dataset.stage)showStage(t.dataset.stage);else if(t.dataset.p)showFile(t.dataset.p);
 else if(t.dataset.e!==undefined)showEdge(+t.dataset.e);else if(t.dataset.f&&D.folders[t.dataset.f])showFolder(t.dataset.f)});
root.querySelector('.cm-hits').addEventListener('pointerover',ev=>{const t=ev.target.closest('[data-e]');if(t&&ev.pointerType==='mouse')showEdge(+t.dataset.e)});
document.querySelectorAll('a.coderef[data-stage]').forEach(a=>a.addEventListener('click',()=>{const id=D.dag[a.dataset.stage];if(id)setTimeout(()=>showStage(id),50)}));
folder(root.dataset.f,false);showUps()})();

;

(()=>{const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;const items=[...document.querySelectorAll('.viz')];
const start=e=>{e.classList.add('play');if(reduced)return;e.querySelectorAll('.cycle').forEach(c=>{const im=[...c.children];let k=0,n=0;
const t=setInterval(()=>{if(e.classList.contains('paused'))return;im[k].classList.remove('on');k=(k+1)%im.length;im[k].classList.add('on');if(++n>=im.length*2)clearInterval(t)},950)})};
document.querySelectorAll('.stog button').forEach(b=>b.addEventListener('click',()=>{const f=b.closest('.netfig');if(f.dataset.s===b.dataset.s)return;f.dataset.s=b.dataset.s;
f.querySelectorAll('.stog button').forEach(x=>x.setAttribute('aria-pressed',x===b?'true':'false'));if(!reduced&&f.classList.contains('play')){f.classList.remove('play');void f.getBoundingClientRect();f.classList.add('play')}}));
if(!('IntersectionObserver' in window)){items.forEach(start);return}
const io=new IntersectionObserver(es=>es.forEach(e=>{e.target.classList.toggle('paused',!e.isIntersecting);if((e.intersectionRatio>=.2||e.intersectionRect.height>innerHeight*.4)&&!e.target.classList.contains('play'))start(e.target)}),{threshold:[0,.02,.05,.1,.2]});
items.forEach(e=>io.observe(e))})();

;

(()=>{const lanes=()=>document.querySelectorAll('.dagn').forEach(l=>{const li=[...l.children];li.forEach(e=>e.classList.remove('rs','re','dn'));
 const one=li.length>1&&li[1].offsetTop>li[0].offsetTop;li.forEach((e,i)=>{const n=li[i+1];if(i>0&&e.offsetTop>li[i-1].offsetTop){e.classList.add('rs');if(one)e.classList.add('dn')}
 if(n&&n.offsetTop>e.offsetTop&&!one)e.classList.add('re')})});lanes();addEventListener('resize',lanes);addEventListener('load',lanes);
const fit=()=>document.querySelectorAll('.rv').forEach(r=>{const s=Math.min(1,(r.clientWidth<640?808:r.clientWidth)/808);r.style.setProperty('--s',s.toFixed(4))});
fit();addEventListener('resize',fit);if('ResizeObserver' in window){const ro=new ResizeObserver(fit);document.querySelectorAll('.rv').forEach(r=>ro.observe(r))}
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
if(!reduced&&'IntersectionObserver' in window){
 const items=[...document.querySelectorAll('.fh,.fn,.aha,.caveat,section>h2,section>.lead')];items.forEach(e=>e.classList.add('rvi'));
 const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){const r=e.target.getBoundingClientRect();e.target.style.transitionDelay=Math.min(500,Math.max(0,r.left)*0.25)+'ms';e.target.classList.add('in');io.unobserve(e.target)}}),{rootMargin:'0px 0px -10% 0px'});
 items.forEach(e=>io.observe(e))}
if(!reduced){
 const K=40,R=x=>x<=-K?0:x>=K?x:(x+K)*(x+K)/(4*K),wide=matchMedia('(min-width:1024px)');let tick=0;
 const heads=[...document.querySelectorAll('.feat:not(.wide)>.fh')];
 const run=()=>{tick=0;heads.forEach(h=>{if(!wide.matches){h.style.transform='';return}const sec=h.parentElement,top=sec.getBoundingClientRect().top+parseFloat(getComputedStyle(sec).paddingTop),
  travel=Math.max(0,sec.querySelector('.fb').offsetHeight-h.offsetHeight),s=84-top;h.style.transform='translateY('+(R(s)-R(s-travel)).toFixed(1)+'px)'})};
 document.documentElement.classList.add('soft');addEventListener('scroll',()=>{if(!tick){tick=1;requestAnimationFrame(run)}},{passive:true});addEventListener('resize',run);run()}
document.querySelectorAll('.rv-cur').forEach(v=>{const rows=[...v.querySelectorAll('.ct:not(.hd)')],lanes=[...v.querySelectorAll('.cl')];const runs=lanes.length?[...lanes[0].querySelectorAll('b')]:[];const mark=k=>{rows.forEach((r,i)=>r.classList.toggle('act',i===k));runs.forEach((r,i)=>r.classList.toggle('cur',i===k))};mark(0);
 if(reduced||!rows.length)return;let k=0,n=0;
 const t=setInterval(()=>{if(!v.classList.contains('play')||v.classList.contains('paused'))return;k=(k+1)%rows.length;mark(k);if(++n>=rows.length*2-1)clearInterval(t)},950)});
})();
