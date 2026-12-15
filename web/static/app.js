const $ = selector => document.querySelector(selector);
const icons = {
 mark:'M12 2v19M6 22h12M9 19h6M3 6l9-2 9 2M5 6l-4 8h8L5 6M19 6l-4 8h8l-4-8M1 14q4 6 8 0M15 14q4 6 8 0',
 arrow:'M4 12h16m-6-6 6 6-6 6', up:'M12 20V4m-7 7 7-7 7 7',
 eye:'M2 12Q12 -3 22 12Q12 27 2 12M9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3',
 plus:'M4 12h16M12 4v16',search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6',
 logout:'M10 3H4v18h6M9 12h12l-5-5m5 5-5 5',menu:'M3 6h18M3 12h18M3 18h18',
 trash:'M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4-7v7',
 edit:'M4 16 17 3l4 4L8 20l-5 1zM14 6l4 4',
 chat:'M3 4h18v13H9l-6 4z',
 file:'M5 2h10l4 5v15H5zM14 2v6h5M9 12h6M9 16h6',
 case:'M2 7h20v13H2zM8 7V4h8v3M2 12q10 4 20 0M12 13v3',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2'
};
const icon = name => '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML=icon(el.dataset.icon));

// Gravure géométrique du fronton, dessinée localement.
let art='<defs><pattern id="lines" width="4" height="4" patternUnits="userSpaceOnUse"><path d="M0 4L4 0" stroke="currentColor" stroke-width=".6"/></pattern></defs>';
art+='<g stroke="currentColor" fill="none" stroke-width="0.9">';
for(let r=108;r<230;r+=10) art+='<circle opacity=".25" cx="320" cy="260" r="'+r+'"/>';
art+='<path d="M320 12v24M308 24h24M313 17l14 14m-14 0 14-14"/>';
art+='<g fill="#183d35"><path d="M17 201L320 56l303 145v9H17z"/><path fill="url(#lines)" d="M17 201L320 56l303 145v8L320 66 17 209z"/><path d="M60 196L320 75l260 121zM91 188L320 83l229 105z"/>';
art+='<path fill="url(#lines)" d="M35 210H605v13H35zM45 230h550v29H45z"/><path d="M30 223h580v7H30zM35 259h570v8H35z"/>';
for(let x=55;x<=565;x+=15) art+='<path d="M'+x+' 235h6v18h-6z"/>';
for(let x=86;x<600;x+=94){
 art+='<g transform="translate('+x+' 267)"><path d="M-38 0h76v7h-76zM-33 7h66l-8 12h-50zM-26 19h52v6h-52zM-23 25l-4 85h54l-4-85z"/>';
 for(let a=-19;a<=19;a+=5) art+='<path d="M'+a+' 28l'+(a*.18)+' 82"/>';
 art+='</g>';
}
art+='<g transform="translate(280 100) scale(3.35)" fill="none" stroke-width=".65"><path d="'+icons.mark+'"/></g>';
art+='<path d="M190 163h68m-92 10h92m124-10h68m-68 10h92"/></g></g>';
$('#art').innerHTML=art;

let action='login', chats=[], current=null, version=0, busy=false, loading=0;
const auth=$('#auth'), workspace=$('#workspace'), draft=$('#draft'), feedback=$('#feedback');

function signedOut(){
 closeTrace();
 workspace.hidden=true; auth.hidden=false; chats=[]; current=null; version=0;
 $('#messages').replaceChildren(); $('#list').replaceChildren(); draft.value='';
 $('#filter').value=''; $('#password').value=''; feedback.textContent='';
}
async function api(path,method='GET',body){
 const res=await fetch('/api/'+path,{method,headers:{'X-BellAI':'1','Content-Type':'application/json'},body:JSON.stringify(body)});
 const data=await res.json();
 if(res.status===401 && !path.startsWith('auth')) signedOut();
 if(!res.ok) throw Error(typeof data.detail==='string'?data.detail:'Vérifiez votre saisie.');
 return data;
}
function mode(register){
 action=register?'register':'login';
 $('#login').classList.toggle('selected',!register); $('#register').classList.toggle('selected',register);
 $('#heading').textContent=register?'Bienvenue':'Bon retour';
 $('#subtitle').textContent=register?'Créez votre espace de discussion personnel.':'Connectez-vous pour retrouver vos conversations.';
 $('#submit span').textContent=register?'Créer mon compte':'Se connecter';
 $('#password').autocomplete=register?'new-password':'current-password';
 $('#authError').textContent='';
}
$('#register').onclick=()=>mode(true);
$('#login').onclick=()=>mode(false);
$('#eye').onclick=()=>{
 const hidden=$('#password').type==='password';
 $('#password').type=hidden?'text':'password';
 $('#eye').ariaLabel=hidden?'Masquer le mot de passe':'Afficher le mot de passe';
};
$('#credentials').onsubmit=async e=>{
 e.preventDefault(); $('#submit').disabled=true;
 try{
  await api('auth/'+action,'POST',{username:$('#username').value,password:$('#password').value});
  $('#password').value=''; await home(); await openChat(null);
 }catch(err){$('#authError').textContent=err.message}
 finally{$('#submit').disabled=false}
};
$('#logout').onclick=async()=>{await api('logout','POST'); location.reload()};
$('#menu').onclick=()=>workspace.classList.add('open');
$('#veil').onclick=()=>workspace.classList.remove('open');
document.addEventListener('keydown',e=>{if(e.key==='Escape')workspace.classList.remove('open')});
$('#filter').oninput=renderList;
$('#new').onclick=()=>openChat(null);

function renderList(){
 const list=$('#list'); list.replaceChildren();
 for(const chat of chats.filter(c=>c.title.toLowerCase().includes($('#filter').value.toLowerCase()))){
  const button=document.createElement('button');
  button.innerHTML=icon('chat')+'<span></span>';
  button.querySelector('span').textContent=chat.title; button.title=chat.title;
  button.classList.toggle('active',chat.id===current);
  button.onclick=()=>openChat(chat.id); button.disabled=busy; list.append(button);
 }
 if(!list.children.length){
  const p=document.createElement('p');
  p.textContent=chats.length?'Aucun résultat.':'Vos échanges apparaîtront ici après votre premier message.';
  list.append(p);
 }
}
async function home(){
 const data=await api('home'); chats=data.chats;
 $('#accountName').textContent=data.username; $('#avatar').textContent=data.username[0].toUpperCase();
 $('#greeting').textContent='Bonjour, '+data.username;
 workspace.hidden=false; auth.hidden=true; renderList();
}
const panel=$('#trace');
let selected=null;
function closeTrace(restoreFocus=false){
 if(selected){
  selected.classList.remove('inspected');
  const button=selected.querySelector('.inspect');
  button.setAttribute('aria-expanded','false');
  if(restoreFocus)button.focus({preventScroll:true});
 }
 selected=null;
 panel.hidden=true;
}
$('#closeTrace').onclick=()=>closeTrace(true);
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeTrace(true)});

function stepTitle(name){
 const names={guardrail:'Filtre de sécurité',memory:'Contexte de la conversation',
  direct:'Agent direct',judge:'Juge neutre',review:'Review Agent','progress.verify':'Vérification RAG'};
 if(name.startsWith('intake.'))return 'Intake Agent';
 if(name.includes('.turn_'))return (name.startsWith('defense')?'Défense':'Opposition')+' · tour '+name.split('_').pop();
 return names[name]||name;
}
function inspect(block,trace){
 if(selected===block){closeTrace();return}
 closeTrace();
 selected=block;
 block.classList.add('inspected');
 block.querySelector('.inspect').setAttribute('aria-expanded','true');
 const routes={direct:'Route directe',adversarial:'Débat contradictoire',clarification:'Clarification avant routage'};
 $('#traceRoute').textContent=trace?(routes[trace.route]||'Route inconnue'):'Parcours indisponible';
 const list=$('#traceSteps');
 list.replaceChildren();
 const steps=trace?.steps||[];
 const count=steps.reduce((n,step)=>n+step.tools.length,0);
 $('#traceSummary').textContent=trace?
  steps.length+' étape'+(steps.length>1?'s':'')+' · '+(count?count+' appel'+(count>1?'s':'')+' d’outil':'Aucun outil appelé'):
  'Aucune trace n’a été enregistrée pour cette réponse.';
 for(const step of steps){
  const li=document.createElement('li');
  li.textContent=stepTitle(step.name);
  for(const tool of step.tools){
   const code=document.createElement('code');
   code.textContent=tool;
   li.append(code);
  }
  for(const decision of step.decisions||[]){
   const reasons={local:'Sources locales suffisantes',private:'Faits privés manquants',
    historical:'Période couverte localement',missing:'Information publique manquante',
    conflict:'Sources contradictoires',freshness:'Actualité à vérifier',
    disabled:'Web désactivé',error:'Évaluation indisponible'};
   const statuses={found:'extrait obtenu',empty:'sans extrait',cached:'résultat réutilisé',
    budget:'limite atteinte',skipped:'sans recherche'};
   const note=document.createElement('p');
   note.textContent=(reasons[decision.reason]||decision.reason)+' · '+statuses[decision.status];
   li.append(note);
  }
  list.append(li);
 }
 panel.hidden=false;
 panel.scrollTop=0;
 if(matchMedia('(max-width: 1050px)').matches)$('#closeTrace').focus({preventScroll:true});
}

function bubble(role,content,html,trace){
 const block=document.createElement('section'); block.className=role;
 if(role==='assistant'){
  block.innerHTML='<b>'+icon('mark')+' BellAI</b>';
  const body=document.createElement('div'); body.className='markdown';
  // Seul le rendu filtré par le serveur est interprété comme du HTML.
  if(html) body.innerHTML=html;
  else body.textContent=content;
  for(const table of body.querySelectorAll('table')){
   const wrapper=document.createElement('div');
   wrapper.className='table-wrap'; wrapper.tabIndex=0;
   table.replaceWith(wrapper); wrapper.append(table);
  }
  // Les sources brutes du RAG peuvent également contenir des URL sans syntaxe Markdown.
  const walker=document.createTreeWalker(body,NodeFilter.SHOW_TEXT);
  const links=[];
  while(walker.nextNode()){
   const node=walker.currentNode;
   if(!node.parentElement.closest('a,code,pre') && node.data.includes('https://'))links.push(node);
  }
  for(const node of links){
   const fragment=document.createDocumentFragment();
   for(const chunk of node.data.split(/(https:\/\/[^\s<>()\]]+)/g)){
    if(!chunk.startsWith('https://')){fragment.append(chunk);continue}
    const link=document.createElement('a');
    link.href=chunk; link.textContent=chunk; link.target='_blank'; link.rel='noopener noreferrer';
    fragment.append(link);
   }
   node.replaceWith(fragment);
  }
  const button=document.createElement('button');
  button.className='inspect';
  button.textContent='Voir le parcours';
  button.setAttribute('aria-controls','trace');
  button.setAttribute('aria-expanded','false');
  block.querySelector('b').append(button);
  block.append(body);
  block.onclick=e=>{
   if(e.target.closest('a')||(!e.target.closest('button')&&window.getSelection().toString()))return;
   inspect(block,trace);
  };
 }else block.textContent=content;
 $('#messages').append(block);
 $('#thread').scrollTop=$('#thread').scrollHeight;
}
async function openChat(id){
 closeTrace();
 const seq=++loading;
 workspace.classList.remove('open');
 try{
  const data=id?await api('chat/'+id):{messages:[]};
  if(seq!==loading)return;
  current=id; version=data.messages.length;
  $('#title').textContent=chats.find(c=>c.id===id)?.title||'Nouvelle conversation';
  $('#rename').hidden=$('#delete').hidden=!id;
  $('#welcome').hidden=!!id; $('#messages').replaceChildren();
  feedback.textContent=''; draft.value='';
  draft.placeholder=data.pending?'Apportez une précision…':'Décrivez votre situation…';
  for(const m of data.messages) bubble(m.role,m.content,m.html,m.trace);
  renderList();
 }catch(err){feedback.textContent=err.message}
}
const topics=[
 ['file','Mon contrat','Que vérifier avant de signer un contrat de travail ?'],
 ['case','Fin de contrat','Comment déterminer mon délai de préavis ?'],
 ['clock','Temps de travail','Comment sont traitées les heures supplémentaires ?']
];
for(const [symbol,title,prompt] of topics){
 const button=document.createElement('button'); button.innerHTML=icon(symbol)+title+'<span>'+prompt+'</span>';
 button.onclick=()=>{draft.value=prompt;draft.focus()};$('#topics').append(button);
}
draft.onkeydown=e=>{
 if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('#composer').requestSubmit()}
};
function setBusy(value){
 busy=value; draft.readOnly=value;
 for(const id of ['new','send','rename','delete','logout']) $('#'+id).disabled=value;
 feedback.classList.toggle('busy',value); renderList();
}
// Une ligne peut arriver en plusieurs fragments réseau.
async function sendTurn(body){
 const res=await fetch('/api/turn',{method:'POST',body:JSON.stringify(body),
  headers:{'X-BellAI':'1','Content-Type':'application/json','Accept':'application/x-ndjson'}});
 if(!res.ok){
  if(res.status===401)signedOut();
  const data=await res.json();
  throw Error(typeof data.detail==='string'?data.detail:'Vérifiez votre saisie.');
 }
 const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();
 let buffer='';
 while(true){
  const {done,value}=await reader.read();
  if(done)throw Error('Connexion interrompue. Rouvrez la conversation pour vérifier la réponse.');
  buffer+=value;
  const lines=buffer.split('\n'); buffer=lines.pop();
  for(const line of lines){
   if(!line)continue;
   const event=JSON.parse(line);
   if(event.error)throw Error(event.error);
   if(event.id)return event;
   if(event.progress)feedback.textContent=event.progress;
  }
 }
}
$('#composer').onsubmit=async e=>{
 e.preventDefault();
 const text=draft.value.trim(); if(!text||busy)return;
 closeTrace(); ++loading; setBusy(true); draft.value=''; $('#welcome').hidden=true;
 bubble('human',text); feedback.textContent='En attente de traitement…';
 try{
  const data=await sendTurn({text,chat_id:current,version});
  $('#filter').value=''; await home(); await openChat(data.id);
 }catch(err){
  if(!workspace.hidden){
   $('#messages').lastElementChild?.remove(); $('#welcome').hidden=!!current;
   feedback.textContent=err.message; draft.value=text;
  }
 }finally{setBusy(false)}
};
const dialog=$('#dialog');
function edit(remove){
 $('#dialog h3').textContent=remove?'Supprimer la conversation ?':'Renommer la conversation';
 $('#dialog p').textContent=remove?'Les messages et le résumé seront définitivement supprimés.':'';
 $('#newTitle').disabled=$('#newTitle').hidden=remove; $('#newTitle').value=$('#title').textContent;
 $('#confirm').textContent=remove?'Supprimer':'Enregistrer'; $('#confirm').classList.toggle('danger',remove);
 $('#dialog .error').textContent=''; dialog.showModal();
 $('#editForm').onsubmit=async e=>{
  e.preventDefault();
  try{
   await api('chat/'+current,remove?'DELETE':'PATCH',remove?undefined:{title:$('#newTitle').value});
   dialog.close(); await home(); await openChat(remove?null:current);
  }catch(err){$('#dialog .error').textContent=err.message}
 };
}
$('#rename').onclick=()=>edit(false); $('#delete').onclick=()=>edit(true);
$('#cancel').onclick=()=>dialog.close();
home().then(()=>openChat(null)).catch(err=>{signedOut();if(err.message!=='Session expirée.')$('#authError').textContent=err.message});
