/* No external scripts, trackers, or build step. Source/model content is text, never HTML. */
'use strict';
const $ = id => document.getElementById(id);
const icon = name => {const el=document.createElementNS('http://www.w3.org/2000/svg','svg');const use=document.createElementNS(el.namespaceURI,'use');use.setAttribute('href','#i-'+name);el.append(use);return el;};
function el(tag, cls, text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
let defaults={},settings={},files=[],library='',current=null,selectedPost=null,selectedEvidence=null,activeTab='evidence',timer=null,lastPosts='',lastEvidence='',lastReview='',submitting=false;
const supported=/\.(pdf|txt|md|docx|html?)$/i;
const emptyEvidence=$('evidence-list').cloneNode(true);
const number = value => new Intl.NumberFormat().format(value||0);
function toast(text,error=false){$('toast').textContent=text;$('toast').className='toast'+(error?' error':'');$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,6000);}
async function api(url, options={}){const response=await fetch(url,options);let data;try{data=await response.json();}catch{throw new Error('The server returned an unexpected response. Check the AXA terminal.');}if(!response.ok)throw new Error(data.error||data.detail||`Request failed (${response.status})`);return data;}
const postJSON=(url,data)=>api(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
function switchTab(tab){activeTab=tab;for(const t of ['evidence','review']){$('tab-'+t).classList.toggle('active',t===tab);$('tab-'+t).setAttribute('aria-selected',String(t===tab));$(t+'-panel').hidden=t!==tab;}if(window.innerWidth<760&&current)$('tab-'+tab).scrollIntoView({behavior:'smooth',block:'start'});}
$('tab-evidence').onclick=()=>switchTab('evidence');$('tab-review').onclick=()=>switchTab('review');
function setBusy(value){submitting=value;updateActions();}
function updateActions(){const review=current?.status==='awaiting_review'&&!current?.demo;const active=['running','revising'].includes(current?.status);$('request-revision').disabled=!review||submitting||(current.revision_count>=current.max_revisions);$('accept-thread').disabled=!review||submitting;$('accept-thread').hidden=!!current?.demo||current?.status==='accepted';$('download-thread').hidden=!(current?.demo||current?.status==='accepted');if(current)$('download-thread').href=`/api/runs/${current.id}/download`;$('resume-run').hidden=!['paused','error'].includes(current?.status);$('pause-run').hidden=!active&&!review;$('generate').disabled=submitting;$('revision-hint').textContent=current?.demo?'Saved example. Start a new thread to revise.':review?`${current.max_revisions-current.revision_count} revision rounds remaining. You approve the final result.`:active?'AXA is working. Feedback opens when the draft is ready.':current?.status==='accepted'?'Accepted and saved locally. Ready to download.':'Create a thread to start reviewing.';}
function refreshSettingsSummary(){$('settings-summary').textContent=`${settings.mode[0].toUpperCase()+settings.mode.slice(1)} search · ${settings.target_posts} posts · Human review`;}
function fillSettings(values){for(const input of $('settings-form').elements){if(input.name&&Object.hasOwn(values,input.name)){if(input.type==='checkbox')input.checked=values[input.name];else input.value=values[input.name];}}}
$('settings-open').onclick=()=>{fillSettings(settings);$('settings-dialog').showModal();};$('settings-close').onclick=()=>$('settings-dialog').close();$('settings-reset').onclick=()=>fillSettings(defaults);
$('settings-form').onsubmit=event=>{event.preventDefault();const next={...settings};for(const input of event.currentTarget.elements){if(!input.name)continue;next[input.name]=input.type==='checkbox'?input.checked:input.type==='number'?Number(input.value):input.value.trim();}if(next.overlap>=next.chunk_size){toast('Overlap must be smaller than chunk size.',true);return;}settings=next;try{localStorage.setItem('axa-settings',JSON.stringify(settings));}catch{}refreshSettingsSummary();$('settings-dialog').close();toast('Settings saved for your next thread.');};
function renderFiles(){$('file-list').replaceChildren();files.forEach((entry,index)=>{const row=el('div','file-row');row.append(icon('file'));const info=el('div','file-info');info.append(el('strong','',entry.file.name),el('small','',`${(entry.file.size/1024).toFixed(0)} KB${entry.file.webkitRelativePath?' · '+entry.file.webkitRelativePath:''}`));const role=el('select');role.setAttribute('aria-label',`Role for ${entry.file.name}`);for(const [value,text] of [['paper','Main paper'],['supplementary','Supplement']]){const option=el('option','',text);option.value=value;option.selected=value===entry.role;role.append(option);}role.onchange=()=>entry.role=role.value;const remove=el('button','icon-button');remove.setAttribute('aria-label',`Remove ${entry.file.name}`);remove.append(icon('close'));remove.onclick=()=>{files.splice(index,1);renderFiles();};row.append(info,role,remove);$('file-list').append(row);});}
function addFiles(incoming){let skipped=0;for(const file of incoming){const path=file.webkitRelativePath||file.name;if(!supported.test(file.name)||/(^|\/)(tweets?|codex_tweets|references?|results)(\/|$)/i.test(path)){skipped++;continue;}if(files.some(e=>e.file.name===file.name&&e.file.size===file.size))continue;files.push({file,role:/supplement/i.test(path)?'supplementary':'paper'});}if(files.length>30){files=files.slice(0,30);toast('Maximum 30 files. Extra files were skipped.',true);}if(files.reduce((n,e)=>n+e.file.size,0)>64*1024*1024){toast('These files exceed 64 MB. Remove files before generating.',true);}if(files.length){library='';document.querySelectorAll('.library-chip').forEach(n=>n.classList.remove('selected'));}renderFiles();if(skipped)toast(`${skipped} unsupported or reference file${skipped===1?' was':'s were'} skipped.`);}
$('browse-files').onclick=event=>{event.stopPropagation();$('file-input').click();};$('browse-folder').onclick=event=>{event.stopPropagation();$('folder-input').click();};$('file-input').onchange=e=>{addFiles(e.target.files);e.target.value='';};$('folder-input').onchange=e=>{addFiles(e.target.files);e.target.value='';};$('dropzone').onclick=e=>{if(!e.target.closest('button'))$('file-input').click();};$('dropzone').onkeydown=e=>{if(e.target===$('dropzone')&&(e.key==='Enter'||e.key===' ')){e.preventDefault();$('file-input').click();}};
for(const event of ['dragenter','dragover'])$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.add('dragging');});for(const event of ['dragleave','drop'])$('dropzone').addEventListener(event,e=>{e.preventDefault();$('dropzone').classList.remove('dragging');});
async function directoryFiles(entry){if(entry.isFile)return [await new Promise((resolve,reject)=>entry.file(resolve,reject))];if(!entry.isDirectory)return [];const reader=entry.createReader();let found=[],batch;do{batch=await new Promise((resolve,reject)=>reader.readEntries(resolve,reject));for(const child of batch)found.push(...await directoryFiles(child));}while(batch.length);return found;}
$('dropzone').addEventListener('drop',async e=>{try{const items=[...e.dataTransfer.items];const entries=items.map(i=>i.webkitGetAsEntry?.()).filter(Boolean);addFiles(entries.length?(await Promise.all(entries.map(directoryFiles))).flat():[...e.dataTransfer.files]);}catch(error){toast(error.message,true);}});
function showSetup(){clearTimeout(timer);current=null;selectedPost=null;selectedEvidence=null;$('intro').hidden=false;$('setup').hidden=false;$('draft-workspace').hidden=true;$('breadcrumb-title').textContent='New thread';updateActions();refreshRuns();}
function resetInspector(){
 $('evidence-list').replaceChildren(...[...emptyEvidence.childNodes].map(n=>n.cloneNode(true)));
 $('evidence-count').textContent='0';$('evidence-context').textContent='Every claim has a starting point.';
 $('evidence-search').value='';$('evidence-search-wrap').hidden=true;$('clear-evidence').hidden=true;
 $('revision-anchor').textContent='Whole thread';$('clear-anchor').hidden=true;
 $('revision-text').value='';$('verification-result').replaceChildren();$('comments-list').replaceChildren();
 $('critic-card').replaceChildren(el('div','eyebrow','QUALITY REVIEW'),el('h3','','A second pair of eyes.'),el('p','','Critic scores and specific feedback appear after the draft is assessed.'));
}
$('new-thread').onclick=()=>{showSetup();resetInspector();switchTab('evidence');if($('open-example'))$('open-example').hidden=false;window.scrollTo(0,0);};
$('mobile-new-thread').onclick=()=>$('new-thread').click();
$('generate').onclick=async()=>{if(!files.length&&!library){toast('Choose a local paper or add files first.',true);$('dropzone').focus();return;}if(files.reduce((n,e)=>n+e.file.size,0)>64*1024*1024){toast('Remove files to stay under the 64 MB upload limit.',true);return;}setBusy(true);try{const form=new FormData();const instructions=$('task-direction').value.trim();form.append('settings',JSON.stringify({...settings,instructions:instructions?`${settings.instructions}\n\nReviewer direction: ${instructions}`:settings.instructions}));form.append('roles',JSON.stringify(files.map(e=>e.role)));form.append('library',library);files.forEach(e=>form.append('files',e.file));const result=await api('/api/runs',{method:'POST',body:form});await openRun(result.id);toast('Your paper is in. AXA is getting started.');}catch(error){toast(error.message,true);}finally{setBusy(false);}};
async function openRun(id){clearTimeout(timer);lastPosts=lastEvidence=lastReview='';selectedPost=selectedEvidence=null;if($('open-example'))$('open-example').hidden=true;await poll(id);refreshRuns();}
async function poll(id){try{const data=await api('/api/runs/'+id);if(current?.id!==id)return;current=data;renderRun();if(['running','revising','awaiting_review','awaiting_memory'].includes(data.status))timer=setTimeout(()=>poll(id),1800);}catch(error){toast(error.message,true);timer=setTimeout(()=>{if(current?.id===id)poll(id);},5000);}}
// Opening a different run invalidates the previous polling response.
const openOriginal=openRun;
openRun=async function(id){clearTimeout(timer);current={id};resetInspector();window.scrollTo(0,0);await openOriginal(id);};
function renderRun(){$('intro').hidden=true;$('setup').hidden=true;$('draft-workspace').hidden=false;$('breadcrumb-title').textContent=current.title;$('draft-title').textContent=current.title+' / thread';$('draft-subtitle').textContent=current.demo?'A saved draft from the comparison experiment.':current.status==='accepted'?'Accepted by you. Saved locally. Ready for your audience.':'Select a source tag to inspect evidence, or comment on a post.';$('run-status').textContent=current.status.replaceAll('_',' ');$('run-stage').textContent=current.stage;$('progress').className='progress-card '+current.status;$('run-time').textContent=`${formatTime(current.elapsed_seconds)} active`;$('run-tokens').textContent=`${number(current.tokens?.total_tokens)} tokens`;$('run-calls').textContent=`${number(current.model_calls)} model calls`;$('run-error').hidden=!current.error;$('run-error').textContent=current.error||'';$('demo-notice').hidden=!current.demo;$('post-count').textContent=current.posts.length+' posts';$('empty-draft').hidden=!!current.posts.length||!['running','revising'].includes(current.status);$('thread-end').hidden=!current.posts.length;$('evidence-count').textContent=current.evidence.length;$('evidence-search-wrap').hidden=!current.evidence.length;
 const stage=current.stage.toLowerCase();let step=/read|chunk|document|prepar/.test(stage)?0:/search|retriev|query/.test(stage)?1:/writ|draft|generat/.test(stage)?2:3;if(current.posts.length&&['awaiting_review','accepted','example'].includes(current.status))step=3;document.querySelectorAll('.pipeline span').forEach((n,i)=>n.classList.toggle('active',i<=step));
 const postsKey=JSON.stringify(current.posts);if(lastPosts!==postsKey){lastPosts=postsKey;renderPosts();}const evidenceKey=JSON.stringify(current.evidence);if(lastEvidence!==evidenceKey){lastEvidence=evidenceKey;renderEvidence();}const reviewKey=JSON.stringify([current.critic,current.critic_status,current.critic_error,current.verification,current.revision_error,current.comments]);if(lastReview!==reviewKey){lastReview=reviewKey;renderReview();}renderActivity();updateActions();}
function formatTime(seconds){seconds=Math.floor(seconds||0);return seconds>=60?`${Math.floor(seconds/60)}m ${String(seconds%60).padStart(2,'0')}s`:`${seconds}s`;}
function selectPost(index, evidenceId=null){selectedPost=index;selectedEvidence=evidenceId;document.querySelectorAll('.post-card').forEach((card,i)=>card.classList.toggle('selected',i===index));$('revision-anchor').textContent=`Post ${index+1}`;$('clear-anchor').hidden=false;renderEvidence();}
function renderPosts(){$('thread-posts').replaceChildren();current.posts.forEach((post,index)=>{const card=el('article','post-card'+(selectedPost===index?' selected':''));card.setAttribute('aria-label',`Post ${index+1}`);const header=el('div','post-heading');const avatar=el('div','post-avatar','a');const author=el('div');const name=el('div','post-author','AXA');name.append(el('span','',current.demo?'saved research thread':'your research thread'));author.append(name,el('div','post-byline',current.status==='accepted'?'Approved by you':'Draft · Human review'));header.append(avatar,author,el('span','post-index',`${String(index+1).padStart(2,'0')} / ${String(current.posts.length).padStart(2,'0')}`));const text=el('p','post-text',post.text);const footer=el('div','post-footer');const citations=el('div','post-citations');for(const id of post.chunk_ids||[]){const button=el('button','citation',id);button.prepend(icon('book'));button.setAttribute('aria-label',`View evidence ${id} for post ${index+1}`);button.onclick=()=>{selectPost(index,id);switchTab('evidence');};citations.append(button);}if(!post.chunk_ids?.length)citations.append(el('span','muted small','No source IDs recorded'));const controls=el('div','post-controls');const comment=el('button','icon-button post-comment');comment.setAttribute('aria-label',`Comment on post ${index+1}`);comment.append(icon('chat'));comment.onclick=()=>{selectPost(index);switchTab('review');$('revision-text').focus();};controls.append(el('span','post-count'+(!post.within_limit?' over':''),`${post.character_count}/280`),comment);footer.append(citations,controls);card.append(header,text,footer);$('thread-posts').append(card);});}
function renderEvidence(){if(!current)return;const search=$('evidence-search').value.trim().toLowerCase();const ids=selectedPost!==null?current.posts[selectedPost]?.chunk_ids||[]:null;$('evidence-context').textContent=ids?`Evidence behind post ${selectedPost+1} · ${ids.length} source${ids.length===1?'':'s'}`:'Retrieved passages · select a source tag to focus.';$('clear-evidence').hidden=selectedPost===null;let chunks=current.evidence.filter(c=>(!ids||ids.includes(c.chunk_id))&&(!selectedEvidence||c.chunk_id===selectedEvidence)&&(!search||`${c.chunk_text} ${c.document_name} ${c.chunk_id}`.toLowerCase().includes(search)));if(!current.evidence.length){return;}$('evidence-list').replaceChildren();if(!chunks.length){$('evidence-list').append(el('p','muted small','No matching passage is available. Try clearing the search or selecting another source.'));return;}for(const chunk of chunks){const card=el('article','evidence-card'+(selectedEvidence===chunk.chunk_id?' active':''));const meta=el('div','evidence-meta');meta.append(el('strong','',chunk.chunk_id),el('span','',chunk.source_relevance||'Source passage'));card.append(meta,el('div','evidence-source',chunk.document_name||'Uploaded paper'),el('p','evidence-text',chunk.chunk_text));$('evidence-list').append(card);}}
$('evidence-search').oninput=renderEvidence;$('clear-evidence').onclick=()=>{selectedPost=selectedEvidence=null;$('evidence-search').value='';document.querySelectorAll('.post-card').forEach(c=>c.classList.remove('selected'));$('revision-anchor').textContent='Whole thread';$('clear-anchor').hidden=true;renderEvidence();};$('clear-anchor').onclick=()=>{$('clear-evidence').click();};
const criteria=[['results_relevance','Results relevance'],['paper_methodology','Paper methodology'],['thread_organization','Organization'],['clarity','Clarity'],['engagement','Engagement']];
function renderReview(){const card=$('critic-card');card.replaceChildren(el('div','eyebrow','QUALITY REVIEW'));if(current.critic){const score=el('div','critic-score');score.append(el('strong','',Number(current.critic.average_score).toFixed(1)),el('span','','/ 10 average'));card.append(score);for(const [key,label] of criteria){const item=current.critic[key];if(!item)continue;const row=el('div','score-row');row.title=item.reason||'';row.append(el('span','',label),el('strong','',`${item.score}/10`));const bar=el('div','score-bar');const fill=el('i');fill.style.width=(Number(item.score)*10)+'%';bar.append(fill);card.append(row,bar);}if(current.settings.manual_review)card.append(el('p','','Provisional: relevance and methodology capped at 5 pending manual verification. Automatic critic corrections are off.'));const issues=[...(current.critic.critical_issues||[]),...(current.critic.suggested_revisions||[])];if(issues.length){const list=el('div','critic-issues');for(const issue of [...new Set(issues)].slice(0,6))list.append(el('p','',String(issue)));card.append(list);}}else{card.append(el('h3','',current.critic_status==='disabled'?'Your review leads the way.':'A second pair of eyes.'),el('p','',current.critic_error||(!current.settings.critic_enabled?'The critic is disabled for this run. You can still inspect evidence and request revisions.':'Critic scores and specific feedback appear after the draft is assessed.')));}
 $('verification-result').replaceChildren();if(current.verification||current.revision_error){const v=current.verification;const note=el('div','verification'+(v?.passed?'':' failed'));note.append(el('strong','',v?.passed?'Revision verified':'Revision needs attention'));for(const issue of v?.issues||[])note.append(el('div','',String(issue)));if(current.revision_error)note.append(el('div','',current.revision_error));if(v?.passed)note.append(el('div','','The revised thread passed the feedback checklist. Please review before accepting.'));$('verification-result').append(note);}$('comments-list').replaceChildren();for(const comment of [...current.comments].reverse()){const c=el('div','comment-card');c.append(el('strong','','YOUR REVISION REQUEST'),el('p','',comment.text));$('comments-list').append(c);}}
function renderActivity(){$('activity-log').replaceChildren();for(const event of [...current.events].reverse().slice(0,15)){const row=el('div','activity-entry');row.append(el('time','',new Date(event.time).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})),document.createTextNode(event.text));$('activity-log').append(row);}}
async function sendAction(action, extra={}){if(!current||submitting)return;setBusy(true);try{await postJSON(`/api/runs/${current.id}/action`,{action,...extra});clearTimeout(timer);await poll(current.id);refreshRuns();return true;}catch(error){toast(error.message,true);return false;}finally{setBusy(false);}}
$('request-revision').onclick=async()=>{const text=$('revision-text').value.trim();if(!text){toast('Describe what you would like to change.');$('revision-text').focus();return;}const feedback=selectedPost===null?text:`Regarding post ${selectedPost+1}: ${text}`;if(await sendAction('revise',{feedback})){$('revision-text').value='';toast('Feedback submitted. AXA will revise and verify the result.');}};
$('accept-thread').onclick=async()=>{if(await sendAction('accept'))toast('Accepted. Your thread is being saved locally.');};$('pause-run').onclick=async()=>{if(await sendAction('pause'))toast('Paused. You can resume from the last saved checkpoint.');};$('resume-run').onclick=()=>sendAction('resume');
$('copy-thread').onclick=async()=>{if(!current?.posts.length)return;try{await navigator.clipboard.writeText(current.posts.map(p=>p.text).join('\n\n'));toast('Thread copied, including post numbering.');}catch{toast('Clipboard access was blocked. Accept and download the thread instead.',true);}};
async function refreshRuns(){try{const list=await api('/api/runs');$('recent-runs').replaceChildren();if(!list.length)$('recent-runs').append(el('p','muted small','Your threads will live here.'));for(const run of list.slice(0,12)){const button=el('button','recent-run'+(current?.id===run.id?' active':''));button.append(icon('file'));const info=el('span');info.append(el('strong','',run.title),el('small','',run.demo?'Saved example':run.status.replaceAll('_',' ')));button.append(info);button.onclick=()=>openRun(run.id).catch(e=>toast(e.message,true));$('recent-runs').append(button);}}catch(error){toast(error.message,true);}}
$('refresh-runs').onclick=refreshRuns;
async function init(){try{const config=await api('/api/config');defaults=config.defaults;let saved={};try{saved=JSON.parse(localStorage.getItem('axa-settings')||'{}');}catch{}settings={...defaults,...saved};refreshSettingsSummary();for(const paper of config.library){const button=el('button','library-chip',paper.title);button.title=`${paper.files} paper/supplement file(s)`;button.onclick=()=>{library=library===paper.id?'':paper.id;files=[];renderFiles();document.querySelectorAll('.library-chip').forEach(n=>n.classList.toggle('selected',n===button&&!!library));};$('library-options').append(button);}if(!config.library.length)$('library-options').append(el('span','small muted','No local papers found. Upload your own above.'));const example=el('button','demo-link','Just exploring? Open a saved PEPTIC example ↗');example.id='open-example';example.onclick=async()=>{try{const result=await api('/api/demo',{method:'POST'});await openRun(result.id);}catch(error){toast(error.message,true);}};$('setup').after(example);await refreshRuns();}catch(error){toast('Could not connect to AXA. '+error.message,true);}}
init();

// Memory approval is a separate consent step after thread acceptance.
let lastMemory='', memoryPromptShown='';
$('review-panel').insertBefore($('memory-review'),$('critic-card'));
const baseUpdateActions=updateActions;
updateActions=function(){
 baseUpdateActions();
 if(current?.approved){$('accept-thread').hidden=true;$('download-thread').hidden=false;}
 if(current?.status==='awaiting_memory')$('pause-run').hidden=false;
 const button=$('save-memory-choices');
 if(button)button.disabled=submitting||!document.querySelector('#memory-review input[type="checkbox"]:checked');
 if($('skip-memory'))$('skip-memory').disabled=submitting;
};
const baseResetInspector=resetInspector;
resetInspector=function(){baseResetInspector();$('memory-review').replaceChildren();$('memory-review').hidden=true;lastMemory='';memoryPromptShown='';};
const baseRenderRun=renderRun;
renderRun=function(){baseRenderRun();renderMemory();updateActions();};

function renderMemory(){
 const memory=current?.memory;
 if(!memory)return;
 const key=JSON.stringify([current.id,current.status,memory]);
 if(key===lastMemory)return;
 lastMemory=key;
 const panel=$('memory-review');panel.replaceChildren();
 const pending=current.status==='awaiting_memory';
 const result=['saved','declined','error','no_proposals'].includes(memory.status);
 panel.hidden=!pending&&!result;
 if(panel.hidden)return;
 panel.append(el('div','eyebrow green','WRITING MEMORY'));
 if(pending){
  panel.append(el('h3','','Remember this for next time?'),el('p','small muted','Your thread is already accepted and downloadable. These preferences are optional. Editing a suggestion does not save it; select it and approve below.'));
  for(const proposal of memory.proposals){
   const card=el('div','memory-proposal');card.dataset.proposalId=proposal.proposal_id;
   const label=el('label','memory-select');const check=el('input');check.type='checkbox';check.setAttribute('aria-label',`Remember ${proposal.category} preference`);check.onchange=updateActions;
   label.append(check,el('strong','',`Remember ${proposal.category} preference`));
   const text=el('textarea');text.value=proposal.preference;text.maxLength=300;text.rows=3;text.setAttribute('aria-label',`Edit ${proposal.category} preference`);
   card.append(label,text,el('p','memory-quote',`From your feedback: “${proposal.feedback_quote}”`),el('p','small muted',proposal.rationale));panel.append(card);
  }
  const save=el('button','button primary full','Save selected preferences');save.id='save-memory-choices';save.disabled=true;
  save.onclick=async()=>{
   const choices=[];
   for(const card of panel.querySelectorAll('.memory-proposal')){
    if(!card.querySelector('input').checked)continue;
    const text=card.querySelector('textarea').value.trim();
    if(!text){toast('A selected preference cannot be empty.',true);return;}
    choices.push({proposal_id:card.dataset.proposalId,action:'save',preference:text});
   }
   if(choices.length&&await sendAction('memory',{choices}))toast('Your selected preferences are being saved for future threads.');
  };
  const skip=el('button','button quiet full','Skip for now');skip.id='skip-memory';skip.onclick=()=>sendAction('memory',{choices:[]});panel.append(save,skip);
  if(memoryPromptShown!==current.id){memoryPromptShown=current.id;switchTab('review');}
 }else if(memory.status==='saved'){
  const count=memory.decisions.filter(d=>['saved','already_saved'].includes(d.decision)).length;
  panel.append(el('h3','',`${count} preference${count===1?'':'s'} remembered.`),el('p','small muted','These defaults will be used in future threads when writing memory is enabled. You can edit or delete them in Settings.'));
 }else if(memory.status==='declined'){
  panel.append(el('h3','','No new preferences saved.'),el('p','small muted','Your accepted thread is unchanged.'));
 }else if(memory.status==='error'){
  panel.append(el('h3','','Memory needs attention'),el('p','small muted',memory.error||'The preference step could not finish. Your accepted thread is preserved.'));
 }else{
  panel.append(el('h3','','No new preferences proposed.'),el('p','small muted','AXA found no new reusable writing defaults in this feedback.'));
 }
}

async function loadSavedPreferences(){
 const container=$('saved-preferences');container.replaceChildren(el('p','small muted','Loading approved preferences…'));
 try{
  const data=await api('/api/preferences');container.replaceChildren();
  if(!data.preferences.length){container.append(el('p','small muted','No approved preferences yet. They can be proposed after you accept a verified human revision.'));return;}
  for(const preference of data.preferences){
   const card=el('div','saved-preference');card.append(el('strong','',preference.category));
   const text=el('textarea');text.value=preference.preference;text.maxLength=300;text.rows=2;text.setAttribute('aria-label',`Saved ${preference.category} preference`);card.append(text);
   const actions=el('div','memory-buttons');const save=el('button','button white compact','Save edit');const remove=el('button','button quiet compact','Delete');save.type=remove.type='button';
   save.onclick=async()=>{if(!text.value.trim()){toast('A preference cannot be empty.',true);return;}save.disabled=true;try{await postJSON('/api/preferences',{action:'edit',id:preference.id,preference:text.value.trim()});toast('Preference updated for future runs.');await loadSavedPreferences();}catch(error){toast(error.message,true);}finally{save.disabled=false;}};
   remove.onclick=async()=>{remove.disabled=true;try{await postJSON('/api/preferences',{action:'delete',id:preference.id});toast('Preference deleted from writing memory.');await loadSavedPreferences();}catch(error){toast(error.message,true);}finally{remove.disabled=false;}};
   actions.append(save,remove);card.append(actions);container.append(card);
  }
 }catch(error){container.replaceChildren(el('p','small muted',error.message));}
}
const baseOpenSettings=$('settings-open').onclick;
$('settings-open').onclick=()=>{baseOpenSettings();loadSavedPreferences();};
