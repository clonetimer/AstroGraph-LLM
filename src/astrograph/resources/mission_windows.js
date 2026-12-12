// R21 snapshots are separate from material reports. The server verifies the content hash;
// this reader binds the returned decision to the requested job, digest, episode and interval.
const sessionKey = id => /^(?:[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$/i.test(id)
  ? id.replaceAll('-','').toLowerCase() : id;
const digest = value => typeof value==='string' && /^[a-f0-9]{64}$/i.test(value);
const jobKey = value => typeof value==='string' && /^[a-zA-Z0-9_-]{1,128}$/.test(value);
const key = value => typeof value==='string' && value.trim()===value && value.length>0 &&
  value.length<=256 && !/[\u0000-\u001f\u007f\u2028\u2029]/.test(value);
const indexOfWindow = value => Number.isSafeInteger(value) && value>=0;
const candidates = values => Array.isArray(values) && values.every(key);
const compatible = (value,expected) => value===undefined || value===expected;
const bindingKeys = ['episode_id','window_index','start_s','end_s','input_sha256','context_sha256',
  'checkpoint_sha256','release_config_sha256'];
const detection = value => typeof value==='boolean' || value===null;
const alarm = detected => detected===null ? '未记录' : detected ? '报警' : '未报警';

function matchesDecision(decision,snapshot) {
  return decision?.detected===snapshot.detected && candidates(decision?.fault_candidate_ids) &&
    JSON.stringify(decision.fault_candidate_ids)===JSON.stringify(snapshot.candidateIds);
}

export async function loadWindow({api, jobId, current, requested}){
  if(!jobKey(jobId) || requested && (!indexOfWindow(requested.index) ||
     requested.sha!==undefined && !digest(requested.sha))) throw new Error('指定窗口与任务目录不一致');
  const root='/v1/platform/jobs/'+encodeURIComponent(jobId)+'/r21/snapshots';
  const index=await api(root,{method:'GET',cache:'no-store'});
  if(!current())return null;
  const items=index?.snapshots;
  if(!Array.isArray(items)||!items.length||!compatible(index.job_id,jobId))throw new Error('当前任务没有可核对的窗口');
  const windows=items.filter(item=>digest(item?.snapshot_sha256) && indexOfWindow(item.binding?.window_index) &&
    compatible(item.job_id,jobId) && compatible(item.binding.job_id,jobId));
  const preferred=requested?.sha||(!requested&&index.resume_snapshot_sha256);
  let matches=windows.filter(x=>x.snapshot_sha256===preferred);
  if(!preferred&&requested)matches=windows.filter(x=>x.binding.window_index===requested.index);
  if(!matches.length&&!requested)matches=windows.slice(-1);
  const [item]=matches;
  if(matches.length!==1 || requested && item.binding.window_index!==requested.index ||
     items.filter(x=>x?.snapshot_sha256===item.snapshot_sha256).length!==1){
    throw new Error('指定窗口与任务目录不一致');
  }
  const data=await api(root+'/'+item.snapshot_sha256,{method:'GET',cache:'no-store'});
  if(!current())return null;
  const binding=data?.binding, formal=data?.formal_decision;
  if(!binding || data.snapshot_sha256!==item.snapshot_sha256 ||
     !compatible(data.job_id,jobId) || !compatible(binding.job_id,jobId) ||
     !key(binding.episode_id) || !Number.isFinite(binding.start_s) || binding.start_s<0 ||
     !Number.isFinite(binding.end_s) || binding.end_s<=binding.start_s ||
     bindingKeys.some(name=>binding[name]!==item.binding[name]) ||
     !detection(formal?.detected) || !candidates(formal.fault_candidate_ids)){
    throw new Error('窗口绑定校验失败，已停止显示');
  }
  const snapshot={
    jobId,sha:data.snapshot_sha256,index:binding.window_index,windows,
    episodeId:binding.episode_id,start:binding.start_s,end:binding.end_s,
    detected:formal.detected,candidateIds:formal.fault_candidate_ids.slice(),
    interval:binding.start_s+' – '+binding.end_s+' s',
    fields:[
      ['检测结果',alarm(formal.detected)],
      ['正式候选（B0）',formal.fault_candidate_ids.join('、')||'未列出候选'],
      ['定位类型',formal.location_candidate_type||'未记录'],
      ['窗口状态',data.report_status||item.report_status||'未记录'],
      ['快照 SHA-256',data.snapshot_sha256],
    ]
  };
  if(item.formal_decision!==undefined && !matchesDecision(item.formal_decision,snapshot)){
    throw new Error('窗口绑定校验失败，目录与快照的程序判决不一致');
  }
  const live=requested?.live;
  if(live && (sessionKey(snapshot.episodeId)!==sessionKey(live.telemetry) ||
      snapshot.start!==live.start || snapshot.end!==live.end ||
      live.formal!==undefined && !matchesDecision(live.formal,snapshot))){
    throw new Error('窗口绑定校验失败，快照与仿真会话不一致');
  }
  return snapshot;
}

// Both inputs are snapshots returned by loadWindow. A reference can be later than the primary.
export function windowComparison(primary,reference) {
  const valid=s=>s && jobKey(s.jobId) && digest(s.sha) && key(s.episodeId) && indexOfWindow(s.index) &&
    Number.isFinite(s.start) && s.start>=0 && Number.isFinite(s.end) && s.end>s.start &&
    detection(s.detected) && candidates(s.candidateIds);
  if(!valid(primary)||!valid(reference)||sessionKey(primary.episodeId)!==sessionKey(reference.episodeId) ||
      primary.sha.toLowerCase()===reference.sha.toLowerCase() || primary.index===reference.index ||
      (primary.index<reference.index ? primary.start>=reference.start||primary.end>=reference.end :
        primary.start<=reference.start||primary.end<=reference.end)){
    throw new Error('请在同一仿真序列中选择两个不同且可核验的窗口。');
  }
  const list=ids=>ids.join('、')||'无';
  const only=(a,b)=>list([...new Set(a.candidateIds)].filter(id=>!b.candidateIds.includes(id)));
  const describe=(label,s)=>({
    title:label+' · 窗口 '+s.index+' · '+s.start+' – '+s.end+' s',
    status:alarm(s.detected),candidates:'正式候选 '+list(s.candidateIds),
    task:'任务 '+s.jobId,digest:'快照 SHA-256 '+s.sha
  });
  const missing=primary.detected===null || reference.detected===null;
  return {
    outcome:missing?'检测结果有缺失，无法判断两窗报警状态是否相同':
      primary.detected===reference.detected ? '检测结果一致，均'+alarm(primary.detected) :
        '检测结果不同，本窗'+alarm(primary.detected)+'，参考窗'+alarm(reference.detected),
    differences:'仅本窗列出 '+only(primary,reference)+' · 仅参考窗列出 '+only(reference,primary),
    facts:[describe('本窗',primary),describe('参考窗',reference)],
    episode:'仿真序列 '+primary.episodeId,
    limit:(primary.start<reference.end && reference.start<primary.end?'两个时间窗存在重叠。':'')+
      '对比只反映程序判决，不能据此推断因果关系或故障演变。'
  };
}

export function compareWindows(primary,reference) {
  const {outcome,differences,facts,episode,limit}=windowComparison(primary,reference);
  return [
    '本窗相对参考窗 · 程序判决（B0）',outcome,differences,
    ...facts.flatMap(f=>['',f.title+' · '+f.status,f.task+' · '+f.candidates,f.digest]),
    '',episode,limit
  ].join('\n');
}
