// Optional window reports have a different contract from uploaded material reports.
const digest = value => typeof value==='string' && /^[a-f0-9]{64}$/i.test(value);

export async function loadWindow({api, jobId, current, requested}){
  const root='/v1/platform/jobs/'+encodeURIComponent(jobId)+'/r21/snapshots';
  const index=await api(root);
  if(!current())return null;
  const items=index?.snapshots;
  if(!Array.isArray(items)||!items.length||index.job_id&&index.job_id!==jobId)throw new Error('当前任务没有可核对的窗口');
  const windows=items.filter(item=>digest(item.snapshot_sha256)&&Number.isSafeInteger(item.binding?.window_index));
  const preferred=requested?.sha||(!requested&&index.resume_snapshot_sha256);
  let item=windows.find(x=>x.snapshot_sha256===preferred);
  if(!preferred&&requested)item=windows.find(x=>x.binding.window_index===requested.index);
  if(!item&&!requested)item=windows.at(-1);
  if(!item||requested&&item.binding.window_index!==requested.index)throw new Error('指定窗口与任务目录不一致');
  const data=await api(root+'/'+item.snapshot_sha256);
  if(!current())return null;
  const binding=data?.binding;
  if(!binding||data.snapshot_sha256!==item.snapshot_sha256||!data.formal_decision||
     data.job_id&&data.job_id!==jobId||binding.job_id&&binding.job_id!==jobId||
     ['episode_id','window_index','start_s','end_s'].some(key=>binding[key]!==item.binding[key])){
    throw new Error('窗口绑定校验失败，已停止显示');
  }
  const formal=data.formal_decision;
  const interval=Number.isFinite(binding.start_s)&&Number.isFinite(binding.end_s)?
    binding.start_s+' – '+binding.end_s+' s':'未记录起止时间';
  return {
    sha:data.snapshot_sha256,index:binding.window_index,windows,interval,
    fields:[
      ['检测结果',formal.detected===true?'报警':formal.detected===false?'未报警':'未记录'],
      ['正式候选（B0）',formal.fault_candidate_ids?.join('、')||'未列出候选'],
      ['定位类型',formal.location_candidate_type||'未记录'],
      ['窗口状态',data.report_status||'未记录'],
      ['快照 SHA-256',data.snapshot_sha256],
    ]
  };
}
