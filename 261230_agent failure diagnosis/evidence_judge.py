"""Ground diagnostic verdicts in exact, visible input citations; never read gold labels."""
import copy
import re
import common as tr
import checklist as ck
VERSION='2026-12-31-evidence-v2-error-citations'
SOURCES=('task','metadata','observation','action','plan','memory','reflection','tool_response','agent_message')
RESULT_REQUIRED={'L1-02','L1-03','L2-R1','L2-R2'}
COMPARISON_REQUIRED={'L2-M1','L2-M2','L2-R1','L2-R2','L2-P3','L2-A1'}
HISTORY_REQUIRED={'L2-M1','L2-M2','L2-P3'}
OMISSION=re.compile(r'\.\.\.\[(?:\d+ chars omitted|steps \d+-\d+ omitted: length limit)\]\.\.\.')
TOOL_ROLES={'computer_terminal','computer terminal','computer','terminal','tool','browser','websurfer','filesurfer','executor'}


def grounded_instruction(original,ids):
    result_ids=', '.join(i for i in ids if i in RESULT_REQUIRED)
    comparison_ids=', '.join(i for i in ids if i in COMPARISON_REQUIRED)
    history_ids=', '.join(i for i in ids if i in HISTORY_REQUIRED)
    text=(original+'\n\n### Required evidence grounding (applies to every listed item)\n'
        'Keep the original v, step, and why fields. For v=true add a nonempty evidence array. For v=false, evidence may be omitted or []; retain the original why explanation. '
        'Each citation must have step, source, and quote. Copy a short exact quote from the visible supplied log; '
        'do not paraphrase, invent ellipses, quote omission markers, or reconstruct omitted content. '
        'Allowed sources: '+', '.join(SOURCES)+'. '
        'Use step=null only for task/metadata; all other sources require the integer from the actual [step N] marker. '
        'Use agent_message when a module is not explicitly tagged; do not invent module tags. '
        'For tool results recorded as message content (including Who&When terminal/browser replies), use tool_response; observation refers to an attached <obs> field. '
        'For v=true set step to the FIRST actual log step where that error occurs and include a citation from that step. '
        'A number inside an agent memory/reflection statement is not the actual [step N] marker. '
        'Agent memory, reflection, plans and assertions may themselves be wrong. They are claims, not proof of execution success/failure. '
        'For execution outcomes and actual state, use the corresponding observation or recorded tool response; '
        'an observation attached to [step N] belongs to the action in that step. In message logs, cite both the action request and corresponding response when they have different steps. '
        'A successful observation does not support a claim that the same action failed. For a format/environment execution error, an earlier action result does not establish failure of the current action; cite the observation of that action or its corresponding tool response. '
        'Distinguish a visible local error, a later consequence, and the first error; do not shift the error step to a later reflection. '
        'For a comparison cite both the claim/decision and its reference evidence, not one unsupported statement. '
        'Do not invent a quote to prove a negative verdict. If incomplete records prevent deciding, use v=null rather than false. '
        'Use v=null, step=null and evidence=[] whenever evidence is insufficient or conflicting.\n')
    if result_ids:text+='For ERROR verdicts on '+result_ids+', include an observation or a recognizable tool_response citation.\n'
    if comparison_ids:text+='For ERROR verdicts on '+comparison_ids+', include at least two distinct citations supporting the comparison.\n'
    if history_ids:text+='For ERROR verdicts on '+history_ids+', also cite an earlier log step or task/metadata reference.\n'
    return text+('Extended item example: {"v": true, "step": 2, "why": "<=15 words", '
                 '"evidence": [{"step": 2, "source": "observation", "quote": "exact visible text"}]}. '
                 'This example does not override the item-specific comparison requirements. Return the original items object, including every listed item.')


def visible_sources(trace,log):
    corpus={}
    task=trace.get('task_spec') or ''
    if task:
        text=tr.clip_ht(task,tr.TASK_CAP)
        if '[TASK] '+text in log:corpus[None,'task']=[text]
    if trace.get('meta'):
        text=', '.join(f'{k}={v}' for k,v in trace['meta'].items())
        if '[META] '+text in log:corpus[None,'metadata']=[text]
    for step in trace['steps']:
        # Whole-log clipping keeps whole rendered blocks. Excluded blocks are not valid evidence.
        if tr.render_step(step) not in log:continue
        index=step['i'];content=tr.clip_ht(step.get('content') or '',tr.STEP_CAP)
        corpus[index,'agent_message']=[content]
        obs=step.get('obs') or ''
        if obs:corpus[index,'observation']=[tr.clip_ht(obs,tr.OBS_CAP)]
        for tag in ('memory','reflection','plan','action'):
            pattern=r'<'+tag+r'\b[^>]*>(.*?)(?:</'+tag+r'\s*>|(?=<(?:memory|reflection|plan|action)\b)|$)'
            sections=re.findall(pattern,content,re.I|re.S)
            if sections:corpus[index,tag]=sections
        role=(step.get('agent') or '').strip().casefold()
        if role in TOOL_ROLES:corpus[index,'tool_response']=[content]
        else:
            # Some benchmark adapters put a captured page or terminal result under an expert role.
            marker=re.search(r'(?mi)^(?:exitcode:|Code output:|Address:)',content)
            if marker:corpus[index,'tool_response']=[content[marker.start():]]
    return corpus


def validate_item(iid,record,corpus,nsteps):
    if not isinstance(record,dict) or type(record.get('v')) is not bool:
        return {'status':'not_assessable','reasons':['model_null_or_invalid_verdict'],'evidence':[]}
    reasons=[];citations=[];value=record['v'];step=record.get('step')
    if value and (type(step) is not int or not 0<=step<nsteps):reasons.append('invalid_error_step')
    evidence=record.get('evidence')
    if evidence is None:evidence=[]
    if not isinstance(evidence,list):reasons.append('invalid_evidence_type');evidence=[]
    if value and not evidence:reasons.append('missing_evidence')
    for entry in evidence:
        if not isinstance(entry,dict):reasons.append('invalid_citation');continue
        source=entry.get('source');index=entry.get('step');quote=entry.get('quote')
        if source not in SOURCES:reasons.append('invalid_source');continue
        if source in ('task','metadata'):
            if index is not None:reasons.append('task_metadata_step_must_be_null');continue
        elif type(index) is not int or not 0<=index<nsteps:
            reasons.append('invalid_citation_step');continue
        if not isinstance(quote,str) or not quote.strip():reasons.append('empty_quote');continue
        if OMISSION.search(quote):reasons.append('omission_marker_is_not_evidence');continue
        original_source=source
        if not any(quote in text for text in corpus.get((index,source),[])):
            alias={'observation':'tool_response','tool_response':'observation'}.get(source)
            if alias and any(quote in text for text in corpus.get((index,alias),[])):source=alias
            else:reasons.append('quote_not_in_visible_step_source');continue
        citation={'step':index,'source':source,'quote':quote}
        if source!=original_source:citation['provided_source']=original_source
        if citation not in citations:citations.append(citation)
    if value and not any(c['step']==step for c in citations):reasons.append('no_citation_at_error_step')
    if value and iid in RESULT_REQUIRED and not any(c['source'] in ('observation','tool_response') for c in citations):
        reasons.append('actual_result_source_required')
    if value and iid in ('L1-02','L1-03') and type(step) is int:
        aligned=any((c['source']=='observation' and c['step']==step) or
                    (c['source']=='tool_response' and type(c['step']) is int and c['step']>=step) for c in citations)
        if not aligned:reasons.append('execution_result_not_aligned_with_error_step')
    if value and iid in COMPARISON_REQUIRED and len({(c['step'],c['quote']) for c in citations})<2:reasons.append('comparison_requires_two_citations')
    if value and type(step) is int and iid in HISTORY_REQUIRED and not any(c['step'] is None or c['step']<step for c in citations):
        reasons.append('earlier_reference_required')
    return {'status':'rejected' if reasons else 'accepted','reasons':list(dict.fromkeys(reasons)),'evidence':citations,'citation_required':value}


class GroundedClient:
    """Preserve L0 and the original judge; extend and validate upper-layer calls only."""
    def __init__(self,llm,trace):
        self.llm=llm;self.trace=trace;self.validation={};self.raw={}
    def __getattr__(self,name):return getattr(self.llm,name)
    def ask(self,log,instruction,*args,**kwargs):
        upper=instruction.startswith('[Instruction] L1 -') or instruction.startswith('[Instruction] L2 -')
        if not upper:return self.llm.ask(log,instruction,*args,**kwargs)
        ids=re.findall(r'^- ((?:L1-\d+|L2-[A-Z]\d+)):',instruction,re.M)
        result,usage=self.llm.ask(log,grounded_instruction(instruction,ids),*args,**kwargs)
        corpus=visible_sources(self.trace,log)
        if not isinstance(result.get('items'),dict):return result,usage
        modified=copy.deepcopy(result)
        for iid in ids:
            record=result['items'].get(iid)
            self.raw[iid]=copy.deepcopy(record)
            validation=validate_item(iid,record,corpus,len(self.trace['steps']))
            self.validation[iid]=validation
            if validation['status']=='rejected':
                modified['items'][iid]={**record,'v':None,'step':None}
        return modified,usage
    def annotate(self,row):
        row['evidence_version']=VERSION
        row['raw_diagnostic_items']=self.raw
        row['evidence_validation']=self.validation
        row['evidence_rejected_ids']=[i for i,v in self.validation.items() if v['status']=='rejected']
        row['evidence_accepted_ids']=[i for i,v in self.validation.items() if v['status']=='accepted']
        for layer in ('l1','l2'):
            for iid,value in (row.get(layer) or {}).items():
                validation=self.validation.get(iid)
                if validation and validation['status']=='rejected' and not (value.get('reason') or '').startswith('dep:'):
                    value.update(status=ck.INDET,reason='evidence:'+','.join(validation['reasons']),step=None)
        return row


def proposed_trace(llm,trace,judge):
    adapter=GroundedClient(llm,trace)
    return adapter.annotate(judge(adapter,trace))
