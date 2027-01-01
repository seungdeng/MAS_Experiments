"""Parse explicit final answers and complete diagnostic JSON without editing outputs."""
import json
import copy
import re
VERSION='2026-12-31-final-response-parser-v2'
THOUGHT_TAG=re.compile(r'<(/?)(plan|think|analysis|reasoning)\b[^>]*>',re.I)


def final_visible_text(text):
    """Exclude nested thought blocks; retain text and answer tags outside them."""
    if not isinstance(text,str):return ''
    pieces=[];stack=[];cursor=0
    for match in THOUGHT_TAG.finditer(text):
        if not stack:pieces.append(text[cursor:match.start()])
        closing,tag=match.group(1),match.group(2).lower()
        if closing:
            if tag in stack:
                while stack:
                    if stack.pop()==tag:break
        else:stack.append(tag)
        cursor=match.end()
    if not stack:pieces.append(text[cursor:])
    return re.sub(r'</?answer\b[^>]*>','\n',''.join(pieces),flags=re.I)


def label_pattern(label):
    return r'^[ \t]*(?:[-*][ \t]+)?(?:\d+[.)][ \t]+)?(?:\*\*)?'+re.escape(label)+r'(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*'


def parse_prediction(text):
    visible=final_visible_text(text)
    starts=list(re.finditer(label_pattern('Agent Name'),visible,re.M|re.I))
    result={'step':None,'agent':None,'module':None,'reason':''}
    if not starts:return result
    block=visible[starts[-1].start():]
    def line(label):
        match=re.search(label_pattern(label)+r'([^\r\n]*)',block,re.M|re.I)
        return match.group(1).strip().strip('*`').strip() if match else None
    result['agent']=line('Agent Name')
    number=re.fullmatch(r'\(?[ \t]*(\d+)[ \t]*\)?[. \t]*',line('Step Number') or '')
    if number:result['step']=int(number.group(1))
    reason=re.search(label_pattern('Reason for Mistake')+r'([\s\S]*)',block,re.M|re.I)
    if reason:result['reason']=reason.group(1).strip().removesuffix('```').strip()
    return result


def extract_items_json(text):
    """Return the last complete items object; never synthesize braces or values."""
    visible=final_visible_text(text);decoder=json.JSONDecoder();candidates=[]
    for match in re.finditer(r'\{',visible):
        try:value,end=decoder.raw_decode(visible,match.start())
        except (ValueError,RecursionError):continue
        if isinstance(value,dict) and isinstance(value.get('items'),dict):candidates.append((end,match.start(),value))
    return max(candidates,key=lambda x:(x[0],-x[1]))[2] if candidates else None


def reparse_row(row):
    """Change only postprocessing of an existing raw final response; never call a model."""
    if not isinstance(row.get('raw_attribution_output'),str):return copy.deepcopy(row)
    updated=copy.deepcopy(row);previous=copy.deepcopy(row.get('pred') or {})
    updated['pred']=parse_prediction(row['raw_attribution_output'])
    errors=dict(row.get('errors') or {})
    old_error=errors.get('attribute','')
    if updated['pred']['step'] is not None and str(old_error).startswith('original_all_at_once_step_parse_failed'):
        errors.pop('attribute',None)
    if updated['pred']['step'] is None and not errors:
        errors['attribute']='original_all_at_once_step_parse_failed'
    if errors:updated['errors']=errors
    else:updated.pop('errors',None)
    updated['postprocessing']={'version':VERSION,'source_pred':previous,'source_errors':row.get('errors'),
                               'step_changed':previous.get('step')!=updated['pred']['step'],
                               'scope':'raw final response only; diagnostics consumed by model unchanged'}
    updated['response_parser_version']=VERSION
    return updated
