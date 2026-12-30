"""Verify initial prompt text before any experiment calls."""
import hashlib
import json
from pathlib import Path

def verify(ex):
    expected=json.loads((Path(__file__).resolve().parent/'docs/original_prompt_integrity.json').read_text(encoding='utf-8'))
    def check(text,reference,label):
        if hashlib.sha256(text.encode('utf-8')).hexdigest()!=reference:
            raise ValueError('Original prompt integrity failed: '+label+'; no experiment calls started')
    check(ex.tr.SYSTEM,expected['system_sha256'],'system')
    check(ex.l0_instruction(),expected['l0_sha256'],'L0')
    check(ex.upper_instruction(list(ex.L1)),expected['upper_all_sha256'],'merged L1')
    for case in expected['cases']:
        findings=ex.findings_block(case['l0'],case['l1'])
        check(findings,case['findings_sha256'],'findings')
        check(ex.attribution_instruction(case['trace'],findings),case['attribution_sha256'],'attribution')
        check(ex.attribution_instruction(case['trace']),case['baseline_sha256'],'baseline')
