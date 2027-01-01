"""Three full experiment names; original diagnostic layer IDs are retained."""
ALL_AT_ONCE='All-at-Once'
STEP_BY_STEP='Step-by-Step'
PROPOSED_ALL_AT_ONCE='Proposed (All-at-Once)'
ALL_ITEMS_ALL_AT_ONCE='All 12 Diagnostic Items (All-at-Once)'
METHODS=(ALL_AT_ONCE,PROPOSED_ALL_AT_ONCE,ALL_ITEMS_ALL_AT_ONCE)
SPECS={ALL_AT_ONCE:(ALL_AT_ONCE,'Baseline'),PROPOSED_ALL_AT_ONCE:(ALL_AT_ONCE,'Proposed'),ALL_ITEMS_ALL_AT_ONCE:(ALL_AT_ONCE,'All 12 Diagnostic Items')}
CONTRASTS=((PROPOSED_ALL_AT_ONCE,ALL_AT_ONCE),(ALL_ITEMS_ALL_AT_ONCE,ALL_AT_ONCE),(PROPOSED_ALL_AT_ONCE,ALL_ITEMS_ALL_AT_ONCE))
OMNIBUS_FAMILIES={ALL_AT_ONCE:METHODS}
def contrast_name(left,right):return left+' minus '+right
