"""Full, unambiguous experiment names for commands, output, and saved reports."""
import argparse

ALL_AT_ONCE='All-at-Once'
STEP_BY_STEP='Step-by-Step'
PROPOSED_ALL_AT_ONCE='Proposed (All-at-Once)'
PROPOSED_STEP_BY_STEP='Proposed (Step-by-Step)'
ALL_ITEMS_ALL_AT_ONCE='All 12 Diagnostic Items (All-at-Once)'
ALL_ITEMS_STEP_BY_STEP='All 12 Diagnostic Items (Step-by-Step)'
METHODS=(ALL_AT_ONCE,STEP_BY_STEP,PROPOSED_ALL_AT_ONCE,PROPOSED_STEP_BY_STEP,ALL_ITEMS_ALL_AT_ONCE,ALL_ITEMS_STEP_BY_STEP)
SPECS={ALL_AT_ONCE:(ALL_AT_ONCE,'Baseline'),STEP_BY_STEP:(STEP_BY_STEP,'Baseline'),
       PROPOSED_ALL_AT_ONCE:(ALL_AT_ONCE,'Proposed'),PROPOSED_STEP_BY_STEP:(STEP_BY_STEP,'Proposed'),
       ALL_ITEMS_ALL_AT_ONCE:(ALL_AT_ONCE,'All 12 Diagnostic Items'),ALL_ITEMS_STEP_BY_STEP:(STEP_BY_STEP,'All 12 Diagnostic Items')}
COMMAND_NAMES={'all-at-once':ALL_AT_ONCE,'step-by-step':STEP_BY_STEP,
               'proposed-all-at-once':PROPOSED_ALL_AT_ONCE,'proposed-step-by-step':PROPOSED_STEP_BY_STEP,
               'all-items-all-at-once':ALL_ITEMS_ALL_AT_ONCE,'all-items-step-by-step':ALL_ITEMS_STEP_BY_STEP}
CONTRASTS=((PROPOSED_ALL_AT_ONCE,ALL_AT_ONCE),(ALL_ITEMS_ALL_AT_ONCE,ALL_AT_ONCE),(PROPOSED_ALL_AT_ONCE,ALL_ITEMS_ALL_AT_ONCE),
           (PROPOSED_STEP_BY_STEP,STEP_BY_STEP),(ALL_ITEMS_STEP_BY_STEP,STEP_BY_STEP),(PROPOSED_STEP_BY_STEP,ALL_ITEMS_STEP_BY_STEP),
           (STEP_BY_STEP,ALL_AT_ONCE),(PROPOSED_STEP_BY_STEP,PROPOSED_ALL_AT_ONCE),(ALL_ITEMS_STEP_BY_STEP,ALL_ITEMS_ALL_AT_ONCE))
OMNIBUS_FAMILIES={ALL_AT_ONCE:(ALL_AT_ONCE,PROPOSED_ALL_AT_ONCE,ALL_ITEMS_ALL_AT_ONCE),
                  STEP_BY_STEP:(STEP_BY_STEP,PROPOSED_STEP_BY_STEP,ALL_ITEMS_STEP_BY_STEP)}


def parse_method(value):
    if value in METHODS:return value
    if value in COMMAND_NAMES:return COMMAND_NAMES[value]
    raise argparse.ArgumentTypeError('Use a full method name: '+', '.join(COMMAND_NAMES))


def contrast_name(left,right):return left+' minus '+right
