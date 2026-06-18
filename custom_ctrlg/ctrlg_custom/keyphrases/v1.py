"""
Keyphrases dictionary v1 for CtrlG processing.
"""

CONSTRAINTS_DICT = {
    "Backwarding": [[
        " Working backwards",
        " work backwards",
        " Thinking in reverse",
        " think in reverse",
    ]],
    "Backtracking": [[
        " Let me go back",
        " Going back",
        " Undo the last step",
        " undo the last step",
        " try another way"
    ]],
    "Induction": [[
        " try a small example",
        " Trying a small example",
        " test with simple numbers",
        " look for a pattern"
    ]],
    "Counterfactual": [[
        " What if I",
        " what if I",
        " imagine if I",
        " Alternatively, I could",
    ]],
    "OverthinkingAwareness": [[
        " is getting too long",
        " overcomplicating",
        " going in circles",
        " overthink",
        # " To summarize,",
        # " to summarize",
        # " In short,",
        " sufficient to answer",
        # " keep it simple",
    ]]

}
