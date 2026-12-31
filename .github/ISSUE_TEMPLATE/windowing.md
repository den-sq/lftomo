---
name: Windowing issue
about: A change to window or padding code. It starts with the owner's instruction, word for word.
---

## Owner's instruction (word for word, do not edit or restate)

> ...

## Names

Added: none
Removed: ...

If "Added" is not "none", stop here and wait for the owner.

"Names" does not include the creation of private helper functions or other non-public API not directly
addressed in the issue.

## Call sites

| File and line | Now | Change to |
|---|---|---|
| lftomo/pipeline/core.py:412 | drange(0, <buffer size>, 1) | ... |

## Worked numbers

The owner's example, or one the owner has checked.

## Output that may change

None. Or: which windows and which Stages give different numbers after this change, and why.

## Done when

- The call sites above are changed, and nothing else.
- The removed names are gone.
- CI shows no added name that is not listed above.
- The member-list test and the rows test pass.
- Output changed only where "Output that may change" says.
- For a fix, net source lines are at or below zero.

## Questions for the owner
