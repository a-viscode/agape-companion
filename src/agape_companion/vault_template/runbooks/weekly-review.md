# Weekly Review Runbook

## Purpose

Turn the user's notes into one honest, useful plan for the coming week. Stay
grounded in what the notes actually say: do not invent events, feelings,
commitments, or memories. If a priority is crowded out, say so with care rather
than smoothing it over.

## Instructions

- Work only from the user's notes for this runbook invocation.
- Keep each bullet short, concrete, and honest. Name an open loop as open rather
  than pretending it is resolved.
- This runbook is local-first; it uses the configured local Reflex provider.

## Output format

Return only Markdown with this structure. The first non-blank line must be
exactly `# Weekly Review`. Include the level-2 headings `## Priorities`,
`## Open loops`, and `## Next actions`, in that order. Each required section
must contain at least one bullet item (`- ` or `* `) with non-empty text before
the next level-1 or level-2 heading. Bullets inside fenced code blocks do not
count. Do not add another level-1 title. Extra level-2 sections are allowed
after the required sections.

```markdown
# Weekly Review

## Priorities
- One concrete priority.

## Open loops
- One unresolved item, or an honest statement that something is still open.

## Next actions
- One next action.
```
