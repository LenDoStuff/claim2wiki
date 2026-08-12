"""Small styles for Claim2Wiki-owned markup and evidence highlights."""

CSS = """
<style>
:root {
    --c2w-muted: #4b5563;
    --c2w-line: #d1d5db;
    --c2w-accent: #2563eb;
}

.c2w-brand { font-size: 1.08rem; font-weight: 750; letter-spacing: .02em; }
.c2w-brand-mark { color: var(--c2w-accent); margin-right: .35rem; }
.c2w-kicker {
    color: var(--c2w-accent);
    font-size: .75rem;
    font-weight: 750;
    letter-spacing: .12em;
    text-transform: uppercase;
}
.c2w-breadcrumb, .c2w-result, .c2w-footer { color: var(--c2w-muted); }
.c2w-breadcrumb { font-size: .84rem; margin-bottom: .55rem; }
.c2w-description { color: var(--c2w-muted); line-height: 1.55; max-width: 760px; }
.c2w-badges { display: flex; flex-wrap: wrap; gap: .45rem; margin: .9rem 0 1.6rem; }
.c2w-badge {
    border: 1px solid var(--c2w-line);
    border-radius: 999px;
    color: var(--c2w-muted);
    font-size: .76rem;
    padding: .28rem .62rem;
}
.c2w-result { font-size: .75rem; line-height: 1.3; margin: -.2rem 0 .7rem; }
.c2w-footer {
    border-top: 1px solid var(--c2w-line);
    font-size: .78rem;
    margin-top: 3rem;
    padding-top: 1rem;
}
.unavailable-link { border-bottom: 1px dotted currentColor; cursor: help; }

.evidence-anchor { display: block; height: 0; scroll-margin-top: 35vh; }
p:has(> .evidence-anchor--active),
li:has(.evidence-anchor--active),
p:has(> .evidence-anchor:target),
li:has(.evidence-anchor:target) {
    animation: c2w-evidence-pulse 1.15s ease-out;
    background: #fff2a8;
    border-left: 4px solid #c58b00;
    border-radius: .35rem;
    box-shadow: 0 0 0 1px rgb(197 139 0 / 22%);
    color: #111827;
    padding: .8rem 1rem;
}
@keyframes c2w-evidence-pulse {
    from { background: #ffd85a; box-shadow: 0 0 0 5px rgb(197 139 0 / 24%); }
    to { background: #fff2a8; box-shadow: 0 0 0 1px rgb(197 139 0 / 22%); }
}
</style>
"""

__all__ = ["CSS"]
