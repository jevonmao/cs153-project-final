"""GTO spot-lookup package.

Maps a live HU 200BB game node onto the pre-computed CFR solve database at
`/home/jevon/solves_combo/` and returns the GTO strategy for the spot. Used
by `pokerbench_api.py --enable-tools` to feed a GTO oracle into the LLM
agent loop.

Import submodules directly, e.g. `from gto_lookup.lookup import GtoLookup`.
See `/home/jevon/.claude/plans/solved-poker-gto-spots-cryptic-clarke.md`.
"""
