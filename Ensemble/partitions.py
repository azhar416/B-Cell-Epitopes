"""The disjoint-feature ensemble: which columns go to which member.

A member of an ensemble here is a classifier fitted on a named set of feature
groups -- a *space*. The study's claim is that splitting the columns between
members and averaging their votes beats one model on the same columns, so the
members must not share columns. This module is where that is enforced, and the
enforcement is strict: `check_disjoint` refuses any overlap at all, which is
strictly stronger than refusing a subset. PL = (prop, len) and
PLP = (prop, len, protglobal, protlen) can therefore never be members of the
same ensemble, because PL is contained in PLP; neither can two spaces that
merely share one group without either containing the other.

The union of a partition's members is *not* a member. It is the baseline the
partition has to beat: one model on exactly the columns the ensemble had
between them. Without it, "the ensemble beats its best member" only says that
more columns help, which is not the claim. So every union is a superset of
every member by construction, and that is the point of it.

Cost is set by the number of distinct spaces, not by the number of partitions:
each space is fitted once and its out-of-fold vector reused, so partitions that
share a member or a union cost nothing extra.
"""

from __future__ import annotations

from Ensemble.CFG import ALL_GROUPS, GROUP_WIDTHS

#: Named feature representations. Dipeptide composition is deliberately absent:
#: SMOTE interpolates between minority neighbours, and in 400 columns of sparse
#: counts the interpolated point corresponds to no real sequence. `pos` and
#: `protid` are absent too, because both encode every row of the external set
#: to -1 and so carry nothing there.
SPACES: dict[str, tuple[str, ...]] = {
    "PROP": ("prop",),
    "PL": ("prop", "len"),
    "PLP": ("prop", "len", "protglobal", "protlen"),
    "PROT": ("protglobal", "protlen"),
    "LEN+PROT": ("len", "protglobal", "protlen"),
    "AAC": ("aac",),
    "FLANK": ("flank",),
    "AAC+FLANK": ("aac", "flank"),
}

#: The declared shortlist, each entry with a reason statable before the data is
#: seen. The 301 disjoint pairs these six groups admit cannot be defended in
#: Methods, and taking the best of 301 on the same out-of-fold rows that scored
#: them would be almost all inflation.
#:
#: P4 and P5 are expected to lose for reasons statable in advance -- `len`
#: alone is one column, and PROT is constant inside every protein so it cannot
#: rank peptides within one at all -- and they are included anyway so that the
#: data says it rather than a comment.
PARTITIONS: dict[str, tuple[str, ...]] = {
    "P1": ("PL", "AAC"),
    "P2": ("PL", "FLANK"),
    "P3": ("PL", "AAC+FLANK"),
    "P4": ("PROP", "LEN+PROT"),
    "P5": ("PL", "PROT"),
    "P6": ("PLP", "AAC+FLANK"),
    "P7": ("AAC", "FLANK"),
    "E1": ("PL", "AAC", "FLANK"),
    "E2": ("PLP", "AAC", "FLANK"),
}

#: Why each partition is on the shortlist, carried next to it so Methods and
#: the code cannot drift apart.
PARTITION_REASONS: dict[str, str] = {
    "P1": "phase-1 winner paired with composition: the most different information",
    "P2": "phase-1 winner paired with flanking context, not peptide content",
    "P3": "the strongest partner still disjoint from PL",
    "P4": "separates len from prop, to measure what that costs",
    "P5": "the direct test of whether the protein block adds anything beyond PL",
    "P6": "P3 with the protein block added to member A; union matches E2",
    "P7": "control: no propensity columns at all",
    "E1": "three members, union identical to P3",
    "E2": "three members, union identical to P6",
}


def canonical(groups) -> tuple[str, ...]:
    """Feature groups in the one canonical order, deduplicated."""
    present = set(groups)
    unknown = present - set(GROUP_WIDTHS)
    if unknown:
        raise ValueError(
            f"unknown feature groups {sorted(unknown)}; "
            f"known groups are {ALL_GROUPS}."
        )
    return tuple(group for group in ALL_GROUPS if group in present)


def space_groups(name: str) -> tuple[str, ...]:
    """The groups a named space switches on, in canonical order."""
    if name not in SPACES:
        raise ValueError(
            f"unknown space {name!r}; known spaces are {sorted(SPACES)}."
        )
    return canonical(SPACES[name])


def space_width(name: str) -> int:
    """How many columns a space builds on this data."""
    return sum(GROUP_WIDTHS[group] for group in space_groups(name))


def check_disjoint(members) -> tuple[str, ...]:
    """Refuse members that share any feature group; return their union.

    The message names the relation that failed, because the cases call for
    different fixes: a subset means one member is a strictly weaker view of
    another, and a plain overlap means both would vote partly on the same
    columns.
    """
    members = tuple(members)
    if len(members) < 2:
        raise ValueError("an ensemble needs at least two members.")
    if len(set(members)) != len(members):
        raise ValueError(f"members repeat a space: {members}.")

    seen: set[str] = set()
    for position, name in enumerate(members):
        groups = set(space_groups(name))
        for earlier in members[:position]:
            other = set(space_groups(earlier))
            shared = groups & other
            if not shared:
                continue
            if groups < other:
                relation = f"{name} is a subset of {earlier}"
            elif other < groups:
                relation = f"{earlier} is a subset of {name}"
            elif groups == other:
                relation = f"{name} and {earlier} cover the same groups"
            else:
                relation = f"{name} and {earlier} overlap"
            raise ValueError(
                f"members are not disjoint: {relation} "
                f"(shared groups {sorted(shared)}). Members of one ensemble "
                "must not share a feature group, so that neither votes partly "
                "on the other's columns."
            )
        seen |= groups
    return canonical(seen)


def partition_members(name: str) -> tuple[str, ...]:
    """The member spaces of a declared partition, after the disjoint check."""
    if name not in PARTITIONS:
        raise ValueError(
            f"unknown partition {name!r}; declared partitions are "
            f"{sorted(PARTITIONS)}."
        )
    members = PARTITIONS[name]
    check_disjoint(members)
    return members


def union_groups(name: str) -> tuple[str, ...]:
    """The groups a partition's baseline model is fitted on."""
    return check_disjoint(partition_members(name))


def union_space_name(groups) -> str:
    """A stable name for a union, so two partitions sharing one share the fit."""
    return "U:" + "+".join(canonical(groups))


def resolve_space(groups) -> str:
    """The name to fit a set of groups under, preferring a declared space.

    Deduplication is by groups, not by name. P5's union is exactly PLP's
    groups and P7's union is exactly AAC+FLANK's, so naming unions
    independently would pay for the same fit twice under two names -- and
    worse, would let the same vector appear in a table as two different things.
    """
    wanted = canonical(groups)
    for name in SPACES:
        if space_groups(name) == wanted:
            return name
    return union_space_name(wanted)


def required_spaces(partitions=None) -> dict[str, tuple[str, ...]]:
    """Every space that has to be fitted, members and union baselines together.

    Deduplicated by group signature, so a union that coincides with a declared
    space, or with another partition's union, is fitted once. This is the
    quantity that sets the runtime.
    """
    names = tuple(PARTITIONS) if partitions is None else tuple(partitions)
    needed: dict[str, tuple[str, ...]] = {}
    for partition in names:
        for member in partition_members(partition):
            needed[member] = space_groups(member)
        union = union_groups(partition)
        needed[resolve_space(union)] = union
    return needed


def validate_registry(partitions=None) -> dict[str, dict]:
    """Check every declared partition and describe it.

    Called at the top of the ensemble notebook: a registry that cannot pass
    this should stop the run before any fitting happens, not after.
    """
    names = tuple(PARTITIONS) if partitions is None else tuple(partitions)
    described: dict[str, dict] = {}
    for partition in names:
        members = partition_members(partition)
        union = union_groups(partition)
        described[partition] = {
            "members": members,
            "member_groups": {name: space_groups(name) for name in members},
            "member_widths": {name: space_width(name) for name in members},
            "union_groups": union,
            "union_name": resolve_space(union),
            "union_width": sum(GROUP_WIDTHS[group] for group in union),
            "reason": PARTITION_REASONS.get(partition, ""),
        }
    return described


def describe_registry(partitions=None) -> str:
    """The registry as a table, printed by the notebook before it fits."""
    described = validate_registry(partitions)
    header = f"{'':4}  {'members':34}  {'cols':>5}  {'union':>5}  reason"
    lines = [header]
    for name, entry in described.items():
        members = " + ".join(
            f"{member}({entry['member_widths'][member]})"
            for member in entry["members"]
        )
        total = sum(entry["member_widths"].values())
        lines.append(
            f"{name:4}  {members:34}  {total:5}  "
            f"{entry['union_width']:5}  {entry['reason']}"
        )
    spaces = required_spaces(partitions)
    lines.append("")
    lines.append(
        f"{len(described)} partitions need {len(spaces)} distinct spaces "
        "fitted: " + ", ".join(sorted(spaces))
    )
    return "\n".join(lines)
