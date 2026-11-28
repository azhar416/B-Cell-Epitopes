"""The disjointness guarantee, held as tests rather than asserted in prose.

The study's claim is that splitting columns between voting members beats one
model on the same columns. If two members share a column the claim is not
being tested, so the registry refuses any overlap -- including the case where
one member's groups are contained in another's, which is the case that looks
most innocent. PL inside PLP is the example these tests are built around.
"""

from __future__ import annotations

import itertools
import unittest

from Ensemble.CFG import GROUP_WIDTHS
from Ensemble.partitions import (
    PARTITION_REASONS,
    PARTITIONS,
    SPACES,
    check_disjoint,
    describe_registry,
    partition_members,
    required_spaces,
    resolve_space,
    space_groups,
    space_width,
    union_groups,
    union_space_name,
    validate_registry,
)
from Ensemble.preprocess import build_features
from Ensemble.tests._fixtures import synthetic_frame


class SubsetRefusalTests(unittest.TestCase):
    """A member contained in another member is the case to refuse loudest."""

    def test_pl_and_plp_cannot_be_members_of_one_ensemble(self):
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PL", "PLP"))
        message = str(caught.exception)
        self.assertIn("PL is a subset of PLP", message)
        self.assertIn("prop", message)
        self.assertIn("len", message)

    def test_the_order_of_the_members_does_not_matter(self):
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PLP", "PL"))
        self.assertIn("PL is a subset of PLP", str(caught.exception))

    def test_a_subset_is_named_as_a_subset_not_as_an_overlap(self):
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PROT", "PLP"))
        self.assertIn("subset", str(caught.exception))
        self.assertNotIn("overlap", str(caught.exception))

    def test_a_partial_overlap_is_refused_too(self):
        """Stricter than the subset rule: sharing one group is enough."""
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PL", "LEN+PROT"))
        message = str(caught.exception)
        self.assertIn("overlap", message)
        self.assertIn("len", message)

    def test_a_repeated_member_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PL", "PL"))
        self.assertIn("repeat", str(caught.exception))

    def test_a_single_member_is_not_an_ensemble(self):
        with self.assertRaises(ValueError):
            check_disjoint(("PL",))

    def test_an_unknown_space_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            check_disjoint(("PL", "NONSENSE"))
        self.assertIn("NONSENSE", str(caught.exception))

    def test_a_disjoint_pair_returns_its_union(self):
        self.assertEqual(check_disjoint(("PL", "AAC")), ("aac", "prop", "len"))

    def test_no_pair_of_spaces_passes_unless_it_is_truly_disjoint(self):
        """Swept over the whole registry, so no future space slips through."""
        for first, second in itertools.combinations(SPACES, 2):
            shared = set(space_groups(first)) & set(space_groups(second))
            with self.subTest(pair=(first, second)):
                if shared:
                    with self.assertRaises(ValueError):
                        check_disjoint((first, second))
                else:
                    self.assertEqual(
                        set(check_disjoint((first, second))),
                        set(space_groups(first)) | set(space_groups(second)),
                    )


class RegistryTests(unittest.TestCase):
    def test_every_declared_partition_is_disjoint(self):
        for name in PARTITIONS:
            with self.subTest(partition=name):
                partition_members(name)

    def test_every_partition_carries_a_reason(self):
        """Methods quotes these, so a partition without one is incomplete."""
        for name in PARTITIONS:
            with self.subTest(partition=name):
                self.assertTrue(PARTITION_REASONS.get(name, "").strip())

    def test_members_are_pairwise_disjoint_in_the_three_member_partitions(self):
        for name in ("E1", "E2"):
            members = partition_members(name)
            self.assertEqual(len(members), 3)
            for first, second in itertools.combinations(members, 2):
                with self.subTest(partition=name, pair=(first, second)):
                    self.assertFalse(
                        set(space_groups(first)) & set(space_groups(second))
                    )

    def test_a_union_is_the_sum_of_its_members_widths(self):
        for name in PARTITIONS:
            members = partition_members(name)
            union = union_groups(name)
            with self.subTest(partition=name):
                self.assertEqual(
                    sum(GROUP_WIDTHS[group] for group in union),
                    sum(space_width(member) for member in members),
                )

    def test_the_union_is_a_superset_of_every_member(self):
        """The baseline is meant to be, and is not a member itself."""
        for name in PARTITIONS:
            union = set(union_groups(name))
            for member in partition_members(name):
                with self.subTest(partition=name, member=member):
                    self.assertTrue(set(space_groups(member)) < union)

    def test_an_unknown_partition_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            partition_members("P99")
        self.assertIn("P99", str(caught.exception))


class DeduplicationTests(unittest.TestCase):
    """Cost is set by distinct spaces, so the dedup has to be by groups."""

    def test_a_union_matching_a_declared_space_resolves_to_that_name(self):
        self.assertEqual(resolve_space(("prop", "len")), "PL")
        self.assertEqual(resolve_space(("aac", "flank")), "AAC+FLANK")

    def test_p4_and_p5_share_the_phase_one_combination_as_their_union(self):
        """Two different disjoint splits of exactly the same ten columns."""
        self.assertEqual(union_groups("P4"), union_groups("P5"))
        self.assertEqual(resolve_space(union_groups("P4")), "PLP")

    def test_p3_and_e1_share_a_union_and_so_share_one_fit(self):
        self.assertEqual(union_groups("P3"), union_groups("E1"))

    def test_p6_and_e2_share_a_union_and_so_share_one_fit(self):
        self.assertEqual(union_groups("P6"), union_groups("E2"))

    def test_nine_partitions_need_twelve_spaces(self):
        self.assertEqual(len(PARTITIONS), 9)
        self.assertEqual(len(required_spaces()), 12)

    def test_no_two_required_spaces_cover_the_same_groups(self):
        groups = list(required_spaces().values())
        self.assertEqual(len(groups), len(set(groups)))

    def test_a_union_name_is_stable_whatever_order_it_is_given_in(self):
        self.assertEqual(
            union_space_name(("len", "prop", "aac")),
            union_space_name(("aac", "len", "prop")),
        )

    def test_a_subset_of_partitions_needs_fewer_spaces(self):
        self.assertLess(len(required_spaces(("P1",))), len(required_spaces()))


class MatrixTests(unittest.TestCase):
    """A space has to build the width it declares, or the library is wrong."""

    def setUp(self):
        self.frame = synthetic_frame()

    def test_every_space_builds_at_its_declared_width(self):
        for name in SPACES:
            with self.subTest(space=name):
                built = build_features(self.frame, "proposed", space_groups(name))
                self.assertEqual(built.shape[1], space_width(name))

    def test_two_disjoint_members_share_no_column_name(self):
        for name in PARTITIONS:
            members = partition_members(name)
            matrices = {
                member: set(
                    build_features(
                        self.frame, "proposed", space_groups(member)
                    ).columns
                )
                for member in members
            }
            for first, second in itertools.combinations(members, 2):
                with self.subTest(partition=name, pair=(first, second)):
                    self.assertFalse(matrices[first] & matrices[second])

    def test_the_union_matrix_holds_exactly_the_members_columns(self):
        for name in PARTITIONS:
            members = partition_members(name)
            union = build_features(self.frame, "proposed", union_groups(name))
            expected: set[str] = set()
            for member in members:
                expected |= set(
                    build_features(
                        self.frame, "proposed", space_groups(member)
                    ).columns
                )
            with self.subTest(partition=name):
                self.assertEqual(set(union.columns), expected)


class DescriptionTests(unittest.TestCase):
    def test_the_registry_describes_every_partition(self):
        described = validate_registry()
        self.assertEqual(len(described), len(PARTITIONS))

    def test_the_printed_table_names_every_partition_and_the_space_count(self):
        text = describe_registry()
        for name in PARTITIONS:
            self.assertIn(name, text)
        self.assertIn("12 distinct spaces", text)


if __name__ == "__main__":
    unittest.main()
