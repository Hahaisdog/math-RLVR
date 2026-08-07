import unittest

from rlvr.distributed import DistributedContext


class DistributedContextTests(unittest.TestCase):
    def test_rank_shard_is_disjoint_and_complete(self):
        values = list(range(11))
        shards = [
            DistributedContext(rank=rank, local_rank=rank, world_size=4).shard(
                values
            )
            for rank in range(4)
        ]

        self.assertEqual(shards[2], [2, 6, 10])
        self.assertEqual(sorted(item for shard in shards for item in shard), values)

    def test_single_process_context_is_main_and_disabled(self):
        context = DistributedContext()

        self.assertTrue(context.is_main)
        self.assertFalse(context.enabled)
        self.assertEqual(context.shard([1, 2, 3]), [1, 2, 3])
