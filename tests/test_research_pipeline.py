import unittest

from research_pipeline import _parse_itch1, simulate_queue_replay


class NasdaqParserTests(unittest.TestCase):
    def test_parses_legacy_add_and_execute_records(self):
        add = "00000001A000000001B000010MSFT    00010000Y"
        execute = "00000002E000000001000005123456789"

        parsed_add = _parse_itch1(add, 1)
        parsed_execute = _parse_itch1(execute, 2)

        self.assertEqual(len(add), 42)
        self.assertEqual(parsed_add["symbol"], "MSFT")
        self.assertEqual(parsed_add["side"], "B")
        self.assertEqual(parsed_add["price_ticks"], 10000)
        self.assertEqual(parsed_execute["quantity"], 5)

    def test_rejects_malformed_fixed_width_record(self):
        with self.assertRaisesRegex(ValueError, "Unexpected Add Order width"):
            _parse_itch1("00000001Ashort", 7)


class QueueReplayTests(unittest.TestCase):
    @staticmethod
    def point(index, message_type="", side="", price=100000, quantity=0):
        return {
            "timestamp_ms": index * 2,
            "type": message_type,
            "side": side,
            "event_price_ticks": price,
            "event_quantity": quantity,
            "bids": [(100000, 100)],
            "asks": [(100010, 100)],
        }

    def test_queue_must_be_consumed_before_partial_fill(self):
        points = [self.point(index) for index in range(12)]
        points[2] = self.point(2, "E", "B", quantity=100)
        points[3] = self.point(3, "E", "B", quantity=25)

        result = simulate_queue_replay(points, [0], [2], 0, 0)

        self.assertEqual(result["signals_submitted"], 1)
        self.assertEqual(result["filled_trades"], 1)
        self.assertEqual(result["partial_entries"], 1)
        self.assertEqual(result["trade_examples"][0]["filled_quantity"], 25)

    def test_no_fill_if_observed_execution_only_reaches_queue_ahead(self):
        points = [self.point(index) for index in range(12)]
        points[2] = self.point(2, "E", "B", quantity=100)

        result = simulate_queue_replay(points, [0], [2], 0, 0)

        self.assertEqual(result["signals_submitted"], 1)
        self.assertEqual(result["filled_trades"], 0)


if __name__ == "__main__":
    unittest.main()
