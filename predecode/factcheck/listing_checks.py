import unittest
from listing_signals import Listing, mentions, statuses, KEYS
from review_listing import checks_for


class TestListings(unittest.TestCase):
    def test_polarity(self):
        for text, expected in [
            ("The cafe does not offer Wi-Fi.", -1),
            ("Free wifi is available.", 1),
            ("WiFi is not available.", -1),
            ("Wi-Fi availability is not specified.", 0),
            ("There is no information about WiFi.", 0),
        ]:
            self.assertEqual(mentions(text)["wifi"], expected)
        mm = mentions("There is no music, but outdoor seating is available.")
        self.assertEqual(mm["music"], -1)
        self.assertEqual(mm["outdoor"], 1)

    def test_context_switch(self):
        text = "The cafe does not offer Wi-Fi."
        for state, issue in [(None, "нет сведений"), ("no", None), ("free", "да")]:
            x = Listing({"attributes": {"WiFi": state}}, 42)
            row = x.scan(text, 0, 1)
            self.assertEqual(row["ternary_unknown_negative"], int(state is None))
            self.assertEqual(row["ternary_conflict"], int(state == "free"))
            self.assertEqual(row["binary_support"], int(state != "free"))
            out = checks_for(text, x)
            if issue is None:
                self.assertFalse(out)
            else:
                self.assertEqual(out[0]["recorded"], issue)

    def test_parking(self):
        x = Listing({"attributes": {"BusinessParking": {"street": True, "garage": False}}}, 42)
        self.assertEqual(x.states["parking"], 1)
        self.assertEqual(x.states["garage"], -1)
        self.assertEqual(x.states["lot"], 0)
        self.assertFalse(mentions("Located on Willow Street."))
        self.assertEqual(x.scan("The cafe offers garage parking.", 0, 1)["ternary_conflict"], 1)

    def test_null_not_no(self):
        s = statuses({})
        self.assertEqual(set(s), set(KEYS))
        self.assertTrue(all(v == 0 for v in s.values()))
        row = Listing({}, 1).scan("Details on music are unknown.", 0, 1)
        self.assertEqual(row["ternary_unknown"], 0)


if __name__ == "__main__":
    unittest.main()
