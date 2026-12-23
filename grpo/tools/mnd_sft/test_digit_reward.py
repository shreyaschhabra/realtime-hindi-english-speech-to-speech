import unittest
from . import digit_reward as D


class DigitReward(unittest.TestCase):
    HI = 'मेरा नंबर छः शून्य एक सात आठ आठ तीन है'.split()   # 6017883
    LONG = 'नंबर एक तीन एक नौ छः छः सात दो दो पाँच'.split()  # 1319667225

    def test_runs(self):
        self.assertEqual(D.hindi_runs(self.HI), ['6017883'])
        self.assertEqual(D.hindi_runs('नंबर डबल आठ तीन एक'.split()), ['8831'])
        self.assertEqual(D.hindi_runs('मैं तीन चार लोग'.split()), [])
        self.assertEqual(D.hindi_runs('नंबर वन टू थ्री फोर फाइव सिक्स'.split()), ['123456'])   # Devanagari English digits
        self.assertEqual(D.hindi_runs('मैं नो नो नो नो नहीं'.split()), [])                      # English 'no' is not 9
        self.assertEqual(D.hindi_runs('तीन तीन चार चार घंटे'.split()), [])                      # distributive idiom

    def test_exact_in_any_written_form(self):
        for text in ('my number is six zero one seven, eight eight three', 'my number is 6017883', 'six zero one seven double eight three',
                     'six zero one seven and eight eight three', 'six zero one seven - uh - eight eight three'):
            s = D.score(self.HI, text)
            self.assertEqual(s['exact'], 1., text)
            self.assertAlmostEqual(s['term'], 1.5, msg=text)

    def test_not_exact_when_wrong_or_inflated(self):
        # Ajitesh's gameable cases: extra leading digit, extra trailing digit, hedge, wrong-then-right, soup
        cases = ['eight one three one nine six six seven two two five',
                 'one three one nine six six seven two two five nine',
                 'eight three one nine six six seven two two five, or one three one nine six six seven two two five',
                 'one three one nine six six seven two two six, sorry, one three one nine six six seven two two five',
                 '9 8 7 1 3 1 9 6 6 7 2 2 5 4 4']
        for text in cases:
            s = D.score(self.LONG, text)
            self.assertLess(s['exact'] + (s['term'] > 1.2), 1.0, text)
        clean = D.score(self.LONG, 'one three one nine six six seven two two five')
        self.assertEqual(clean['exact'], 1.)
        for text in cases:
            self.assertLess(D.score(self.LONG, text)['term'], clean['term'], text)

    def test_one_wrong_digit_keeps_similarity_not_exactness(self):
        s = D.score(self.HI, 'six zero one seven eight eight five')
        self.assertEqual(s['exact'], 0.)
        self.assertGreater(s['partial'], .8)

    def test_legit_three_digit_number_is_not_padding(self):
        hi = 'नंबर छः शून्य एक सात आठ आठ तीन और घर एक दो तीन'.split()      # 6017883 plus house number 123
        self.assertEqual(D.score(hi, 'number 6017883 and house 123')['exact'], 1.)
        self.assertEqual(D.score(hi, 'number 6017883 and house 123 and 456')['exact'], 0.)   # invented extra still removes credit

    def test_dropped_digits(self):
        self.assertEqual(D.score(self.HI, 'my number is missing')['term'], 0.)

    def test_no_digit_string_gives_no_term(self):
        self.assertIsNone(D.score('मैं कल बाज़ार गया'.split(), 'I went to the market yesterday'))


    # NUMFIX format (Minhaj, 2 Dec): the English now spells every digit as a word; the reward must keep working
    def test_numfix_spelled_digits_are_exact(self):
        hi = 'मेरा नंबर पाँच सात चार सात सात छह चार तीन तीन दो छह छह है'.split()
        self.assertEqual(D.score(hi, 'My number is five seven four seven seven six four three three two six six.')['exact'], 1.)
        self.assertEqual(D.score(hi, 'It is five, seven, four, seven, seven, six, four, three, three, two, six, six.')['exact'], 1.)

    def test_numfix_wrong_or_dropped_digit_is_not_exact(self):
        hi = 'पाँच सात चार सात सात छह चार तीन'.split()
        self.assertEqual(D.score(hi, 'it is five seven four seven seven six four two')['exact'], 0.)
        self.assertEqual(D.score(hi, 'it is five seven four seven six four three')['exact'], 0.)

    def test_numfix_double_triple_and_house_number(self):
        self.assertEqual(D.score('डबल सात तीन तीन छह'.split(), 'seven seven three three six')['exact'], 1.)
        hi = 'मकान एक दो तीन और नंबर पाँच सात चार सात सात'.split()
        self.assertEqual(D.score(hi, 'house one two three and number five seven four seven seven')['exact'], 1.)

    def test_numfix_pairs_and_cardinals_make_no_digit_run(self):
        # sixty-eight thirty-eight forty-one and 'one lakh eighty thousand' are not digit-by-digit strings
        self.assertIsNone(D.score('अड़सठ अड़तीस इकतालीस'.split(), 'sixty-eight thirty-eight forty-one'))
        self.assertIsNone(D.score('एक लाख अस्सी हज़ार'.split(), 'one lakh eighty thousand rupees'))


    # red team #10 edge cases
    def test_time_percent_and_fraction_do_not_merge_into_one_digit_string(self):
        self.assertEqual(D.english_segments('at 10:30 the rate was 12.5% and 3/4'), ['10', '30', '12', '5', '3', '4'])

    def test_numeral_characters_in_the_hindi_count_as_a_run(self):
        self.assertEqual(D.hindi_runs('नंबर ५ ७ ४ ७ ७'.split()), ['57477'])
        self.assertEqual(D.hindi_runs(['५७४७७']), ['57477'])
        self.assertEqual(D.score('नंबर ५ ७ ४ ७ ७'.split(), 'five seven four seven seven')['exact'], 1.)

    def test_time_in_english_is_not_extra_padding(self):
        hi = 'पाँच सात चार सात सात बजे साढ़े दस'.split()
        self.assertEqual(D.score(hi, 'five seven four seven seven at 10:30')['exact'], 1.)


class DigitMissPenalty(unittest.TestCase):
    def test_point_classifier(self):
        self.assertTrue(D.is_digit_string_point('6157361878'))
        self.assertTrue(D.is_digit_string_point('seven seven four six'))
        self.assertTrue(D.is_digit_string_point('9'))
        self.assertFalse(D.is_digit_string_point('500 rupees'))
        self.assertFalse(D.is_digit_string_point('10:30'))
        self.assertFalse(D.is_digit_string_point('speaker is angry'))

    def test_penalty_only_when_wrong_and_unflagged(self):
        wrong = {'exact': 0.}
        self.assertEqual(D.unflagged_digit_penalty(wrong, False, 7.), 7.)
        self.assertEqual(D.unflagged_digit_penalty(wrong, True, 7.), 0.)
        self.assertEqual(D.unflagged_digit_penalty({'exact': 1.}, False, 7.), 0.)
        self.assertEqual(D.unflagged_digit_penalty(None, False, 7.), 0.)

    def test_flagged_from_judge_lists(self):
        self.assertTrue(D.judge_flagged_digits(['wrong number 4722 4211']))
        self.assertFalse(D.judge_flagged_digits(['missing the greeting']))


if __name__ == '__main__':
    unittest.main()
