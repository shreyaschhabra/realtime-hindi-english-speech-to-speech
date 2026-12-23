import unittest
try:
    from . import audio_gate as ag
except ImportError:
    import audio_gate as ag

H = ['मेरा', 'नंबर', 'नौ', 'आठ', 'सात', 'छह', 'है']


class AudioGate(unittest.TestCase):
    def row(self, i, text, asr):
        return {'id': i, 'hindi_words': H, 'text': text, 'asr': asr}

    def test_text_right_audio_wrong_is_flagged(self):
        rows = [self.row('a', 'my number is nine eight seven six', 'my number is nine eight seven five')]
        rep = ag.audio_report(rows)
        self.assertEqual(rep['text_right_audio_wrong'], ['a'])
        self.assertEqual(rep['net_flips'], -1)

    def test_stop_on_two_net_breaks(self):
        rows = [self.row(k, 'my number is nine eight seven six', 'my number is nine eight seven five') for k in 'ab']
        self.assertTrue(ag.audio_report(rows)['stop'])

    def test_both_right_no_flip(self):
        rows = [self.row('a', 'number nine eight seven six', 'number 9876')]
        rep = ag.audio_report(rows)
        self.assertEqual((rep['text_exact'], rep['audio_exact'], rep['net_flips'], rep['stop']), (1., 1., 0, False))

    def test_no_digit_clip_skipped_but_wer_counted(self):
        r = {'id': 'x', 'hindi_words': ['नमस्ते', 'दोस्त'], 'text': 'hello friend', 'asr': 'hello friends'}
        rep = ag.audio_report([r])
        self.assertEqual(rep['digit_clips'], 0)
        self.assertAlmostEqual(rep['wer_text_vs_audio_mean'], 0.5)

    def test_both_text_and_audio_wrong_vs_baseline_trips(self):
        good = self.row('a', 'number nine eight seven six', 'number nine eight seven six')
        bad = self.row('a', 'number nine eight seven five', 'number nine eight seven five')
        bad2 = self.row('b', 'number nine eight seven five', 'number nine eight seven five')
        good2 = self.row('b', 'number nine eight seven six', 'number nine eight seven six')
        rep = ag.audio_report([bad, bad2], baseline_rows=[good, good2])
        self.assertEqual(rep['net_flips'], 0)
        self.assertEqual(rep['vs_base_net_audio_flips'], -2)
        self.assertTrue(rep['stop'])

    def test_wer_equal_for_spelled_and_numeral_digits(self):
        self.assertEqual(ag.wer('call nine eight seven six now', 'call 9876 now'), 0.)

    def test_empty_asr_stops(self):
        self.assertTrue(ag.audio_report([self.row('a', 'nine eight seven six', '')])['stop'])

    def test_hallucinated_digits_on_nondigit_clip(self):
        r = {'id': 'x', 'hindi_words': ['नमस्ते', 'दोस्त'], 'text': 'hello friend', 'asr': 'hello friend 9 8 7 6 5 4'}
        self.assertEqual(ag.audio_report([r])['hallucinated_digit_clips'], ['x'])

    def test_double_digit_numerals(self):
        from . import digit_reward as dr
        self.assertEqual(dr.english_segments('call double 8 now'), ['88'])


if __name__ == '__main__':
    unittest.main()
